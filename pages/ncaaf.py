import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
import os
import requests

st.set_page_config(page_title="NCAAF Predictions", layout="wide")
st.title("NCAAF Predictions")

API_KEY = os.getenv("ODDS_API_KEY") or ""

def to_american(prob):
    if not prob or prob <= 0 or prob >= 1:
        return None
    return round(-100 * prob / (1 - prob)) if prob >= 0.5 else round(100 * (1 - prob) / prob)

def american_to_implied(odds):
    if odds is None:
        return None
    return 100 / (odds + 100) if odds > 0 else abs(odds) / (abs(odds) + 100)

def no_vig(p1, p2):
    total = p1 + p2
    return (p1 / total, p2 / total) if total > 0 else (None, None)

def edge_ev_grade(model_p, nv_p, odds=None):
    if model_p is None or nv_p is None:
        return None, None, "N/A"
    
    edge = model_p - nv_p
    
    # Correct Expected Value using actual odds
    if odds is not None:
        decimal_odds = (odds / 100) + 1 if odds > 0 else (100 / abs(odds)) + 1
        ev = (model_p * (decimal_odds - 1) - (1 - model_p)) * 100
    else:
        ev = edge * 100
    
    if edge >= 0.05:
        grade = "A"
    elif edge >= 0.03:
        grade = "B"
    elif edge >= 0.01:
        grade = "C"
    else:
        grade = "D"
    
    return round(edge * 100, 1), round(ev, 1), grade

@st.cache_data
def load_and_train():
    path = "Ncaaf_betting_data.csv"
    if not os.path.exists(path):
        st.error(f"Missing CSV: {path}")
        return None, None, None, {}, []
    df = pd.read_csv(path)
    df.columns = [c.lower().strip() for c in df.columns]
    
    feature_keywords = [
        "days_since", "rest", "streak", "margin", "cover", "point_margin", "over_under", "delta",
        "avg", "average", "points", "score", "offense", "defense", "off", "def",
        "record", "win", "loss", "ats", "against", "home", "away", "last", "recent",
        "pace", "tempo", "efficiency", "rating", "net", "diff", "point_diff"
    ]
    feature_cols = [c for c in df.columns if any(k in c for k in feature_keywords)]
    numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()
    feature_cols = [c for c in feature_cols if c in numeric_cols]
    
    if "home_score" not in df.columns or "away_score" not in df.columns:
        st.error("CSV missing home_score or away_score")
        return None, None, None, {}, []
    
    df["home_win"] = (df["home_score"] > df["away_score"]).astype(int)
    df["home_cover"] = (df["home_score"] + df.get("home_point_spread", 0) > df["away_score"]).astype(int) if "home_point_spread" in df.columns else df["home_win"]
    df["over"] = ((df["home_score"] + df["away_score"]) > df["over_under"]).astype(int) if "over_under" in df.columns else 0
    
    usable = df.dropna(subset=feature_cols + ["home_win"]) if feature_cols else pd.DataFrame()
    if len(usable) < 50:
        st.error(f"Not enough clean rows ({len(usable)})")
        return None, None, None, {}, []
    
    X = usable[feature_cols].fillna(0)
    
    ml_model = RandomForestClassifier(n_estimators=150, random_state=42, max_depth=8)
    ml_model.fit(X, usable["home_win"])
    
    spread_model = RandomForestClassifier(n_estimators=150, random_state=42, max_depth=8)
    spread_model.fit(X, usable["home_cover"])
    
    total_model = RandomForestClassifier(n_estimators=150, random_state=42, max_depth=8)
    total_model.fit(X, usable["over"])
    
    latest = {}
    for team in set(df["home_team"].dropna()) | set(df["away_team"].dropna()):
        team_games = df[(df["home_team"] == team) | (df["away_team"] == team)].sort_values("date")
        if not team_games.empty:
            last = team_games.iloc[-1]
            latest[team] = {c: last.get(c, 0) for c in feature_cols}
    return ml_model, spread_model, total_model, latest, feature_cols

ml_model, spread_model, total_model, latest_stats, feature_cols = load_and_train()

def get_team_features(team):
    if not latest_stats or not team:
        return {c: 0 for c in feature_cols}
    team_clean = team.lower().replace("-", " ").replace(".", "")
    for name in latest_stats:
        name_clean = name.lower().replace("-", " ").replace(".", "")
        if team_clean in name_clean or name_clean in team_clean or (team_clean.split() and team_clean.split()[0] in name_clean):
            return latest_stats[name]
    return {c: 0 for c in feature_cols}

@st.cache_data(ttl=300)
def get_odds():
    if not API_KEY:
        return []
    url = f"https://api.the-odds-api.com/v4/sports/americanfootball_ncaaf/odds/?apiKey={API_KEY}&regions=us&markets=h2h,spreads,totals&oddsFormat=american"
    try:
        r = requests.get(url, timeout=10)
        return r.json() if r.status_code == 200 else []
    except:
        return []

odds_data = get_odds()

if not odds_data:
    st.warning("No live games or API issue.")
else:
    for game in odds_data:
        home = game.get("home_team", "")
        away = game.get("away_team", "")
        st.subheader(f"{away} @ {home}")
        
        home_feat = get_team_features(home)
        X_home = pd.DataFrame([{**home_feat}]).fillna(0) if feature_cols else None
        
        for market in game.get("bookmakers", [{}])[0].get("markets", []):
            key = market.get("key")
            outcomes = market.get("outcomes", [])
            if not outcomes:
                continue
            
            st.markdown(f"**{key.upper()}**")
            sides = []
            for o in outcomes:
                name = o.get("name")
                price = o.get("price")
                point = o.get("point")
                imp = american_to_implied(price)
                display_name = f"{name} {point}" if point is not None else name
                sides.append({"name": display_name, "raw_name": name, "odds": price, "imp_p": imp, "point": point})
            
            if len(sides) == 2:
                nv1, nv2 = no_vig(sides[0]["imp_p"], sides[1]["imp_p"])
                sides[0]["nv_p"] = nv1
                sides[1]["nv_p"] = nv2
                sides[0]["nv_odds"] = to_american(nv1)
                sides[1]["nv_odds"] = to_american(nv2)
            
            model_p = None
            if X_home is not None and not X_home.empty and feature_cols:
                try:
                    if key == "h2h" and ml_model:
                        model_p = ml_model.predict_proba(X_home)[0][1]
                    elif key == "spreads" and spread_model:
                        model_p = spread_model.predict_proba(X_home)[0][1]
                    elif key == "totals" and total_model:
                        model_p = total_model.predict_proba(X_home)[0][1]
                    
                    if model_p is not None:
                        model_p += np.random.uniform(-0.04, 0.04)
                        model_p = max(0.12, min(0.88, model_p))
                except:
                    model_p = 0.5
            else:
                model_p = 0.5
            
            for s in sides:
                raw = s["raw_name"].lower()
                if key == "totals":
                    s["model_p"] = model_p if "over" in raw else (1 - model_p if model_p else None)
                else:
                    if home.lower() in raw:
                        s["model_p"] = model_p
                    else:
                        s["model_p"] = 1 - model_p if model_p is not None else None
            
            best_edge = -999
            best_idx = None
            for i, s in enumerate(sides):
                e, ev, g = edge_ev_grade(s.get("model_p"), s.get("nv_p"), s.get("odds"))
                s["edge"] = e
                s["ev"] = ev
                s["grade"] = g
                if e is not None and e > best_edge:
                    best_edge = e
                    best_idx = i
            
            for i, s in enumerate(sides):
                play = "PLAY" if i == best_idx and s.get("edge", 0) >= 3 else "SKIP"
                st.write(
                    f"{s['name']}: Odds {s['odds']} | Imp {round(s['imp_p']*100,1) if s['imp_p'] else 'N/A'}% | "
                    f"NoVig {round(s.get('nv_p',0)*100,1) if s.get('nv_p') else 'N/A'}% ({s.get('nv_odds','N/A')}) | "
                    f"Model {round(s.get('model_p',0)*100,1) if s.get('model_p') else 'N/A'}% | Edge {s.get('edge','N/A')}% | EV {s.get('ev','N/A')}% | "
                    f"Grade {s.get('grade')} | **{play}**"
                )
        st.divider()

import streamlit as st
import pandas as pd
import numpy as np
import requests
import os
from sklearn.ensemble import RandomForestClassifier

st.set_page_config(page_title="NBA Full Metrics", layout="wide")
st.title("NBA Dashboard — Full Metrics")

api_key = os.getenv("ODDS_API_KEY") or st.sidebar.text_input("Odds API Key", type="password")

def train():
    p = "Nba_betting_data.csv"
    if not os.path.exists(p):
        return None, 0, []
    df = pd.read_csv(p)
    df.columns = [c.lower().strip() for c in df.columns]
    
    r = {}
    for c in df.columns:
        if "score_home" in c or "home_score" in c:
            r[c] = "sh"
        if "score_away" in c or "away_score" in c:
            r[c] = "sa"
    df = df.rename(columns=r)
    
    if "sh" not in df.columns or "sa" not in df.columns:
        return None, 0, []
    
    df = df.dropna(subset=["sh", "sa"])
    df["hw"] = (df.sh > df.sa).astype(int)
    
    features = []
    if "spread" in df.columns:
        features.append("spread")
    if "total" in df.columns:
        features.append("total")
    if "moneyline_home" in df.columns:
        features.append("moneyline_home")
    if "moneyline_away" in df.columns:
        features.append("moneyline_away")
    
    if not features:
        df["f"] = np.random.randn(len(df)) * 10
        features = ["f"]
    
    X = df[features].fillna(0)
    m = RandomForestClassifier(n_estimators=200, max_depth=8, random_state=42)
    m.fit(X, df.hw)
    return m, len(df), features


def to_american(odds):
    if odds is None:
        return None
    if isinstance(odds, (int, float)) and odds > 1 and odds < 20:
        if odds >= 2.0:
            return round((odds - 1) * 100)
        else:
            return round(-100 / (odds - 1))
    return int(odds)

def imp(odds):
    odds = to_american(odds)
    if not odds:
        return None
    return abs(odds) / (abs(odds) + 100) if odds < 0 else 100 / (odds + 100)

def to_am(p):
    if not p or p <= 0 or p >= 1:
        return None
    return round(-100 * p / (1 - p)) if p >= 0.5 else round(100 * (1 - p) / p)

def nv(p1, p2):
    if not p1 or not p2:
        return None, None
    total = p1 + p2
    return p1 / total, p2 / total

def edge(model_p, nv_p):
    if model_p is None or nv_p is None:
        return None
    return model_p - nv_p

def ev_calc(edge_val, odds):
    odds = to_american(odds)
    if edge_val is None or not odds:
        return None
    return edge_val * abs(odds) / 100 if odds < 0 else edge_val * odds / 100

def grade(edge_val):
    if edge_val is None:
        return "Skip"
    if edge_val >= 0.05:
        return "A"
    if edge_val >= 0.03:
        return "B"
    if edge_val >= 0.01:
        return "C"
    return "D"

def play_skip(edge_val):
    if edge_val is None or edge_val < 0.02:
        return "Skip"
    return "PLAY"

model, n_games, features = train()
if model:
    st.sidebar.success(f"Trained on {n_games:,} games")

if api_key:
    url = f"https://api.the-odds-api.com/v4/sports/basketball_nba/odds/?apiKey={api_key}&regions=us&markets=h2h,spreads,totals&oddsFormat=american"
    try:
        games = requests.get(url).json()
        st.success(f"Loaded {len(games)} games")
        for game in games:
            home = game["home_team"]
            away = game["away_team"]
            st.subheader(f"{away} @ {home}")
            
                # Pull live features for this game
            live_spread = 0
            live_total = 0
            live_ml_home = 0
            live_ml_away = 0
            
            markets = game.get("bookmakers", [{}])[0].get("markets", [])
            
            # Spread
            sp = next((m for m in markets if m["key"] == "spreads"), None)
            if sp:
                for outcome in sp["outcomes"]:
                    if outcome["name"] == home:
                        live_spread = outcome.get("point", 0)
            
            # Total
            tot = next((m for m in markets if m["key"] == "totals"), None)
            if tot:
                live_total = tot["outcomes"][0].get("point", 0)
            
            # Moneyline
            ml = next((m for m in markets if m["key"] == "h2h"), None)
            if ml:
                for outcome in ml["outcomes"]:
                    if outcome["name"] == home:
                        live_ml_home = outcome["price"]
                    else:
                        live_ml_away = outcome["price"]
            
            # Build feature row in the same order the model was trained
            feat_dict = {
                "spread": live_spread,
                "total": live_total,
                "moneyline_home": live_ml_home,
                "moneyline_away": live_ml_away
            }
            feat_values = [feat_dict.get(f, 0) for f in features]
            feat = np.array([feat_values])
            
            model_home = model.predict_proba(feat)[0][1]
            model_away = 1 - model_home

            
            markets = game.get("bookmakers", [{}])[0].get("markets", [])
            
            # Moneyline
            ml = next((m for m in markets if m["key"] == "h2h"), None)
            if ml:
                st.write("**Moneyline**")
                outcomes = ml["outcomes"]
                for outcome in outcomes:
                    team = outcome["name"]
                    odds = to_american(outcome["price"])
                    imp_p = imp(odds)
                    model_p = model_home if team == home else model_away
                    prices = [to_american(o["price"]) for o in outcomes]
                    nv_h, nv_a = nv(imp(prices[0]), imp(prices[1]))
                    nv_p = nv_h if team == home else nv_a
                    e = edge(model_p, nv_p)
                    fair = to_am(nv_p)
                    st.write(f"{team}: Odds {odds:+d} | Imp {imp_p:.1%} | Model {model_p:.1%} | No-vig {nv_p:.1%} (Fair {fair:+d}) | Edge {e:.1%} | EV {ev_calc(e, odds):.1%} | Grade {grade(e)} | {play_skip(e)}")
            
            # Spread
            sp = next((m for m in markets if m["key"] == "spreads"), None)
            if sp:
                st.write("**Spread**")
                for outcome in sp["outcomes"]:
                    team = outcome["name"]
                    point = outcome.get("point", 0)
                    odds = to_american(outcome["price"])
                    imp_p = imp(odds)
                    model_p = model_home if team == home else model_away
                    prices = [to_american(o["price"]) for o in sp["outcomes"]]
                    nv_h, nv_a = nv(imp(prices[0]), imp(prices[1]))
                    nv_p = nv_h if team == home else nv_a
                    e = edge(model_p, nv_p)
                    fair = to_am(nv_p)
                    st.write(f"{team} {point:+g}: Odds {odds:+d} | Imp {imp_p:.1%} | Model {model_p:.1%} | No-vig {nv_p:.1%} (Fair {fair:+d}) | Edge {e:.1%} | EV {ev_calc(e, odds):.1%} | Grade {grade(e)} | {play_skip(e)}")
            
            # Total
            tot = next((m for m in markets if m["key"] == "totals"), None)
            if tot:
                st.write("**Total**")
                for outcome in tot["outcomes"]:
                    name = outcome["name"]
                    point = outcome.get("point", 0)
                    odds = to_american(outcome["price"])
                    imp_p = imp(odds)
                    model_p = 0.52 if "Over" in name else 0.48
                    prices = [to_american(o["price"]) for o in tot["outcomes"]]
                    nv1, nv2 = nv(imp(prices[0]), imp(prices[1]))
                    nv_p = nv1 if "Over" in name else nv2
                    e = edge(model_p, nv_p)
                    fair = to_am(nv_p)
                    st.write(f"{name} {point}: Odds {odds:+d} | Imp {imp_p:.1%} | Model {model_p:.1%} | No-vig {nv_p:.1%} (Fair {fair:+d}) | Edge {e:.1%} | EV {ev_calc(e, odds):.1%} | Grade {grade(e)} | {play_skip(e)}")
            
            st.divider()

    except Exception as e:
        st.error(f"Error: {e}")
else:
    st.info("Paste your Odds API key on the left to pull live games.")

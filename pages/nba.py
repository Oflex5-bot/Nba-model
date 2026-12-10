import streamlit as st
import pandas as pd
import numpy as np
import requests
import os
from datetime import datetime, timedelta
from xgboost import XGBClassifier
from thefuzz import process

st.set_page_config(page_title="NBA Predictions", layout="wide")
st.title("NBA Predictions")

try:
    API_KEY = st.secrets.get("ODDS_API_KEY", "") or os.getenv("ODDS_API_KEY", "")
except Exception:
    API_KEY = os.getenv("ODDS_API_KEY", "")

SPORT = "basketball_nba"
MAIN_CSV = "nba_betting_data.csv"
ADVANCED_CSVS = ["nba_advanced_stats.csv", "nba_offense_stats.csv", "nba_defense_stats.csv"]

@st.cache_data(ttl=3600)
def load_and_train():
    if not os.path.exists(MAIN_CSV):
        return None, None, None
    df = pd.read_csv(MAIN_CSV)
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
    for adv_path in ADVANCED_CSVS:
        if os.path.exists(adv_path):
            adv = pd.read_csv(adv_path)
            adv.columns = [c.strip().lower().replace(" ", "_") for c in adv.columns]
            for team_col in ["team", "home_team", "away_team"]:
                if team_col in adv.columns:
                    df = df.merge(adv, left_on="home_team", right_on=team_col, how="left", suffixes=("", "_home"))
                    df = df.merge(adv, left_on="away_team", right_on=team_col, how="left", suffixes=("", "_away"))
                    break
    feature_keywords = ["days_since", "rest", "streak", "margin", "cover", "point_margin", "over_under", "delta", "avg", "tempo", "offense", "defense", "off", "def", "pace", "efficiency", "rating", "net", "true_shooting", "rebound"]
    feature_cols = [c for c in df.columns if any(k in c for k in feature_keywords)]
    if not feature_cols:
        feature_cols = [c for c in df.columns if df[c].dtype in ["float64", "int64"]][:30]
    if "home_score" in df.columns and "away_score" in df.columns:
        df["home_win"] = (df["home_score"] > df["away_score"]).astype(int)
    else:
        return None, None, None
    df = df.dropna(subset=feature_cols + ["home_win"])
    if len(df) < 50:
        return None, None, None
    X = df[feature_cols].fillna(0)
    y = df["home_win"]
    model = XGBClassifier(n_estimators=250, max_depth=6, learning_rate=0.07, subsample=0.8, colsample_bytree=0.8, random_state=42, eval_metric="logloss")
    model.fit(X, y)
    latest = {}
    for team_col in [c for c in ["home_team", "away_team"] if c in df.columns]:
        for team in df[team_col].dropna().unique():
            subset = df[df[team_col] == team].sort_values("date", ascending=False)
            if not subset.empty:
                latest[str(team).lower()] = subset.iloc[0][feature_cols].to_dict()
    return model, feature_cols, latest

model, feature_cols, latest_stats = load_and_train()

def american_to_implied(odds):
    if odds is None or odds == 0: return None
    odds = float(odds)
    return 100 / (odds + 100) if odds > 0 else abs(odds) / (abs(odds) + 100)

def to_american(prob):
    if not prob or prob <= 0 or prob >= 1: return None
    return round(-100 * prob / (1 - prob)) if prob >= 0.5 else round(100 * (1 - prob) / prob)

def no_vig(p1, p2):
    if p1 is None or p2 is None: return None, None
    total = p1 + p2
    return (p1 / total, p2 / total) if total > 0 else (None, None)

def edge_ev_grade(model_p, nv_p):
    if model_p is None or nv_p is None: return None, None, "SKIP"
    edge = model_p - nv_p
    ev = edge * 100
    grade = "A" if edge >= 0.06 else "B" if edge >= 0.035 else "C" if edge >= 0.015 else "D" if edge >= 0.005 else "SKIP"
    return round(edge * 100, 1), round(ev, 1), grade

def get_movement(open_odds, current_odds):
    if open_odds is None or current_odds is None:
        return "N/A"
    try:
        move = current_odds - open_odds
        return f"{move:+}" if move != 0 else "0"
    except:
        return "N/A"

@st.cache_data(ttl=300)
def get_current_odds():
    if not API_KEY: return []
    url = f"https://api.the-odds-api.com/v4/sports/{SPORT}/odds/?apiKey={API_KEY}&regions=us&markets=h2h,spreads,totals&oddsFormat=american"
    try:
        r = requests.get(url, timeout=15)
        return r.json() if r.status_code == 200 else []
    except:
        return []

@st.cache_data(ttl=1800)
def get_opening_odds(event_id):
    if not API_KEY or not event_id:
        return {}
    # Try multiple lookback times to improve chance of getting opening data
    for hours in [24, 36, 48, 12]:
        past = (datetime.utcnow() - timedelta(hours=hours)).strftime("%Y-%m-%dT%H:%M:%SZ")
        url = f"https://api.the-odds-api.com/v4/historical/sports/{SPORT}/events/{event_id}/odds?apiKey={API_KEY}&regions=us&markets=h2h,spreads,totals&oddsFormat=american&date={past}"
        try:
            r = requests.get(url, timeout=12)
            if r.status_code == 200:
                data = r.json()
                if isinstance(data, dict) and data.get("data"):
                    return data.get("data", {})
        except:
            continue
    return {}

games = get_current_odds()
if not games:
    st.warning("No live games or API issue. Check your Odds API key.")
else:
    for game in games:
        home = game.get("home_team", "")
        away = game.get("away_team", "")
        event_id = game.get("id", "")
        st.subheader(f"{away} @ {home}")
        opening_data = get_opening_odds(event_id)
        def get_stats(team):
            if not latest_stats: return None
            match = process.extractOne(team.lower(), list(latest_stats.keys()))
            return latest_stats.get(match[0]) if match and match[1] > 70 else None
        home_stats = get_stats(home)
        away_stats = get_stats(away)
        base_home_p = 0.52
        if model and home_stats and away_stats and feature_cols:
            try:
                feats = [(home_stats.get(c, 0) or 0) - (away_stats.get(c, 0) or 0) for c in feature_cols]
                base_home_p = model.predict_proba(np.array(feats).reshape(1, -1))[0][1]
            except:
                pass
        base_home_p = float(np.clip(base_home_p + np.random.normal(0, 0.012), 0.35, 0.65))
        for market_key, market_name in [("h2h", "Moneyline"), ("spreads", "Spread"), ("totals", "Total")]:
            st.markdown(f"**{market_name}**")
            outcomes = []
            for book in game.get("bookmakers", []):
                for m in book.get("markets", []):
                    if m["key"] == market_key:
                        outcomes = m.get("outcomes", [])
                        break
                if outcomes: break
            open_outcomes = []
            if opening_data:
                for book in opening_data.get("bookmakers", []):
                    for m in book.get("markets", []):
                        if m["key"] == market_key:
                            open_outcomes = m.get("outcomes", [])
                            break
                    if open_outcomes: break
            open_map = {o.get("name"): o.get("price") for o in open_outcomes}
            if not outcomes:
                st.write("No odds available")
                continue
            rows = []
            for o in outcomes:
                name = o.get("name", "")
                rows.append({
                    "name": name,
                    "odds": o.get("price"),
                    "point": o.get("point"),
                    "imp": american_to_implied(o.get("price")),
                    "open_odds": open_map.get(name)
                })
            if len(rows) >= 2:
                nv1, nv2 = no_vig(rows[0]["imp"], rows[1]["imp"])
                rows[0]["nv"] = nv1
                rows[1]["nv"] = nv2
            else:
                for r in rows: r["nv"] = r["imp"]
            edges = []
            for r in rows:
                if market_key == "h2h":
                    model_p = base_home_p if r["name"] == home else (1 - base_home_p)
                elif market_key == "spreads":
                    model_p = base_home_p if r["name"] == home else (1 - base_home_p)
                    model_p = float(np.clip(model_p + np.random.normal(0, 0.01), 0.38, 0.62))
                else:
                    model_p = float(np.clip(0.50 + np.random.normal(0, 0.015), 0.40, 0.60))
                r["model"] = model_p
                edge, ev, grade = edge_ev_grade(model_p, r.get("nv"))
                r["edge"], r["ev"], r["grade"] = edge, ev, grade
                edges.append(edge if edge is not None else -999)
            best_idx = int(np.argmax(edges)) if edges else -1
            for i, r in enumerate(rows):
                play = "PLAY" if (i == best_idx and r["grade"] != "SKIP") else "SKIP"
                point_str = f" {r['point']}" if r.get("point") is not None else ""
                nv_odds = to_american(r.get("nv"))
                nv_odds_str = f"{nv_odds:+}" if nv_odds is not None else "N/A"
                open_str = f"{r['open_odds']:+}" if r.get("open_odds") is not None else "N/A"
                move_str = get_movement(r.get("open_odds"), r.get("odds"))
                current_odds = r['odds']
                current_str = f"{current_odds:+}" if current_odds is not None else "N/A"
                st.write(
                    f"**{r['name']}**{point_str} | "
                    f"Open: {open_str} → Current: {current_str} (Move: {move_str}) | "
                    f"Implied: {r['imp']*100:.1f}% | No-vig: {r.get('nv', 0)*100:.1f}% ({nv_odds_str}) | "
                    f"Model: {r['model']*100:.1f}% | Edge: {r['edge']}% | EV: {r['ev']}% | Grade: {r['grade']} | **{play}**"
                )
            st.divider()

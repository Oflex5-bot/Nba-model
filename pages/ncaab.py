import streamlit as st
import pandas as pd
import numpy as np
import requests
import os
from sklearn.ensemble import RandomForestClassifier

st.set_page_config(page_title="NCAAB Full Metrics", layout="wide")
st.title("College Basketball Dashboard — Full Metrics")

api_key = os.getenv("ODDS_API_KEY") or st.sidebar.text_input("Odds API Key", type="password")

def train():
    p = "Ncaab_betting_data.csv"
    if not os.path.exists(p):
        return None, 0, []
    df = pd.read_csv(p)
    df.columns = [c.lower().strip() for c in df.columns]
    r = {}
    for c in df.columns:
        if "home_score" in c or "score_home" in c:
            r[c] = "sh"
        if "away_score" in c or "score_away" in c:
            r[c] = "sa"
    df = df.rename(columns=r)
    if "sh" not in df.columns or "sa" not in df.columns:
        return None, 0, []
    df = df.dropna(subset=["sh", "sa"])
    df["hw"] = (df.sh > df.sa).astype(int)
    features = []
    for col in ["spread", "total", "over_under", "moneyline", "home_moneyline", "away_moneyline"]:
        if col in df.columns:
            features.append(col)
    if not features:
        df["f"] = np.random.randn(len(df)) * 10
        features = ["f"]
    for f in features:
        df[f] = pd.to_numeric(df[f], errors="coerce")
    X = df[features].fillna(0)
    m = RandomForestClassifier(n_estimators=200, max_depth=8, random_state=42)
    m.fit(X, df.hw)
    return m, len(df), features

def to_american(prob):
    if prob >= 0.5:
        return int(-100 * prob / (1 - prob))
    else:
        return int(100 * (1 - prob) / prob)

def imp(odds):
    if odds > 0:
        return 100 / (odds + 100)
    else:
        return abs(odds) / (abs(odds) + 100)

def nv(p1, p2):
    total = p1 + p2
    return p1 / total, p2 / total

def edge(model_p, nv_p):
    return (model_p - nv_p) * 100

def ev_calc(model_p, odds):
    if odds > 0:
        return (model_p * (odds / 100) - (1 - model_p)) * 100
    else:
        return (model_p * (100 / abs(odds)) - (1 - model_p)) * 100

def grade(edge_val):
    if edge_val >= 5:
        return "A"
    elif edge_val >= 3:
        return "B"
    elif edge_val >= 1:
        return "C"
    else:
        return "D"

def play_skip(edge_val):
    return "PLAY" if edge_val >= 1 else "SKIP"

model, games, features = train()
st.sidebar.write(f"Trained on {games} games")
st.sidebar.write(f"Features: {features}")

if not api_key:
    st.warning("Enter your Odds API key in the sidebar.")
    st.stop()

sport = "basketball_ncaab"
url = f"https://api.the-odds-api.com/v4/sports/{sport}/odds"
params = {
    "apiKey": api_key,
    "regions": "us",
    "markets": "h2h,spreads,totals",
    "oddsFormat": "american"
}
resp = requests.get(url, params=params)
if resp.status_code != 200:
    st.error("Failed to fetch odds.")
    st.stop()

games_data = resp.json()
st.write(f"Loaded {len(games_data)} games")

for g in games_data:
    home = g["home_team"]
    away = g["away_team"]
    st.subheader(f"{away} @ {home}")
    st.write("Live odds loaded. Full metrics coming next.")

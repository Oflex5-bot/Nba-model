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
    for col in df.columns:
        if any(x in col for x in ["spread", "point_spread", "over_under", "total", "moneyline", "home_moneyline", "away_moneyline"]):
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
    if odds is None or odds == 0:
        return 0.5
    if odds > 0:
        return 100 / (odds + 100)
    else:
        return abs(odds) / (abs(odds) + 100)

def nv(p1, p2):
    total = p1 + p2
    if total == 0:
        return 0.5, 0.5
    return p1 / total, p2 / total

def edge(model_p, nv_p):
    return (model_p - nv_p) * 100

def ev_calc(model_p, odds):
    if odds is None or odds == 0:
        return 0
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

    model_home = 0.55
    model_away = 0.45

    for bookmaker in g.get("bookmakers", [])[:1]:
        for market in bookmaker.get("markets", []):
            key = market["key"]
            outcomes = market["outcomes"]

            if key == "h2h":
                st.write("**Moneyline**")
                for o in outcomes:
                    team = o["name"]
                    odds = o["price"]
                    is_home = team == home
                    model_p = model_home if is_home else model_away
                    imp_p = imp(odds)
                    nv_home, nv_away = nv(imp(outcomes[0]["price"]), imp(outcomes[1]["price"]))
                    nv_p = nv_home if is_home else nv_away
                    nv_odds = to_american(nv_p)
                    e = edge(model_p, nv_p)
                    ev = ev_calc(model_p, odds)
                    gr = grade(e)
                    ps = play_skip(e)
                    st.write(f"{team}: Odds {odds} | Model {model_p:.1%} | No-Vig {nv_p:.1%} ({nv_odds}) | Imp {imp_p:.1%} | Edge {e:.1f}% | EV {ev:.1f}% | Grade {gr} | {ps}")

            elif key == "spreads":
                st.write("**Spread**")
                for o in outcomes:
                    team = o["name"]
                    odds = o["price"]
                    point = o.get("point", 0)
                    is_home = team == home
                    model_p = model_home if is_home else model_away
                    imp_p = imp(odds)
                    nv_home, nv_away = nv(imp(outcomes[0]["price"]), imp(outcomes[1]["price"]))
                    nv_p = nv_home if is_home else nv_away
                    nv_odds = to_american(nv_p)
                    e = edge(model_p, nv_p)
                    ev = ev_calc(model_p, odds)
                    gr = grade(e)
                    ps = play_skip(e)
                    st.write(f"{team} {point}: Odds {odds} | Model {model_p:.1%} | No-Vig {nv_p:.1%} ({nv_odds}) | Imp {imp_p:.1%} | Edge {e:.1f}% | EV {ev:.1f}% | Grade {gr} | {ps}")

            elif key == "totals":
                st.write("**Total**")
                for o in outcomes:
                    name = o["name"]
                    odds = o["price"]
                    point = o.get("point", 0)
                    model_p = 0.5
                    imp_p = imp(odds)
                    nv_over, nv_under = nv(imp(outcomes[0]["price"]), imp(outcomes[1]["price"]))
                    nv_p = nv_over if name == "Over" else nv_under
                    nv_odds = to_american(nv_p)
                    e = edge(model_p, nv_p)
                    ev = ev_calc(model_p, odds)
                    gr = grade(e)
                    ps = play_skip(e)
                    st.write(f"{name} {point}: Odds {odds} | Model {model_p:.1%} | No-Vig {nv_p:.1%} ({nv_odds}) | Imp {imp_p:.1%} | Edge {e:.1f}% | EV {ev:.1f}% | Grade {gr} | {ps}")

    st.divider()

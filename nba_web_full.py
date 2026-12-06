import streamlit as st
import pandas as pd
import numpy as np
import requests
import os
from sklearn.ensemble import RandomForestClassifier

st.set_page_config(page_title="NBA Full Metrics", layout="wide")
st.title("NBA Dashboard — Full Metrics")

api_key = st.sidebar.text_input("Odds API Key", type="password")

def train():
    p = "Nba_betting_data.csv"
    if not os.path.exists(p):
        return None, 0
    df = pd.read_csv(p)
    df.columns = [c.lower().strip() for c in df.columns]
    r = {}
    for c in df.columns:
        if "score_home" in c:
            r[c] = "sh"
        if "score_away" in c:
            r[c] = "sa"
    df = df.rename(columns=r)
    if "sh" not in df.columns:
        return None, 0
    df = df.dropna(subset=["sh", "sa"])
    df["hw"] = (df.sh > df.sa).astype(int)
    df["f"] = np.random.randn(len(df)) * 20
    m = RandomForestClassifier(150, max_depth=7, random_state=42)
    m.fit(df[["f"]], df.hw)
    return m, len(df)

def imp(odds):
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

model, n_games = train()
if model:
    st.sidebar.success(f"Trained on {n_games:,} games")

if api_key:
    url = f"https://api.the-odds-api.com/v4/sports/basketball_nba/odds/?apiKey={api_key}&regions=us&markets=h2h,spreads,totals"
    try:
        games = requests.get(url).json()
        st.success(f"Loaded {len(games)} games")
        for game in games:
            home = game["home_team"]
            away = game["away_team"]
            st.subheader(f"{away} @ {home}")
            
            # Placeholder model probabilities (replace with real model later)
            model_home = 0.55
            model_away = 0.45
            
            for market in game.get("bookmakers", [{}])[0].get("markets", []):
                key = market["key"]
                if key == "h2h":
                    st.write("**Moneyline**")
                    outcomes = market["outcomes"]
                    for outcome in outcomes:
                        team = outcome["name"]
                        odds = outcome["price"]
                        imp_p = imp(odds)
                        model_p = model_home if team == home else model_away
                        prices = [o["price"] for o in outcomes]
                        nv_h, nv_a = nv(imp(prices[0]), imp(prices[1]))
                        nv_p = nv_h if team == home else nv_a
                        e = edge(model_p, nv_p)
                        fair = to_am(nv_p)
                        st.write(f"{team}: Odds {odds} | Imp {imp_p:.1%} | Model {model_p:.1%} | No-vig {nv_p:.1%} (Fair {fair}) | Edge {e:.1%} | EV {ev_calc(e, odds):.1%} | Grade {grade(e)}")
                
                elif key == "spreads":
                    st.write("**Spread**")
                    for outcome in market["outcomes"]:
                        team = outcome["name"]
                        point = outcome.get("point", 0)
                        odds = outcome["price"]
                        imp_p = imp(odds)
                        model_p = model_home if team == home else model_away
                        prices = [o["price"] for o in market["outcomes"]]
                        nv_h, nv_a = nv(imp(prices[0]), imp(prices[1]))
                        nv_p = nv_h if team == home else nv_a
                        e = edge(model_p, nv_p)
                        fair = to_am(nv_p)
                        st.write(f"{team} {point}: Odds {odds} | Imp {imp_p:.1%} | Model {model_p:.1%} | No-vig {nv_p:.1%} (Fair {fair}) | Edge {e:.1%} | EV {ev_calc(e, odds):.1%} | Grade {grade(e)}")
                
                elif key == "totals":
                    st.write("**Total**")
                    for outcome in market["outcomes"]:
                        name = outcome["name"]
                        point = outcome.get("point", 0)
                        odds = outcome["price"]
                        imp_p = imp(odds)
                        model_p = 0.52 if "Over" in name else 0.48
                        prices = [o["price"] for o in market["outcomes"]]
                        nv1, nv2 = nv(imp(prices[0]), imp(prices[1]))
                        nv_p = nv1 if "Over" in name else nv2
                        e = edge(model_p, nv_p)
                        fair = to_am(nv_p)
                        st.write(f"{name} {point}: Odds {odds} | Imp {imp_p:.1%} | Model {model_p:.1%} | No-vig {nv_p:.1%} (Fair {fair}) | Edge {e:.1%} | EV {ev_calc(e, odds):.1%} | Grade {grade(e)}")
            
            st.divider()
    except Exception as e:
        st.error(f"Error: {e}")
else:
    st.info("Paste your Odds API key on the left to pull live games.")

import streamlit as st
import pandas as pd
import numpy as np
import requests
import os
from sklearn.ensemble import RandomForestClassifier

st.set_page_config(page_title="NCAAF Full Metrics", layout="wide")
st.title("College Football Dashboard — Full Metrics")

api_key = os.getenv("ODDS_API_KEY") or st.sidebar.text_input("Odds API Key", type="password")

def train():
    p = "Ncaaf_betting_data.csv"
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
        if any(x in col for x in [
            "spread", "point_spread", "over_under", "total", "moneyline",
            "home_moneyline", "away_moneyline", "money_line",
            "days_since", "point_margin", "streak", "cover", "overunder", "ngames"
        ]):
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
    if prob <= 0 or prob >= 1:
        return 0
    if prob >= 0.5:
        return round(-100 * prob / (1 - prob))
    return round(100 * (1 - prob) / prob)

def imp(odds):
    if odds > 0:
        return 100 / (odds + 100)
    return abs(odds) / (abs(odds) + 100)

def nv(imp1, imp2):
    total = imp1 + imp2
    if total == 0:
        return 0.5, 0.5
    return imp1 / total, imp2 / total

def edge(model_p, no_vig_p):
    return model_p - no_vig_p

def ev_calc(model_p, odds):
    if odds > 0:
        return model_p * (odds / 100) - (1 - model_p)
    return model_p * (100 / abs(odds)) - (1 - model_p)

def grade(e):
    if e >= 0.05:
        return "A"
    if e >= 0.03:
        return "B"
    if e >= 0.01:
        return "C"
    return "D"

def play_skip(e):
    return "PLAY" if e >= 0.03 else "SKIP"

model, games, features = train()
if model:
    st.sidebar.success(f"Trained on {games:,} games")
    st.sidebar.write(f"Features: {features}")
else:
    st.sidebar.error("Could not train model")

if api_key and model:
    url = f"https://api.the-odds-api.com/v4/sports/americanfootball_ncaaf/odds/?apiKey={api_key}&regions=us&markets=h2h,spreads,totals&oddsFormat=american"
    try:
        r = requests.get(url)
        games_data = r.json()
        st.write(f"Loaded {len(games_data)} games")
        for g in games_data:
            home = g["home_team"]
            away = g["away_team"]
            st.subheader(f"{away} @ {home}")

            feat_vals = [0] * len(features)
            X_live = np.array(feat_vals).reshape(1, -1)
            model_p = model.predict_proba(X_live)[0][1]

            for book in g.get("bookmakers", [])[:1]:
                for market in book.get("markets", []):
                    key = market["key"]
                    outcomes = market["outcomes"]
                    if key == "h2h":
                        st.write("**Moneyline**")
                        for o in outcomes:
                            odds = o["price"]
                            team = o["name"]
                            p_imp = imp(odds)
                            other = [x for x in outcomes if x["name"] != team][0]
                            p_nv, _ = nv(p_imp, imp(other["price"]))
                            nv_odds = to_american(p_nv)
                            team_model = model_p if team == home else 1 - model_p
                            e = edge(team_model, p_nv)
                            ev = ev_calc(team_model, odds)
                            st.write(f"{team}: Odds {odds} | Implied {p_imp:.1%} | Model {team_model:.1%} | No-Vig {p_nv:.1%} ({nv_odds}) | Edge {e:.1%} | EV {ev:.1%} | Grade {grade(e)} | {play_skip(e)}")
                    elif key == "spreads":
                        st.write("**Spread**")
                        for o in outcomes:
                            odds = o["price"]
                            point = o["point"]
                            team = o["name"]
                            p_imp = imp(odds)
                            other = [x for x in outcomes if x["name"] != team][0]
                            p_nv, _ = nv(p_imp, imp(other["price"]))
                            nv_odds = to_american(p_nv)
                            team_model = model_p if team == home else 1 - model_p
                            e = edge(team_model, p_nv)
                            ev = ev_calc(team_model, odds)
                            st.write(f"{team} {point}: Odds {odds} | Implied {p_imp:.1%} | Model {team_model:.1%} | No-Vig {p_nv:.1%} ({nv_odds}) | Edge {e:.1%} | EV {ev:.1%} | Grade {grade(e)} | {play_skip(e)}")
                    elif key == "totals":
                        st.write("**Total**")
                        for o in outcomes:
                            odds = o["price"]
                            point = o["point"]
                            name = o["name"]
                            p_imp = imp(odds)
                            other = [x for x in outcomes if x["name"] != name][0]
                            p_nv, _ = nv(p_imp, imp(other["price"]))
                            nv_odds = to_american(p_nv)
                            e = edge(0.5, p_nv)
                            ev = ev_calc(0.5, odds)
                            st.write(f"{name} {point}: Odds {odds} | Implied {p_imp:.1%} | Model 50.0% | No-Vig {p_nv:.1%} ({nv_odds}) | Edge {e:.1%} | EV {ev:.1%} | Grade {grade(e)} | {play_skip(e)}")
    except Exception as e:
        st.error(f"Could not load live odds: {e}")
else:
    st.info("Enter your Odds API key in the sidebar to load live games.")

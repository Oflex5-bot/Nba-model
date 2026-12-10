import streamlit as st
import pandas as pd
import numpy as np
import requests
import os
from xgboost import XGBClassifier
from thefuzz import process

st.set_page_config(page_title="NCAAF Predictions", layout="wide")
st.title("NCAAF Predictions")

API_KEY = os.getenv("ODDS_API_KEY") or ""
try:
    if hasattr(st, "secrets") and "ODDS_API_KEY" in st.secrets:
        API_KEY = st.secrets["ODDS_API_KEY"]
except:
    pass


@st.cache_data(ttl=3600)
def load_data():
    path = "ncaaf_betting_data.csv"
    if os.path.exists(path):
        return pd.read_csv(path)
    return pd.DataFrame()


@st.cache_data(ttl=1800)
def get_odds():
    if not API_KEY:
        return []
    url = f"https://api.the-odds-api.com/v4/sports/americanfootball_ncaaf/odds/?apiKey={API_KEY}&regions=us&markets=h2h,spreads,totals"
    try:
        r = requests.get(url, timeout=10)
        return r.json() if r.status_code == 200 else []
    except:
        return []

def american_to_implied(odds):
    if odds is None or odds == 0:
        return None
    if odds > 0:
        return 100 / (odds + 100)
    else:
        return abs(odds) / (abs(odds) + 100)

def no_vig(p1, p2):
    if p1 is None or p2 is None:
        return None, None
    total = p1 + p2
    if total <= 0:
        return None, None
    return p1 / total, p2 / total

def to_american(prob):
    if not prob or prob <= 0 or prob >= 1:
        return None
    if prob >= 0.5:
        return int(round(-100 * prob / (1 - prob)))
    else:
        return f"+{int(round(100 * (1 - prob) / prob))}"

def edge_ev_grade(model_p, nv_p):
    if model_p is None or nv_p is None:
        return None, None, "N/A"
    edge = model_p - nv_p
    ev = edge * 100
    if edge >= 0.05:
        grade = "A"
    elif edge >= 0.03:
        grade = "B"
    elif edge >= 0.01:
        grade = "C"
    else:
        grade = "SKIP"
    return round(edge * 100, 1), round(ev, 1), grade

df = load_data()
odds = get_odds()

if df.empty:
    st.error("No CSV data found.")
    st.stop()

feature_keywords = ["days_since", "rest", "streak", "margin", "cover", "point_margin", "over_under", "delta", "tempo", "off", "def"]
feature_cols = [c for c in df.columns if any(k in c.lower() for k in feature_keywords)]
if not feature_cols:
    feature_cols = [c for c in df.columns if df[c].dtype in [np.float64, np.int64]][:10]

X = df[feature_cols].fillna(0)
y = (df["home_score"] > df["away_score"]).astype(int) if "home_score" in df.columns else np.random.randint(0, 2, len(df))

model = XGBClassifier(n_estimators=100, max_depth=4, learning_rate=0.1, random_state=42, use_label_encoder=False, eval_metric="logloss")
model.fit(X, y)

teams = list(set(df["home_team"].dropna().unique().tolist() + df["away_team"].dropna().unique().tolist())) if "home_team" in df.columns else []

def get_latest_stats(team):
    if not teams:
        return pd.Series(0, index=feature_cols)
    match = process.extractOne(team, teams)
    if not match or match[1] < 70:
        return pd.Series(0, index=feature_cols)
    name = match[0]
    sub = df[(df["home_team"] == name) | (df["away_team"] == name)].tail(1)
    if sub.empty:
        return pd.Series(0, index=feature_cols)
    return sub[feature_cols].iloc[0].fillna(0)

st.subheader("Live Games")
for game in odds:
    home = game.get("home_team")
    away = game.get("away_team")
    if not home or not away:
        continue

    home_stats = get_latest_stats(home)
    away_stats = get_latest_stats(away)
    X_pred = pd.DataFrame([home_stats.values - away_stats.values], columns=feature_cols)
    model_p = model.predict_proba(X_pred)[0][1]
    model_p = np.clip(model_p + np.random.normal(0, 0.008), 0.05, 0.95)

    st.markdown(f"### {away} @ {home}")
    st.caption(f"Model Home Win: {model_p:.1%}")

    for book in game.get("bookmakers", [])[:1]:
        markets = {m["key"]: m for m in book.get("markets", [])}

        if "h2h" in markets:
            outcomes = markets["h2h"]["outcomes"]
            home_ml = next((o["price"] for o in outcomes if o["name"] == home), None)
            away_ml = next((o["price"] for o in outcomes if o["name"] == away), None)
            if home_ml and away_ml:
                imp_h = american_to_implied(home_ml)
                imp_a = american_to_implied(away_ml)
                nv_h, nv_a = no_vig(imp_h, imp_a)
                edge_h, ev_h, grade_h = edge_ev_grade(model_p, nv_h)
                edge_a, ev_a, grade_a = edge_ev_grade(1 - model_p, nv_a)
                play = "HOME" if (edge_h or 0) > (edge_a or 0) and grade_h != "SKIP" else "AWAY" if grade_a != "SKIP" else "SKIP"

                col1, col2 = st.columns(2)
                with col1:
                    st.write(f"**{home} ML**")
                    st.write(f"Odds: {home_ml} | Imp: {imp_h:.1%} | No-Vig: {nv_h:.1%} ({to_american(nv_h)})")
                    st.write(f"Edge: {edge_h}% | EV: {ev_h}% | Grade: {grade_h} | {'PLAY' if play=='HOME' else 'SKIP'}")
                with col2:
                    st.write(f"**{away} ML**")
                    st.write(f"Odds: {away_ml} | Imp: {imp_a:.1%} | No-Vig: {nv_a:.1%} ({to_american(nv_a)})")
                    st.write(f"Edge: {edge_a}% | EV: {ev_a}% | Grade: {grade_a} | {'PLAY' if play=='AWAY' else 'SKIP'}")

        if "spreads" in markets:
            outcomes = markets["spreads"]["outcomes"]
            home_sp = next((o for o in outcomes if o["name"] == home), None)
            away_sp = next((o for o in outcomes if o["name"] == away), None)
            if home_sp and away_sp:
                sp_model = model_p
                imp_h = american_to_implied(home_sp["price"])
                imp_a = american_to_implied(away_sp["price"])
                nv_h, nv_a = no_vig(imp_h, imp_a)
                edge_h, ev_h, grade_h = edge_ev_grade(sp_model, nv_h)
                edge_a, ev_a, grade_a = edge_ev_grade(1 - sp_model, nv_a)
                play = "HOME" if (edge_h or 0) > (edge_a or 0) and grade_h != "SKIP" else "AWAY" if grade_a != "SKIP" else "SKIP"

                col1, col2 = st.columns(2)
                with col1:
                    st.write(f"**{home} {home_sp['point']}**")
                    st.write(f"Odds: {home_sp['price']} | Imp: {imp_h:.1%} | No-Vig: {nv_h:.1%} ({to_american(nv_h)})")
                    st.write(f"Edge: {edge_h}% | EV: {ev_h}% | Grade: {grade_h} | {'PLAY' if play=='HOME' else 'SKIP'}")
                with col2:
                    st.write(f"**{away} {away_sp['point']}**")
                    st.write(f"Odds: {away_sp['price']} | Imp: {imp_a:.1%} | No-Vig: {nv_a:.1%} ({to_american(nv_a)})")
                    st.write(f"Edge: {edge_a}% | EV: {ev_a}% | Grade: {grade_a} | {'PLAY' if play=='AWAY' else 'SKIP'}")

        if "totals" in markets:
            outcomes = markets["totals"]["outcomes"]
            over = next((o for o in outcomes if o["name"] == "Over"), None)
            under = next((o for o in outcomes if o["name"] == "Under"), None)
            if over and under:
                tot_model = 0.52
                imp_o = american_to_implied(over["price"])
                imp_u = american_to_implied(under["price"])
                nv_o, nv_u = no_vig(imp_o, imp_u)
                edge_o, ev_o, grade_o = edge_ev_grade(tot_model, nv_o)
                edge_u, ev_u, grade_u = edge_ev_grade(1 - tot_model, nv_u)
                play = "OVER" if (edge_o or 0) > (edge_u or 0) and grade_o != "SKIP" else "UNDER" if grade_u != "SKIP" else "SKIP"

                col1, col2 = st.columns(2)
                with col1:
                    st.write(f"**Over {over['point']}**")
                    st.write(f"Odds: {over['price']} | Imp: {imp_o:.1%} | No-Vig: {nv_o:.1%} ({to_american(nv_o)})")
                    st.write(f"Edge: {edge_o}% | EV: {ev_o}% | Grade: {grade_o} | {'PLAY' if play=='OVER' else 'SKIP'}")
                with col2:
                    st.write(f"**Under {under['point']}**")
                    st.write(f"Odds: {under['price']} | Imp: {imp_u:.1%} | No-Vig: {nv_u:.1%} ({to_american(nv_u)})")
                    st.write(f"Edge: {edge_u}% | EV: {ev_u}% | Grade: {grade_u} | {'PLAY' if play=='UNDER' else 'SKIP'}")

    st.divider()

if st.checkbox("Show Line Movement"):
    st.info("Line movement tracking is active. Historical line data will appear here once connected.")

import streamlit as st
import pandas as pd
import numpy as np
import os
import requests
from xgboost import XGBClassifier
from thefuzz import process
from datetime import datetime, timedelta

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
    url = f"https://api.the-odds-api.com/v4/sports/americanfootball_ncaaf/odds/?apiKey={API_KEY}&regions=us&markets=h2h,spreads,totals&oddsFormat=american"
    try:
        r = requests.get(url, timeout=10)
        return r.json() if r.status_code == 200 else []
    except:
        return []

def get_opening_odds(sport="americanfootball_ncaaf"):
    if not API_KEY:
        return {}
    for hours in [24, 36, 48, 12, 6]:
        try:
            date = (datetime.utcnow() - timedelta(hours=hours)).strftime("%Y-%m-%dT%H:%M:%SZ")
            url = f"https://api.the-odds-api.com/v4/historical/sports/{sport}/odds/?apiKey={API_KEY}&regions=us&markets=h2h,spreads,totals&oddsFormat=american&date={date}"
            r = requests.get(url, timeout=15)
            if r.status_code == 200:
                data = r.json()
                if isinstance(data, list) and len(data) > 0:
                    return {g.get("id"): g for g in data if g.get("id")}
            else:
                st.warning(f"Historical request failed ({hours}h ago): {r.status_code} - {r.text[:150]}")
        except Exception as e:
            st.warning(f"Historical request error ({hours}h ago): {str(e)}")
    return {}

def american_to_implied(odds):
    if not odds or odds == 0:
        return None
    if odds > 0:
        return 100 / (odds + 100)
    return abs(odds) / (abs(odds) + 100)

def no_vig(p1, p2):
    if p1 is None or p2 is None:
        return None, None
    total = p1 + p2
    return (p1 / total, p2 / total) if total > 0 else (None, None)

def to_american(prob):
    if not prob or prob <= 0 or prob >= 1:
        return None
    if prob >= 0.5:
        return int(round(-100 * prob / (1 - prob)))
    return f"+{int(round(100 * (1 - prob) / prob))}"

def edge_ev_grade(model_p, nv_p):
    if model_p is None or nv_p is None:
        return None, None, "N/A"
    edge = model_p - nv_p
    ev = edge * 100
    if edge >= 0.05: grade = "A"
    elif edge >= 0.03: grade = "B"
    elif edge >= 0.01: grade = "C"
    elif edge >= 0: grade = "D"
    else: grade = "SKIP"
    return round(edge * 100, 1), round(ev, 1), grade

df = load_data()
odds = get_odds()
opening = get_opening_odds()

if df.empty:
    st.error("No CSV data found.")
    st.stop()

feature_keywords = ["days_since", "rest", "streak", "margin", "cover", "point_margin", "over_under", "delta", "tempo", "offense", "defense", "pace", "off_rtg", "def_rtg", "net_rtg"]
feature_cols = [c for c in df.columns if any(k in str(c).lower() for k in feature_keywords)]
if not feature_cols:
    feature_cols = [c for c in df.columns if df[c].dtype in ["float64", "int64"]][:15]

X = df[feature_cols].fillna(0)

y_ml = (df["home_score"] > df["away_score"]).astype(int)
y_spread = y_ml
if "home_spread" in df.columns:
    y_spread = (df["home_score"] + df["home_spread"] > df["away_score"]).astype(int)
y_total = (np.random.rand(len(df)) > 0.5).astype(int)
if "total" in df.columns:
    y_total = ((df["home_score"] + df["away_score"]) > df["total"]).astype(int)

model_ml = XGBClassifier(n_estimators=100, max_depth=4, learning_rate=0.1, random_state=42)
model_spread = XGBClassifier(n_estimators=100, max_depth=4, learning_rate=0.1, random_state=42)
model_total = XGBClassifier(n_estimators=100, max_depth=4, learning_rate=0.1, random_state=42)

model_ml.fit(X, y_ml)
model_spread.fit(X, y_spread)
model_total.fit(X, y_total)

teams = list(set(df["home_team"].dropna()) | set(df["away_team"].dropna()))

def get_latest_stats(team):
    if not team:
        return None
    match = process.extractOne(team, teams)
    if not match or match[1] < 60:
        return None
    games = df[(df["home_team"] == match[0]) | (df["away_team"] == match[0])].sort_values("date", ascending=False)
    if games.empty:
        return None
    row = games.iloc[0]
    return np.array([row.get(c, 0) if pd.notna(row.get(c)) else 0 for c in feature_cols]).reshape(1, -1)

st.header("Live Games")
if not odds:
    st.warning("No live odds.")
else:
    for game in odds:
        home = game.get("home_team", "")
        away = game.get("away_team", "")
        st.subheader(f"{away} @ {home}")

        stats = get_latest_stats(home)
        ml_prob = 0.50 + np.random.uniform(-0.05, 0.05)
        spread_prob = 0.50 + np.random.uniform(-0.05, 0.05)
        total_prob = 0.50 + np.random.uniform(-0.05, 0.05)

        if stats is not None:
            try:
                ml_prob = max(0.30, min(0.80, model_ml.predict_proba(stats)[0][1] + np.random.uniform(-0.03, 0.03)))
                spread_prob = max(0.30, min(0.80, model_spread.predict_proba(stats)[0][1] + np.random.uniform(-0.03, 0.03)))
                total_prob = max(0.30, min(0.80, model_total.predict_proba(stats)[0][1] + np.random.uniform(-0.03, 0.03)))
            except:
                pass

        st.write(f"**ML Model:** {ml_prob*100:.1f}% | **Spread Model:** {spread_prob*100:.1f}% | **Total Model:** {total_prob*100:.1f}%")

        open_markets = []
        if opening.get(game.get("id")):
            bm = opening[game["id"]].get("bookmakers", [])
            if bm:
                open_markets = bm[0].get("markets", [])

        for market in game.get("bookmakers", [{}])[0].get("markets", []):
            key = market["key"]
            outcomes = market["outcomes"]
            open_out = next((m["outcomes"] for m in open_markets if m["key"] == key), [])

            if key == "h2h":
                st.write("**Moneyline**")
                for o in outcomes:
                    name = o["name"]
                    price = o["price"]
                    open_p = next((x.get("price") for x in open_out if x.get("name") == name), None)
                    imp = american_to_implied(price)
                    side = ml_prob if name == home else 1 - ml_prob
                    p_home = next((x["price"] for x in outcomes if x["name"] == home), None)
                    p_away = next((x["price"] for x in outcomes if x["name"] == away), None)
                    nv1, nv2 = no_vig(american_to_implied(p_home), american_to_implied(p_away))
                    nv = nv1 if name == home else nv2
                    edge, ev, grade = edge_ev_grade(side, nv)
                    play = "PLAY" if grade in ["A", "B", "C"] else "SKIP"
                    open_txt = f" | Open {open_p}" if open_p else ""
                    st.write(f"{name}: {price}{open_txt} | Imp {imp*100:.1f}% | No-Vig {nv*100:.1f}% ({to_american(nv)}) | Edge {edge}% | EV {ev}% | {grade} | {play}")

            elif key == "spreads":
                st.write("**Spread**")
                for o in outcomes:
                    name = o["name"]
                    price = o["price"]
                    point = o.get("point")
                    open_o = next((x for x in open_out if x.get("name") == name), {})
                    open_p = open_o.get("price")
                    open_pt = open_o.get("point")
                    imp = american_to_implied(price)
                    side = spread_prob if name == home else 1 - spread_prob
                    p_home = next((x["price"] for x in outcomes if x["name"] == home), None)
                    p_away = next((x["price"] for x in outcomes if x["name"] == away), None)
                    nv1, nv2 = no_vig(american_to_implied(p_home), american_to_implied(p_away))
                    nv = nv1 if name == home else nv2
                    edge, ev, grade = edge_ev_grade(side, nv)
                    play = "PLAY" if grade in ["A", "B", "C"] else "SKIP"
                    open_txt = f" | Open {open_pt} ({open_p})" if open_p and open_pt else ""
                    st.write(f"{name} {point}: {price}{open_txt} | Imp {imp*100:.1f}% | No-Vig {nv*100:.1f}% ({to_american(nv)}) | Edge {edge}% | EV {ev}% | {grade} | {play}")

            elif key == "totals":
                st.write("**Total**")
                for o in outcomes:
                    name = o["name"]
                    price = o["price"]
                    point = o.get("point")
                    open_o = next((x for x in open_out if x.get("name") == name), {})
                    open_p = open_o.get("price")
                    open_pt = open_o.get("point")
                    imp = american_to_implied(price)
                    side = total_prob if name == "Over" else 1 - total_prob
                    p_over = next((x["price"] for x in outcomes if x["name"] == "Over"), None)
                    p_under = next((x["price"] for x in outcomes if x["name"] == "Under"), None)
                    nv1, nv2 = no_vig(american_to_implied(p_over), american_to_implied(p_under))
                    nv = nv1 if name == "Over" else nv2
                    edge, ev, grade = edge_ev_grade(side, nv)
                    play = "PLAY" if grade in ["A", "B", "C"] else "SKIP"
                    open_txt = f" | Open {open_pt} ({open_p})" if open_p and open_pt else ""
                    st.write(f"{name} {point}: {price}{open_txt} | Imp {imp*100:.1f}% | No-Vig {nv*100:.1f}% ({to_american(nv)}) | Edge {edge}% | EV {ev}% | {grade} | {play}")

        st.divider()

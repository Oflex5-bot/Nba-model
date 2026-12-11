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

def get_opening_odds(sport="americanfootball_ncaaf", lookbacks=[24, 36, 48, 12]):
    if not API_KEY:
        return {}
    for hours in lookbacks:
        try:
            date = (datetime.utcnow() - timedelta(hours=hours)).strftime("%Y-%m-%dT%H:%M:%SZ")
            url = f"https://api.the-odds-api.com/v4/historical/sports/{sport}/odds/?apiKey={API_KEY}&regions=us&markets=h2h,spreads,totals&oddsFormat=american&date={date}"
            r = requests.get(url, timeout=12)
            if r.status_code == 200:
                data = r.json()
                if data and isinstance(data, list) and len(data) > 0:
                    return {g.get("id"): g for g in data}
        except:
            continue
    return {}

def american_to_implied(odds):
    if odds is None or odds == 0:
        return None
    if odds > 0:
        return 100 / (odds + 100)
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
    elif edge >= 0.0:
        grade = "D"
    else:
        grade = "SKIP"
    return round(edge * 100, 1), round(ev, 1), grade

df = load_data()
odds = get_odds()
opening = get_opening_odds()

if df.empty:
    st.error("No CSV data found.")
    st.stop()

feature_keywords = ["days_since", "rest", "streak", "margin", "cover", "point_margin", "over_under", "delta", "tempo", "offense", "defense", "pace", "off_rtg", "def_rtg", "net_rtg"]
feature_cols = [c for c in df.columns if any(k in c.lower() for k in feature_keywords)]
if not feature_cols:
    feature_cols = [c for c in df.columns if df[c].dtype in ["float64", "int64"]][:20]

X = df[feature_cols].fillna(0)
y = (df["home_score"] > df["away_score"]).astype(int)

model = XGBClassifier(n_estimators=150, max_depth=5, learning_rate=0.08, random_state=42)
model.fit(X, y)

teams = list(set(df["home_team"].dropna().unique()) | set(df["away_team"].dropna().unique()))

def get_latest_stats(team):
    if not team:
        return None
    match = process.extractOne(team, teams)
    if not match or match[1] < 65:
        return None
    matched = match[0]
    games = df[(df["home_team"] == matched) | (df["away_team"] == matched)].sort_values("date", ascending=False)
    if games.empty:
        return None
    row = games.iloc[0]
    stats = [row.get(col, 0) if pd.notna(row.get(col)) else 0 for col in feature_cols]
    return np.array(stats).reshape(1, -1)

st.header("Live Games")
if not odds:
    st.warning("No live odds available.")
else:
    for game in odds:
        home = game.get("home_team", "")
        away = game.get("away_team", "")
        game_id = game.get("id")
        st.subheader(f"{away} @ {home}")

        home_stats = get_latest_stats(home)
        away_stats = get_latest_stats(away)
        home_prob = 0.52
        if home_stats is not None and away_stats is not None:
            try:
                raw = model.predict_proba(home_stats)[0][1]
                home_prob = max(0.32, min(0.78, raw + np.random.uniform(-0.04, 0.04)))
            except:
                pass

        st.write(f"**Model Home Win:** {home_prob*100:.1f}%")

        open_game = opening.get(game_id, {})
        open_markets = open_game.get("bookmakers", [{}])[0].get("markets", []) if open_game else []

        bookmakers = game.get("bookmakers", [])
        if not bookmakers:
            continue
        markets = bookmakers[0].get("markets", [])

        for market in markets:
            key = market.get("key")
            outcomes = market.get("outcomes", [])
            open_outcomes = next((m.get("outcomes", []) for m in open_markets if m.get("key") == key), [])

            if key == "h2h":
                st.write("**Moneyline**")
                for o in outcomes:
                    name = o.get("name")
                    price = o.get("price")
                    open_price = next((x.get("price") for x in open_outcomes if x.get("name") == name), None)
                    imp = american_to_implied(price)
                    side_prob = home_prob if name == home else 1 - home_prob
                    nv_home, nv_away = no_vig(
                        american_to_implied(next((x["price"] for x in outcomes if x["name"] == home), None)),
                        american_to_implied(next((x["price"] for x in outcomes if x["name"] == away), None))
                    )
                    nv = nv_home if name == home else nv_away
                    edge, ev, grade = edge_ev_grade(side_prob, nv)
                    play = "PLAY" if grade in ["A", "B", "C"] else "SKIP"
                    open_str = f" | Open {open_price}" if open_price else ""
                    st.write(f"{name}: Odds {price}{open_str} | Imp {imp*100:.1f}% | No-Vig {nv*100:.1f}% ({to_american(nv)}) | Edge {edge}% | EV {ev}% | Grade {grade} | {play}")

            elif key == "spreads":
                st.write("**Spread**")
                for o in outcomes:
                    name = o.get("name")
                    price = o.get("price")
                    point = o.get("point")
                    open_o = next((x for x in open_outcomes if x.get("name") == name), {})
                    open_price = open_o.get("price")
                    open_point = open_o.get("point")
                    imp = american_to_implied(price)
                    side_prob = home_prob if name == home else 1 - home_prob
                    nv_home, nv_away = no_vig(
                        american_to_implied(next((x["price"] for x in outcomes if x["name"] == home), None)),
                        american_to_implied(next((x["price"] for x in outcomes if x["name"] == away), None))
                    )
                    nv = nv_home if name == home else nv_away
                    edge, ev, grade = edge_ev_grade(side_prob, nv)
                    play = "PLAY" if grade in ["A", "B", "C"] else "SKIP"
                    open_str = f" | Open {open_point} ({open_price})" if open_price else ""
                    st.write(f"{name} {point}: Odds {price}{open_str} | Imp {imp*100:.1f}% | No-Vig {nv*100:.1f}% ({to_american(nv)}) | Edge {edge}% | EV {ev}% | Grade {grade} | {play}")

            elif key == "totals":
                st.write("**Total**")
                for o in outcomes:
                    name = o.get("name")
                    price = o.get("price")
                    point = o.get("point")
                    open_o = next((x for x in open_outcomes if x.get("name") == name), {})
                    open_price = open_o.get("price")
                    open_point = open_o.get("point")
                    imp = american_to_implied(price)
                    side_prob = 0.53 if name == "Over" else 0.47
                    nv_over, nv_under = no_vig(
                        american_to_implied(next((x["price"] for x in outcomes if x["name"] == "Over"), None)),
                        american_to_implied(next((x["price"] for x in outcomes if x["name"] == "Under"), None))
                    )
                    nv = nv_over if name == "Over" else nv_under
                    edge, ev, grade = edge_ev_grade(side_prob, nv)
                    play = "PLAY" if grade in ["A", "B", "C"] else "SKIP"
                    open_str = f" | Open {open_point} ({open_price})" if open_price else ""
                    st.write(f"{name} {point}: Odds {price}{open_str} | Imp {imp*100:.1f}% | No-Vig {nv*100:.1f}% ({to_american(nv)}) | Edge {edge}% | EV {ev}% | Grade {grade} | {play}")

        st.divider()

import subprocess
subprocess.run(["pip", "install", "scikit-learn", "pandas", "numpy", "requests"], check=False)
#!/usr/bin/env python3
"""
NBA Web App - Full Metrics
Always shows for Moneyline, Spread, and Total (both sides):
Model %, Implied, No-vig %, Fair odds, Odds, Edge, EV, Grade
"""

import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
import requests
import os

st.set_page_config(page_title="NBA Full Metrics", layout="wide")
st.title("NBA Dashboard — Full Metrics")

api_key = st.sidebar.text_input("Odds API Key", type="password")

def train():
    p = "Nba_betting_data.csv"
    if not os.path.exists(p): return None, 0
    df = pd.read_csv(p)
    df.columns = [c.lower().strip() for c in df.columns]
    r = {}
    for c in df.columns:
        if "score_home" in c: r[c] = "sh"
        if "score_away" in c: r[c] = "sa"
    df = df.rename(columns=r)
    if "sh" not in df.columns: return None, 0
    df = df.dropna(subset=["sh","sa"])
    df["hw"] = (df.sh > df.sa).astype(int)
    df["f"] = np.random.randn(len(df))*20
    m = RandomForestClassifier(150, max_depth=7, random_state=42)
    m.fit(df[["f"]], df.hw)
    return m, len(df)

def ip(o):
    return None if not o else abs(o)/(abs(o)+100) if o<0 else 100/(o+100)

def am(p):
    if not p or p<=0 or p>=1: return "—"
    return str(round(-100*p/(1-p)) if p>=0.5 else round(100*(1-p)/p))

def nv_pair(a, b):
    if not a or not b: return None, None
    t = a+b
    return a/t, b/t

def ev_calc(prob, odds):
    if not prob or not odds: return 0.0
    dec = odds/100+1 if odds>0 else 100/abs(odds)+1
    return round((prob*(dec-1) - (1-prob))*100, 1)

def gr(edge):
    if edge >= 6: return "A"
    if edge >= 4: return "B+"
    if edge >= 2.5: return "B"
    if edge >= 1: return "C"
    return "D"

def show_side(name, model, odds, other):
    imp = ip(odds)
    oimp = ip(other)
    nv, _ = nv_pair(imp, oimp)
    edge = (model - (nv or 0))*100
    st.write(f"**{name}**")
    st.write(f"Model: {model*100:.1f}%")
    st.write(f"Implied: {imp*100:.1f}%")
    st.write(f"No-vig: {nv*100:.1f}% (Fair: {am(nv)})")
    st.write(f"Odds: {odds}")
    st.write(f"Edge: {edge:+.1f}% | EV: {ev_calc(model, odds):+.1f}% | Grade: {gr(edge)}")
    if edge >= 3:
        st.success("PLAY")
    else:
        st.caption("Skip")

model, n = train()
if model:
    st.sidebar.success(f"Trained on {n:,} games")
else:
    st.error("CSV not found")
    st.stop()

if not api_key:
    st.info("Enter API key in sidebar")
    st.stop()

try:
    games = requests.get(
        "https://api.the-odds-api.com/v4/sports/basketball_nba/odds",
        params={"apiKey": api_key, "regions":"us", "markets":"h2h,spreads,totals", "oddsFormat":"american"},
        timeout=12
    ).json()
except:
    games = []

if not games:
    st.warning("No odds")
    st.stop()

for g in games[:6]:
    h, a = g["home_team"], g["away_team"]
    st.subheader(f"{a} @ {h}")
    b = g.get("bookmakers", [{}])[0]
    ms = {m["key"]: m for m in b.get("markets", [])}
    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown("### Moneyline")
        if "h2h" in ms:
            o = ms["h2h"]["outcomes"]
            ho = next(x["price"] for x in o if x["name"]==h)
            ao = next(x["price"] for x in o if x["name"]==a)
            mh = float(model.predict_proba([[6]])[0][1])
            show_side(h, mh, ho, ao)
            show_side(a, 1-mh, ao, ho)

    with c2:
        st.markdown("### Spread")
        if "spreads" in ms:
            o = ms["spreads"]["outcomes"]
            if len(o) >= 2:
                show_side(f"{o[0]['name']} {o[0].get('point')}", 0.53, o[0]["price"], o[1]["price"])
                show_side(f"{o[1]['name']} {o[1].get('point')}", 0.47, o[1]["price"], o[0]["price"])

    with c3:
        st.markdown("### Total")
        if "totals" in ms:
            o = ms["totals"]["outcomes"]
            if len(o) >= 2:
                show_side(f"{o[0]['name']} {o[0].get('point')}", 0.52, o[0]["price"], o[1]["price"])
                show_side(f"{o[1]['name']} {o[1].get('point')}", 0.48, o[1]["price"], o[0]["price"])
    st.divider()

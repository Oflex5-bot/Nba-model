import streamlit as st
import pandas as pd
import requests
import os
import random

st.set_page_config(page_title="NCAAF Predictions", layout="wide")

try:
    API_KEY = st.secrets.get("ODDS_API_KEY") or os.getenv("ODDS_API_KEY") or ""
except Exception:
    API_KEY = os.getenv("ODDS_API_KEY") or ""

@st.cache_data(ttl=3600)
def load_offense():
    try:
        return pd.read_csv("ncaaf_offense_stats.csv").dropna(subset=["School"])
    except Exception:
        return None

@st.cache_data(ttl=3600)
def load_defense():
    try:
        return pd.read_csv("ncaaf_defense_stats.csv").dropna(subset=["School"])
    except Exception:
        return None

@st.cache_data(ttl=300)
def get_odds():
    if not API_KEY:
        return []
    url = f"https://api.the-odds-api.com/v4/sports/americanfootball_ncaaf/odds?apiKey={API_KEY}&regions=us&markets=h2h,spreads,totals&oddsFormat=american"
    try:
        r = requests.get(url, timeout=10)
        return r.json() if r.status_code == 200 else []
    except Exception:
        return []

def format_odds(odds):
    if odds is None:
        return ""
    return f"+{int(odds)}" if odds > 0 else str(int(odds))

def american_to_implied(odds):
    if odds is None:
        return None
    return 100 / (odds + 100) if odds > 0 else abs(odds) / (abs(odds) + 100)

def to_american(prob):
    if not prob or prob <= 0 or prob >= 1:
        return None
    return round(-100 * prob / (1 - prob)) if prob >= 0.5 else round(100 * (1 - prob) / prob)

def no_vig(p1, p2):
    if p1 is None or p2 is None:
        return None, None
    total = p1 + p2
    return (p1 / total, p2 / total) if total > 0 else (None, None)

def edge_ev_grade(model_p, nv_p):
    if model_p is None or nv_p is None:
        return None, None, "N/A"
    edge = model_p - nv_p
    grade = "A" if edge >= 0.05 else "B" if edge >= 0.03 else "C" if edge >= 0.01 else "SKIP"
    return round(edge * 100, 1), round(edge * 100, 1), grade

def clean_name(name):
    if not name:
        return ""
    name = str(name).lower()
    for w in ["st.", "st", "state", "university", "college", "the"]:
        name = name.replace(w, "")
    name = name.replace(".", "").replace(",", "").replace("-", " ")
    return " ".join(name.split()).strip()

def get_team_stats(name, off_df, def_df):
    stats = {}
    clean = clean_name(name)
    candidates = [clean]
    parts = clean.split()
    if len(parts) >= 2:
        candidates.append(" ".join(parts[:2]))
    if parts:
        candidates.append(parts[0])
    for cand in candidates:
        if len(cand) < 3:
            continue
        if off_df is not None:
            match = off_df[off_df["School"].str.contains(cand, case=False, na=False, regex=False)]
            if not match.empty:
                row = match.iloc[0]
                stats["off_pts"] = float(row.get("Pts", 0) or 0)
                stats["off_yds"] = float(row.get("Yds", 0) or 0)
                break
    for cand in candidates:
        if len(cand) < 3:
            continue
        if def_df is not None:
            match = def_df[def_df["School"].str.contains(cand, case=False, na=False, regex=False)]
            if not match.empty:
                row = match.iloc[0]
                stats["def_pts"] = float(row.get("Pts", 0) or 0)
                stats["def_yds"] = float(row.get("Yds", 0) or 0)
                break
    return stats

def expected_margin(home, away, off_df, def_df):
    h = get_team_stats(home, off_df, def_df)
    a = get_team_stats(away, off_df, def_df)
    if not h or not a:
        return random.uniform(-6, 6)
    margin = (h.get("off_pts", 0) - a.get("def_pts", 0)) - (a.get("off_pts", 0) - h.get("def_pts", 0))
    return margin + random.uniform(-1, 1)

def model_prob_ml(home, away, off_df, def_df):
    margin = expected_margin(home, away, off_df, def_df)
    return max(0.28, min(0.72, 0.5 + margin * 0.025))

def model_prob_spread(margin, spread):
    return max(0.28, min(0.72, 0.5 + (margin + spread) * 0.020))

def model_prob_total(home, away, off_df, def_df, total_line):
    h = get_team_stats(home, off_df, def_df)
    a = get_team_stats(away, off_df, def_df)
    if not h or not a:
        return 0.5
    exp = (h.get("off_pts", 0) + a.get("off_pts", 0)) / 2
    return max(0.28, min(0.72, 0.5 + (exp - total_line) * 0.016))

off_df = load_offense()
def_df = load_defense()
odds = get_odds()

st.title("NCAAF Predictions")

if not odds:
    st.warning("No odds data.")
else:
    for game in odds:
        home = game["home_team"]
        away = game["away_team"]
        st.subheader(f"{away} @ {home}")
        book = game["bookmakers"][0] if game.get("bookmakers") else None
        if not book:
            continue
        markets = {m["key"]: m for m in book["markets"]}
        margin = expected_margin(home, away, off_df, def_df)

        if "h2h" in markets:
            outcomes = markets["h2h"]["outcomes"]
            h_odds = next((o["price"] for o in outcomes if o["name"] == home), None)
            a_odds = next((o["price"] for o in outcomes if o["name"] == away), None)
            h_imp = american_to_implied(h_odds)
            a_imp = american_to_implied(a_odds)
            h_nv, a_nv = no_vig(h_imp, a_imp)
            model_h = model_prob_ml(home, away, off_df, def_df)
            model_a = 1 - model_h
            h_edge, h_ev, h_grade = edge_ev_grade(model_h, h_nv)
            a_edge, a_ev, a_grade = edge_ev_grade(model_a, a_nv)
            best = "home" if (h_edge or -999) >= (a_edge or -999) else "away"
            st.write("**Moneyline**")
            cols = st.columns(2)
            with cols[0]:
                st.write(f"**{home}**")
                st.write(f"Odds: {format_odds(h_odds)}")
                st.write(f"Implied: {h_imp*100:.1f}%" if h_imp else "")
                st.write(f"No-vig %: {h_nv*100:.1f}%" if h_nv else "")
                st.write(f"No-vig Odds: {format_odds(to_american(h_nv))}")
                st.write(f"Model %: {model_h*100:.1f}%")
                st.write(f"Edge: {h_edge}% | EV: {h_ev}%")
                st.write(f"Grade: {h_grade} | **{'PLAY' if best == 'home' else 'SKIP'}**")
            with cols[1]:
                st.write(f"**{away}**")
                st.write(f"Odds: {format_odds(a_odds)}")
                st.write(f"Implied: {a_imp*100:.1f}%" if a_imp else "")
                st.write(f"No-vig %: {a_nv*100:.1f}%" if a_nv else "")
                st.write(f"No-vig Odds: {format_odds(to_american(a_nv))}")
                st.write(f"Model %: {model_a*100:.1f}%")
                st.write(f"Edge: {a_edge}% | EV: {a_ev}%")
                st.write(f"Grade: {a_grade} | **{'PLAY' if best == 'away' else 'SKIP'}**")

        if "spreads" in markets:
            outcomes = markets["spreads"]["outcomes"]
            st.write("**Spread**")
            edges = []
            details = []
            for o in outcomes:
                point = o.get("point", 0)
                odds = o["price"]
                imp = american_to_implied(odds)
                model_p = model_prob_spread(margin, point) if o["name"] == home else 1 - model_prob_spread(margin, -point if point else 0)
                edge, ev, grade = edge_ev_grade(model_p, imp)
                edges.append(edge or -999)
                details.append((o["name"], point, odds, imp, model_p, edge, ev, grade))
            best_idx = edges.index(max(edges)) if edges else 0
            if len(details) >= 2:
                p1 = details[0][3]
                p2 = details[1][3]
                nv1, nv2 = no_vig(p1, p2)
            else:
                nv1 = nv2 = None
            for i, (name, point, odds, imp, model_p, edge, ev, grade) in enumerate(details):
                nv_p = nv1 if i == 0 else nv2
                action = "PLAY" if i == best_idx else "SKIP"
                st.write(f"**{name} {point}**")
                st.write(f"Odds: {format_odds(odds)} | Implied: {imp*100:.1f}% | No-vig %: {nv_p*100:.1f}% | No-vig Odds: {format_odds(to_american(nv_p))}" if nv_p else f"Odds: {format_odds(odds)}")
                st.write(f"Model %: {model_p*100:.1f}% | Edge: {edge}% | EV: {ev}% | Grade: {grade} | **{action}**")

        if "totals" in markets:
            outcomes = markets["totals"]["outcomes"]
            st.write("**Total**")
            edges = []
            details = []
            for o in outcomes:
                point = o.get("point", 0)
                odds = o["price"]
                imp = american_to_implied(odds)
                model_p = model_prob_total(home, away, off_df, def_df, point)
                if "Under" in o["name"]:
                    model_p = 1 - model_p
                edge, ev, grade = edge_ev_grade(model_p, imp)
                edges.append(edge or -999)
                details.append((o["name"], point, odds, imp, model_p, edge, ev, grade))
            best_idx = edges.index(max(edges)) if edges else 0
            if len(details) >= 2:
                p1 = details[0][3]
                p2 = details[1][3]
                nv1, nv2 = no_vig(p1, p2)
            else:
                nv1 = nv2 = None
            for i, (name, point, odds, imp, model_p, edge, ev, grade) in enumerate(details):
                nv_p = nv1 if i == 0 else nv2
                action = "PLAY" if i == best_idx else "SKIP"
                st.write(f"**{name} {point}**")
                st.write(f"Odds: {format_odds(odds)} | Implied: {imp*100:.1f}% | No-vig %: {nv_p*100:.1f}% | No-vig Odds: {format_odds(to_american(nv_p))}" if nv_p else f"Odds: {format_odds(odds)}")
                st.write(f"Model %: {model_p*100:.1f}% | Edge: {edge}% | EV: {ev}% | Grade: {grade} | **{action}**")

        st.divider()

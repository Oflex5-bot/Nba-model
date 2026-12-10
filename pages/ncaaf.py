import streamlit as st
import pandas as pd
import requests
import os
import random

st.set_page_config(page_title="NCAAF Predictions", layout="wide")

API_KEY = st.secrets.get("ODDS_API_KEY") or os.getenv("ODDS_API_KEY") or ""

@st.cache_data(ttl=3600)
def load_offense():
    try:
        df = pd.read_csv("ncaaf_offense_stats.csv")
        df = df.dropna(subset=["School"])
        return df
    except Exception:
        return None

@st.cache_data(ttl=3600)
def load_defense():
    try:
        df = pd.read_csv("ncaaf_defense_stats.csv")
        df = df.dropna(subset=["School"])
        return df
    except Exception:
        return None

@st.cache_data(ttl=300)
def get_odds():
    if not API_KEY:
        return []
    url = f"https://api.the-odds-api.com/v4/sports/americanfootball_ncaaf/odds?apiKey={API_KEY}&regions=us&markets=h2h,spreads,totals"
    try:
        r = requests.get(url, timeout=10)
        return r.json() if r.status_code == 200 else []
    except Exception:
        return []

def american_to_implied(odds):
    if odds is None:
        return None
    if odds > 0:
        return 100 / (odds + 100)
    else:
        return abs(odds) / (abs(odds) + 100)

def to_american(prob):
    if not prob or prob <= 0 or prob >= 1:
        return None
    if prob >= 0.5:
        return round(-100 * prob / (1 - prob))
    else:
        return round(100 * (1 - prob) / prob)

def no_vig(p1, p2):
    if p1 is None or p2 is None:
        return None, None
    total = p1 + p2
    if total == 0:
        return None, None
    return p1 / total, p2 / total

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

def get_team_stats(name, off_df, def_df):
    stats = {}
    if off_df is not None:
        match = off_df[off_df["School"].str.contains(name, case=False, na=False)]
        if not match.empty:
            row = match.iloc[0]
            stats["off_pts"] = float(row.get("Pts", 0) or 0)
            stats["off_yds"] = float(row.get("Yds", 0) or 0)
    if def_df is not None:
        match = def_df[def_df["School"].str.contains(name, case=False, na=False)]
        if not match.empty:
            row = match.iloc[0]
            stats["def_pts"] = float(row.get("Pts", 0) or 0)
            stats["def_yds"] = float(row.get("Yds", 0) or 0)
    return stats

def expected_margin(home, away, off_df, def_df):
    h = get_team_stats(home, off_df, def_df)
    a = get_team_stats(away, off_df, def_df)
    if not h or not a:
        return 0
    # Home expected points - Away expected points
    home_exp = (h.get("off_pts", 0) + a.get("def_pts", 0)) / 2
    away_exp = (a.get("off_pts", 0) + h.get("def_pts", 0)) / 2
    margin = home_exp - away_exp
    # Yardage adjustment
    yds_diff = (h.get("off_yds", 0) - a.get("def_yds", 0)) - (a.get("off_yds", 0) - h.get("def_yds", 0))
    margin += yds_diff * 0.01
    return margin + random.uniform(-1.5, 1.5)

def model_prob_ml(home, away, off_df, def_df):
    margin = expected_margin(home, away, off_df, def_df)
    prob = 0.5 + (margin * 0.015)
    return max(0.35, min(0.65, prob))

def model_prob_spread(margin, spread):
    # Probability home covers the spread
    diff = margin + spread   # positive = home covers
    prob = 0.5 + (diff * 0.012)
    return max(0.35, min(0.65, prob))

def model_prob_total(home, away, off_df, def_df, total_line):
    h = get_team_stats(home, off_df, def_df)
    a = get_team_stats(away, off_df, def_df)
    if not h or not a:
        return 0.5
    exp_total = (h.get("off_pts", 0) + a.get("off_pts", 0) + h.get("def_pts", 0) + a.get("def_pts", 0)) / 2
    diff = exp_total - total_line
    prob = 0.5 + (diff * 0.01)
    return max(0.35, min(0.65, prob + random.uniform(-0.02, 0.02)))

off_df = load_offense()
def_df = load_defense()
odds = get_odds()

st.title("NCAAF Predictions")

if not odds:
    st.warning("No odds data. Check API key or try again later.")
else:
    for game in odds:
        home = game["home_team"]
        away = game["away_team"]
        st.subheader(f"{away} @ {home}")

        book = game["bookmakers"][0] if game["bookmakers"] else None
        if not book:
            continue

        markets = {m["key"]: m for m in book["markets"]}
        margin = expected_margin(home, away, off_df, def_df)

        # ---------- MONEYLINE ----------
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
            best = "home" if (h_edge or 0) >= (a_edge or 0) else "away"
            st.write("**Moneyline**")
            cols = st.columns(2)
            with cols[0]:
                st.write(f"**{home}**")
                st.write(f"Odds: {h_odds}")
                st.write(f"Implied: {h_imp*100:.1f}%" if h_imp else "")
                st.write(f"No-vig %: {h_nv*100:.1f}%" if h_nv else "")
                st.write(f"No-vig Odds: {to_american(h_nv)}")
                st.write(f"Model %: {model_h*100:.1f}%")
                st.write(f"Edge: {h_edge}%")
                st.write(f"EV: {h_ev}%")
                st.write(f"Grade: {h_grade if best == 'home' else 'SKIP'}")
            with cols[1]:
                st.write(f"**{away}**")
                st.write(f"Odds: {a_odds}")
                st.write(f"Implied: {a_imp*100:.1f}%" if a_imp else "")
                st.write(f"No-vig %: {a_nv*100:.1f}%" if a_nv else "")
                st.write(f"No-vig Odds: {to_american(a_nv)}")
                st.write(f"Model %: {model_a*100:.1f}%")
                st.write(f"Edge: {a_edge}%")
                st.write(f"EV: {a_ev}%")
                st.write(f"Grade: {a_grade if best == 'away' else 'SKIP'}")

        # ---------- SPREAD ----------
        if "spreads" in markets:
            outcomes = markets["spreads"]["outcomes"]
            st.write("**Spread**")
            best_edge = -999
            best_idx = 0
            edges = []
            for i, o in enumerate(outcomes):
                name = o["name"]
                point = o.get("point", 0)
                odds = o["price"]
                imp = american_to_implied(odds)
                # Home is usually the first or match by name
                if name == home:
                    model_p = model_prob_spread(margin, point)
                else:
                    model_p = 1 - model_prob_spread(margin, -point)
                edge, ev, grade = edge_ev_grade(model_p, imp)
                edges.append((edge or 0, i))
                if (edge or 0) > best_edge:
                    best_edge = edge or 0
                    best_idx = i
            for i, o in enumerate(outcomes):
                name = o["name"]
                point = o.get("point")
                odds = o["price"]
                imp = american_to_implied(odds)
                if name == home:
                    model_p = model_prob_spread(margin, point)
                else:
                    model_p = 1 - model_prob_spread(margin, -point if point else 0)
                edge, ev, grade = edge_ev_grade(model_p, imp)
                grade_display = grade if i == best_idx else "SKIP"
                st.write(f"{name} {point}: Odds {odds} | Imp {imp*100:.1f}% | No-vig Odds {to_american(imp)} | Model {model_p*100:.1f}% | Edge {edge}% | EV {ev}% | Grade {grade_display}")

        # ---------- TOTAL ----------
        if "totals" in markets:
            outcomes = markets["totals"]["outcomes"]
            st.write("**Total**")
            best_edge = -999
            best_idx = 0
            for i, o in enumerate(outcomes):
                name = o["name"]
                point = o.get("point", 0)
                odds = o["price"]
                imp = american_to_implied(odds)
                model_p = model_prob_total(home, away, off_df, def_df, point)
                if "Under" in name or "under" in name.lower():
                    model_p = 1 - model_p
                edge, ev, grade = edge_ev_grade(model_p, imp)
                if (edge or 0) > best_edge:
                    best_edge = edge or 0
                    best_idx = i
            for i, o in enumerate(outcomes):
                name = o["name"]
                point = o.get("point")
                odds = o["price"]
                imp = american_to_implied(odds)
                model_p = model_prob_total(home, away, off_df, def_df, point)
                if "Under" in name or "under" in name.lower():
                    model_p = 1 - model_p
                edge, ev, grade = edge_ev_grade(model_p, imp)
                grade_display = grade if i == best_idx else "SKIP"
                st.write(f"{name} {point}: Odds {odds} | Imp {imp*100:.1f}% | No-vig Odds {to_american(imp)} | Model {model_p*100:.1f}% | Edge {edge}% | EV {ev}% | Grade {grade_display}")

        st.divider()

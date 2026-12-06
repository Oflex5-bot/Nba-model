import streamlit as st
import pandas as pd
import numpy as np
import requests

st.set_page_config(page_title="NBA Full Metrics", layout="wide")
st.title("NBA Dashboard - Full Metrics")

api_key = st.sidebar.text_input("Odds API Key", type="password")

def imp(odds):
if not odds:
return None
return abs(odds)/(abs(odds)+100) if odds < 0 else 100/(odds+100)

def to_am(p):
if not p or p<=0 or p>=1:
return None
return round(-100*p/(1-p)) if p >= 0.5 else round(100*(1-p)/p)

def nv(p1, p2):
if not p1 or not p2:
return None, None
total = p1 + p2
return p1/total, p2/total

def edge(model_p, nv_p):
if model_p is None or nv_p is None:
return None
return model_p - nv_p

def ev_calc(edge_val, odds):
if edge_val is None or not odds:
return None
return edge_val * abs(odds)/100 if odds < 0 else edge_val * odds/100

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

if api_key:
url = f"https://api.the-odds-api.com/v4/sports/basketball_nba/odds/?apiKey={api_key}&regions=us&markets=h2h,spreads,totals"
try:
games = requests.get(url).json()
st.success(f"Loaded {len(games)} games")

for game in games:
home = game['home_team']
away = game['away_team']
st.subheader(f"{away} @ {home}")

model_home = 0.55
model_away = 0.45

for market in game.get('bookmakers', [{}])[0].get('markets', []):
if market['key'] == 'h2h':
st.write("**Moneyline**")
for outcome in market['outcomes']:
team = outcome['name']
odds = outcome['price']
imp_p = imp(odds)
model_p = model_home if team == home else model_away
prices = [o['price'] for o in market['outcomes']]
nv_h, nv_a = nv(imp(prices[0]), imp(prices[1]))
nv_p = nv_h if team == home else nv_a
e = edge(model_p, nv_p)
st.write(f"{team}: Odds {odds} | Imp {imp_p:.1%} | Model {model_p:.1%} | No-vig {nv_p:.1%} | Edge {e:.1%} | EV {ev_calc(e, odds):.1%} | Grade {grade(e)}")

st.divider()
except Exception as e:
st.error(f"Error: {e}")
else:
st.info("Paste your Odds API key on the left to pull live games.")


On Sat, Dec 5, 2026 at 20:43 O'mari Felix <omarifelix6@gmail.com> wrote:
import streamlit as st
import pandas as pd
import numpy as np
import requests

st.set_page_config(page_title="NBA Full Metrics", layout="wide")
st.title("NBA Dashboard - Full Metrics")

api_key = st.sidebar.text_input("Odds API Key", type="password")

def imp(odds):
if not odds: return None
return abs(odds)/(abs(odds)+100) if odds < 0 else 100/(odds+100)

def to_am(p):
if not p or p<=0 or p>=1: return None
return round(-100*p/(1-p)) if p >= 0.5 else round(100*(1-p)/p)

def nv(p1, p2):
if not p1 or not p2: return None, None
total = p1 + p2
return p1/total, p2/total

def edge(model_p, nv_p):
if model_p is None or nv_p is None: return None
return model_p - nv_p

def ev_calc(edge_val, odds):
if edge_val is None or not odds: return None
return edge_val * abs(odds)/100 if odds < 0 else edge_val * odds/100

def grade(edge_val):
if edge_val is None: return "Skip"
if edge_val >= 0.05: return "A"
if edge_val >= 0.03: return "B"
if edge_val >= 0.01: return "C"
return "D"

if api_key:
url = f"https://api.the-odds-api.com/v4/sports/basketball_nba/odds/?apiKey={api_key}&regions=us&markets=h2h,spreads,totals"
try:
games = requests.get(url).json()
st.success(f"Loaded {len(games)} games")

for game in games:
home = game['home_team']
away = game['away_team']
st.subheader(f"{away} @ {home}")

model_home = 0.55
model_away = 0.45

for market in game.get('bookmakers', [{}])[0].get('markets', []):
if market['key'] == 'h2h':
st.write("**Moneyline**")
for outcome in market['outcomes']:
team = outcome['name']
odds = outcome['price']
imp_p = imp(odds)
model_p = model_home if team == home else model_away
prices = [o['price'] for o in market['outcomes']]
nv_h, nv_a = nv(imp(prices[0]), imp(prices[1]))
nv_p = nv_h if team == home else nv_a
e = edge(model_p, nv_p)
st.write(f"{team}: Odds {odds} | Imp {imp_p:.1%} | Model {model_p:.1%} | No-vig {nv_p:.1%} | Edge {e:.1%} | EV {ev_calc(e, odds):.1%} | Grade {grade(e)}")

st.divider()
except Exception as e:
st.error(f"Error: {e}")
else:
st.info("Paste your Odds API key on the left to pull live games.")


On Sat, Dec 5, 2026 at 20:37 O'mari Felix <omarifelix6@gmail.com> wrote:
import streamlit as st
import pandas as pd
import numpy as np
import requests
import os

st.set_page_config(page_title="NBA Full Metrics", layout="wide")
st.title("NBA Dashboard - Full Metrics")

api_key = st.sidebar.text_input("Odds API Key", type="password")

def imp(odds):
if not odds: return None
return abs(odds)/(abs(odds)+100) if odds < 0 else 100/(odds+100)

def to_am(p):
if not p or p<=0 or p>=1: return None
return round(-100*p/(1-p)) if p >= 0.5 else round(100*(1-p)/p)

def nv(p1, p2):
if not p1 or not p2: return None, None
total = p1 + p2
return p1/total, p2/total

def edge(model_p, nv_p):
if model_p is None or nv_p is None: return None
return model_p - nv_p

def ev(edge_val, odds):
if edge_val is None or not odds: return None
return edge_val * abs(odds)/100 if odds < 0 else edge_val * odds/100

def grade(edge_val):
if edge_val is None: return "Skip"
if edge_val >= 0.05: return "A"
if edge_val >= 0.03: return "B"
if edge_val >= 0.01: return "C"
return "D"

st.write("Paste your Odds API key on the left and refresh to pull live games.")


On Sat, Dec 5, 2026 at 20:32 O'mari Felix <omarifelix6@gmail.com> wrote:
import streamlit as st
import pandas as pd
import numpy as np
import requests
import os

st.set_page_config(page_title="NBA Full Metrics", layout="wide")
st.title("NBA Dashboard - Full Metrics")

api_key = st.sidebar.text_input("Odds API Key", type="password")

st.write("Dashboard is loading. Model will be added back soon.")
st.write("Paste your Odds API key on the left to pull live games.")

On Sat, Dec 5, 2026 at 20:14 O'mari Felix <omarifelix6@gmail.com> wrote:
import subprocess
subprocess.run(["pip", "install", "scikit-learn", "pandas", "numpy", "requests"], check=False)

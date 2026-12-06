import streamlit as st
import requests

st.set_page_config(page_title="NBA Full Metrics", layout="wide")
st.title("NBA Dashboard - Full Metrics")

api_key = st.sidebar.text_input("Odds API Key", type="password")

if api_key:
url = f"https://api.the-odds-api.com/v4/sports/basketball_nba/odds/?apiKey={api_key}&regions=us&markets=h2h"
try:
games = requests.get(url).json()
st.success(f"Loaded {len(games)} games")
for game in games[:10]:
st.write(f"**{game['away_team']} @ {game['home_team']}**")
except Exception as e:
st.error(str(e))
else:
st.info("Paste your Odds API key on the left to pull live games.")

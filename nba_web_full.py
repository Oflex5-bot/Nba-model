import streamlit as st
import requests

st.set_page_config(page_title="NBA Dashboard", layout="wide")
st.title("NBA Dashboard")

api_key = st.sidebar.text_input("Odds API Key", type="password")

if api_key:
  st.write("Key entered. Loading games...")
url = "https://api.the-odds-api.com/v4/sports/basketball_nba/odds/?apiKey=" + api_key + "&regions=us&markets=h2h"
r = requests.get(url)
games = r.json()
st.write(f"Found {len(games)} games")
for g in games:
  st.write(g["away_team"] + " @ " + g["home_team"])
else:
  st.write("Enter your Odds API key on the left.")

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

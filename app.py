"""OtoTahmin Streamlit interface."""
from base64 import b64encode

import streamlit as st

from src.inference import ROOT
from src.december_ui import render_december

st.set_page_config(page_title="OtoTahmin · Araç değerleme", page_icon="🚘",
                   layout="wide", initial_sidebar_state="collapsed")


assets = ROOT / "assets"
art = b64encode((assets / "drive.svg").read_bytes()).decode()
logo = b64encode((assets / "logo.svg").read_bytes()).decode()
st.html(assets / "style.css")
period="Aralık 2025"
st.html(f"""
<div class="mast"><div class="logo">
<img width="34" height="34" alt="" src="data:image/svg+xml;base64,{logo}">oto<span>tahmin</span></div>
<div>Türkiye &nbsp;·&nbsp; {period}</div></div>""")
st.html(f"""
<div class="hero"><small>İKİNCİ EL ARAÇ DEĞERLEME</small>
<h1>Aracının değerini<br><span>keşfet.</span></h1>
<div class="sub">76 marka · 1980–2025 modeller için ilan fiyatı tahmini</div>
<img alt="" src="data:image/svg+xml;base64,{art}"></div>""")
render_december()

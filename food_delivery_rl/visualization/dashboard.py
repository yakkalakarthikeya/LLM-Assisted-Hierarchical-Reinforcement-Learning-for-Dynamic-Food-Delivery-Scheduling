"""Four-page local Hyderabad operations and research workspace."""
import streamlit as st
from food_delivery_rl.visualization.ui import PAGES, theme, brand
from food_delivery_rl.visualization.pages_live import live_page
from food_delivery_rl.visualization.pages_inspector import inspector_page
from food_delivery_rl.visualization.pages_training import training_page
from food_delivery_rl.visualization.pages_research import research_page

st.set_page_config(page_title="Dispatch Lab · Hyderabad", page_icon="◈", layout="wide",
                   initial_sidebar_state="expanded")
theme()
brand()
page = st.sidebar.radio("Workspace", PAGES, label_visibility="collapsed")
st.sidebar.markdown('<div class="brand">REGION</div><div class="muted">HITEC City–Madhapur</div>'
                    '<div class="muted">Hyderabad, Telangana</div>', unsafe_allow_html=True)
st.sidebar.caption("OSM road geometry · simulated traffic")
try:
    {
        PAGES[0]: live_page,
        PAGES[1]: inspector_page,
        PAGES[2]: training_page,
        PAGES[3]: research_page,
    }[page]()
except FileNotFoundError as exc:
    st.error(str(exc))
    st.code("python -m food_delivery_rl.city_map.download", language="powershell")

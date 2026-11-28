import streamlit as st

from frontend.auth_ui import render_auth_gate, render_sidebar_account
from frontend.components import DASHBOARD, EDITOR, HISTORY, SETTINGS, TRANSLATOR, icon, load_styles


st.set_page_config(page_title="Khmer Movie Translator", page_icon=":material/movie:", layout="wide")
load_styles()

if not render_auth_gate():
    st.stop()

destinations = (
    st.Page(DASHBOARD, title="Dashboard", icon=":material/dashboard:", default=True),
    st.Page(TRANSLATOR, title="Movie Translator", icon=":material/movie:", url_path="movie-translator"),
    st.Page(EDITOR, title="Subtitle Editor", icon=":material/subtitles:", url_path="subtitle-editor"),
    st.Page(HISTORY, title="Translation History", icon=":material/history:", url_path="history"),
    st.Page(SETTINGS, title="Settings", icon=":material/settings:", url_path="settings"),
)
page = st.navigation(destinations, position="hidden")

with st.sidebar:
    st.html(
        '<div class="sidebar-brand">'
        f'<span class="brand-icon">{icon("movie")}</span>'
        '<div><strong>Khmer Movie</strong><span>TRANSLATOR</span></div></div>'
    )
    with st.container(key="workspace_navigation"):
        for destination in destinations:
            st.page_link(destination, label=destination.title, icon=destination.icon)
    st.html(
        '<div class="sidebar-mode"><i></i><span><strong>Local workspace</strong>'
        '<small>Any language to Khmer</small></span></div>'
    )
    render_sidebar_account()

page.run()

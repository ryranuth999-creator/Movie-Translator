import streamlit as st

from frontend.components import HISTORY, TRANSLATOR, history_jobs, jobs_table, page_heading, reset_movie, stats_grid


page_heading("Dashboard", "Manage your movie-to-Khmer subtitle projects.")

with st.container(key="dashboard_hero"):
    st.html(
        '<div class="hero-copy"><h2>World cinema,<br>in Khmer.</h2>'
        '<p>Upload a movie in any language, refine its Khmer subtitles, and export an SRT.</p></div>'
    )
    if st.button("New Translation", type="primary", icon=":material/add:"):
        reset_movie()
        st.switch_page(TRANSLATOR)

jobs = history_jobs()
stats_grid(jobs)

with st.container(key="recent_translations"):
    heading, action = st.columns([4, 1], vertical_alignment="center")
    heading.subheader("Recent translations", anchor=False)
    with action:
        st.page_link(HISTORY, label="View history", icon=":material/history:")
    if jobs:
        jobs_table(jobs[:4], "Recent translations")
    else:
        st.info("Your translations will appear here after you start a movie.")

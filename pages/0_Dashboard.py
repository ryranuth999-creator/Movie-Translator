from html import escape
from pathlib import Path

import streamlit as st

from core.job_store import ACTIVE
from core.subtitle_generator import generate_srt
from frontend.components import HISTORY, TRANSLATOR, display_date, history_jobs, reset_movie, stats_grid, status_markup


jobs = history_jobs()
heading, new_action = st.columns([3, 1], vertical_alignment="center")
with heading:
    st.markdown("## Dashboard")
    st.caption("Your workspace for translating, refining, and publishing Khmer subtitles.")
with new_action:
    if st.button("New Translation", type="primary", icon=":material/add:", width="stretch"):
        reset_movie()
        st.switch_page(TRANSLATOR)

if not jobs:
    with st.container(key="dashboard_welcome"):
        st.html(
            '<div class="welcome-banner"><div><span class="eyebrow">KHMER MOVIE STUDIO</span>'
            '<h2>Bring your next story to Khmer.</h2>'
            '<p>Start with a movie, translate its dialogue, then refine subtitles and audio.</p></div>'
            '<span class="welcome-mark">សួស្តី</span></div>'
        )
else:
    st.html(
        '<div class="dashboard-welcome-line"><strong>Welcome back</strong>'
        '<span>Pick up where you left off.</span></div>'
    )

stats_grid(jobs)

with st.container(key="recent_translations"):
    title_col, history_col = st.columns([3, 1], vertical_alignment="center")
    title_col.subheader("Recent projects", anchor=False)
    history_col.page_link(HISTORY, label="View all history", icon=":material/history:")

    filter_cols = st.columns([2.4, 1.2, 1.2])
    search = filter_cols[0].text_input("Search projects", placeholder="Search by movie name", label_visibility="collapsed", key="dashboard_search")
    status_filter = filter_cols[1].selectbox("Status", ["All statuses", "Completed", "In progress", "Failed"], label_visibility="collapsed", key="dashboard_status")
    sort_order = filter_cols[2].selectbox("Sort", ["Newest first", "Oldest first"], label_visibility="collapsed", key="dashboard_sort")

    filtered = [
        job for job in jobs
        if search.strip().casefold() in job.project.name.casefold()
        and (
            status_filter == "All statuses"
            or job.status == status_filter
            or (status_filter == "In progress" and job.status in ACTIVE)
        )
    ]
    filtered.sort(key=lambda job: job.project.created_at, reverse=sort_order == "Newest first")

    if not filtered:
        st.info("No projects match your search. Clear the search or choose another status.")
    else:
        for job in filtered[:8]:
            project = job.project
            project_id = project.id
            movie_name = escape(Path(project.name).stem)
            ext = escape(Path(project.name).suffix.lstrip(".").upper() or "PROJECT")
            source = escape(project.source_language or "SRT import")
            cue_count = len(project.subtitles)
            route = "SRT import" if project.source_language is None else f"{source} → Khmer"
            card = st.container(border=True, key=f"dashboard_project_{project_id}")
            with card:
                info, language_col, date_col, status_col, actions = st.columns([2.4, 1.4, 1.1, 1.1, 1.6], vertical_alignment="center")
                info.markdown(f"**{movie_name}**  \n`{ext}` · {cue_count:,} subtitle cues")
                language_col.caption("Language")
                language_col.write(route)
                date_col.caption("Created")
                date_col.write(display_date(job))
                status_col.html(status_markup(job.status))
                with actions:
                    open_col, srt_col = st.columns([1.15, 0.85], gap="small")
                    if open_col.button("Open", key=f"dashboard_open_{project_id}", type="primary", width="stretch"):
                        st.session_state.pop("new_translation_mode", None)
                        st.session_state["active_translation_id"] = project_id
                        st.switch_page(TRANSLATOR)
                    if cue_count:
                        srt_col.download_button(
                            "SRT", generate_srt(project.subtitles).encode("utf-8"),
                            f"{Path(project.name).stem}.km.srt", mime="application/x-subrip",
                            key=f"dashboard_srt_{project_id}", help="Download Khmer subtitles", on_click="ignore",
                            width="stretch",
                        )
                if job.status in ACTIVE and getattr(job, "progress", 0) > 0:
                    st.progress(min(1.0, float(job.progress)), text=getattr(job, "detail", "Processing"))
        if len(filtered) > 8:
            st.caption(f"Showing the 8 most relevant projects · {len(filtered)} total. Use Translation History to browse all projects.")

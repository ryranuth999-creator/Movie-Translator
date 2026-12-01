from html import escape
from pathlib import Path

import streamlit as st

from config.settings import language_label, load_settings
from core.job_store import ACTIVE
from frontend.components import (
    TRANSLATOR,
    delete_all_movie_projects,
    delete_movie_project,
    display_date,
    download_srt,
    history_jobs,
    icon,
    lazy_file_bytes,
    open_editor,
    page_heading,
    project_labels,
    rename_movie_project,
    render_video_player,
    reset_movie,
    saved_dubbed_video,
    status_markup,
    upload_video_cropper,
    video_cover_editor,
    video_logo_editor,
    video_trimmer,
    workspace,
)


page_heading("Translation History", "Reopen subtitle projects, rename or delete movies, or retry failed translations.")
if notice := st.session_state.pop("history_notice", None):
    st.success(notice)

all_jobs = history_jobs()
deletable_count = sum(1 for item in all_jobs if item.status not in ACTIVE)

with st.container(key="history_filters"):
    search_column, filter_column, clear_column = st.columns([2, 1, 0.9], vertical_alignment="bottom")
    search = search_column.text_input("Search movies", placeholder="Search by movie name")
    status = filter_column.selectbox("Status", ("All statuses", "Completed", "In progress", "Failed"))
    if clear_column.button(
        "Remove all",
        icon=":material/delete_sweep:",
        width="stretch",
        disabled=deletable_count == 0,
        help="Remove all completed and failed movies from history",
    ):
        st.session_state["confirm_delete_all_history"] = not st.session_state.get("confirm_delete_all_history", False)
        st.session_state.pop("rename_movie_id", None)
        st.session_state.pop("confirm_delete_movie", None)
        st.rerun()

if st.session_state.get("confirm_delete_all_history") and deletable_count > 0:
    st.warning(
        f"Remove all **{deletable_count:,}** saved movies, subtitles, and Khmer-dubbed videos from history? "
        "This cannot be undone."
    )
    confirm_all_col, cancel_all_col, _ = st.columns([1.4, 0.9, 3])
    with confirm_all_col:
        if st.button(
            "Confirm remove all",
            type="primary",
            icon=":material/delete_forever:",
            key="confirm_remove_all_history",
            width="stretch",
        ):
            try:
                deleted, skipped = delete_all_movie_projects()
                st.session_state.pop("confirm_delete_all_history", None)
                st.session_state.pop("rename_movie_id", None)
                st.session_state.pop("confirm_delete_movie", None)
                if skipped:
                    st.session_state["history_notice"] = f"Removed {deleted:,} movies ({skipped:,} active job kept running)."
                else:
                    st.session_state["history_notice"] = f"Removed all {deleted:,} movies from history."
                st.rerun()
            except (ValueError, OSError) as exc:
                st.error(str(exc))
    with cancel_all_col:
        if st.button("Cancel", key="cancel_remove_all_history", width="stretch"):
            st.session_state.pop("confirm_delete_all_history", None)
            st.rerun()

jobs = [
    job for job in all_jobs
    if search.strip().casefold() in job.project.name.casefold()
    and (status == "All statuses" or job.status == status or (status == "In progress" and job.status in ACTIVE))
]
if not jobs:
    st.info("No translations match these filters.")
    st.page_link(TRANSLATOR, label="Translate a movie", icon=":material/movie:")
    st.stop()

with st.container(border=True, key="history_movie_list"):
    h_movie, h_lang, h_date, h_cues, h_status, h_actions = st.columns([2.6, 1.8, 1.1, 0.7, 1.1, 1.3], vertical_alignment="center")
    h_movie.caption("Movie")
    h_lang.caption("Language")
    h_date.caption("Created")
    h_cues.caption("Cues")
    h_status.caption("Status")
    h_actions.caption("Actions")

    for row_job in jobs:
        project = row_job.project
        pid = project.id
        st.divider()
        c_movie, c_lang, c_date, c_cues, c_status, c_actions = st.columns(
            [2.6, 1.8, 1.1, 0.7, 1.1, 1.3], vertical_alignment="center"
        )
        symbol = "subtitles" if project.source_language is None else "movie"
        stem = escape(Path(project.name).stem)
        ext = escape(Path(project.name).suffix.lstrip(".").upper() or "FILE")
        route = f"{language_label(project.source_language)} to Khmer" if project.source_language else "SRT import"
        cues_text = f"{len(project.subtitles):,}" if project.subtitles else "—"

        c_movie.html(
            f'<div class="job-name"><span class="job-art">{icon(symbol)}</span>'
            f'<div><strong>{stem}</strong><small>{ext}</small></div></div>'
        )
        c_lang.write(route)
        c_date.write(display_date(row_job))
        c_cues.write(cues_text)
        c_status.html(status_markup(row_job.status))

        with c_actions:
            edit_btn, del_btn = st.columns(2, gap="small")
            if edit_btn.button("", icon=":material/edit:", key=f"row_edit_{pid}", help="Rename or edit movie", width="stretch"):
                st.session_state["rename_movie_id"] = None if st.session_state.get("rename_movie_id") == pid else pid
                st.session_state.pop("confirm_delete_movie", None)
                st.rerun()
            if del_btn.button(
                "",
                icon=":material/delete:",
                key=f"row_del_{pid}",
                help="Delete movie",
                disabled=row_job.status in ACTIVE,
                width="stretch",
            ):
                st.session_state["confirm_delete_movie"] = None if st.session_state.get("confirm_delete_movie") == pid else pid
                st.session_state.pop("rename_movie_id", None)
                st.rerun()

        if st.session_state.get("rename_movie_id") == pid:
            with st.form(f"rename_form_{pid}", border=False):
                name_col, save_col, sub_col, cancel_col = st.columns([2.6, 1, 1.3, 0.9], vertical_alignment="bottom")
                new_name = name_col.text_input("Rename movie", value=Path(project.name).stem, key=f"rename_input_{pid}")
                save_rename = save_col.form_submit_button("Save name", type="primary", icon=":material/check:", width="stretch")
                open_sub = sub_col.form_submit_button(
                    "Edit subtitles", icon=":material/subtitles:", disabled=row_job.status != "Completed", width="stretch"
                )
                cancel_rename = cancel_col.form_submit_button("Cancel", width="stretch")
            if save_rename:
                try:
                    updated_name = rename_movie_project(pid, project.name, new_name)
                    st.session_state.pop("rename_movie_id", None)
                    st.session_state["history_notice"] = f"Renamed to {updated_name}."
                    st.rerun()
                except (ValueError, OSError) as exc:
                    st.error(str(exc))
            elif open_sub and row_job.status == "Completed":
                st.session_state.pop("rename_movie_id", None)
                open_editor(row_job)
            elif cancel_rename:
                st.session_state.pop("rename_movie_id", None)
                st.rerun()

        if st.session_state.get("confirm_delete_movie") == pid:
            st.warning(f"Delete **{project.name}** and its saved subtitles and videos?")
            confirm_col, cancel_col, _ = st.columns([1.2, 1, 3])
            with confirm_col:
                if st.button("Confirm delete", type="primary", icon=":material/delete_forever:", key=f"confirm_del_{pid}"):
                    try:
                        delete_movie_project(pid)
                        st.session_state.pop("confirm_delete_movie", None)
                        st.session_state["history_notice"] = f"Deleted {project.name}."
                        st.rerun()
                    except (ValueError, OSError) as exc:
                        st.error(str(exc))
            with cancel_col:
                if st.button("Cancel", key=f"cancel_del_{pid}"):
                    st.session_state.pop("confirm_delete_movie", None)
                    st.rerun()

by_id = {job.project.id: job for job in jobs}
labels = project_labels(jobs)
selected = st.selectbox("Project to open", list(by_id), format_func=labels.__getitem__)
job = by_id[selected]

if job.status == "Completed":
    dubbed_path = saved_dubbed_video(job.project.id)
    edit, translator_col, download, _ = st.columns([1, 1.2, 1, 2])
    with edit:
        if st.button("Open in editor", type="primary", icon=":material/edit:"):
            open_editor(job)
    with translator_col:
        if st.button("Open in translator", icon=":material/movie:"):
            st.session_state.pop("new_translation_mode", None)
            st.session_state["active_translation_id"] = selected
            st.switch_page(TRANSLATOR)
    with download:
        download_srt(job, workspace().preferences, key="download_history")
    if dubbed_path is not None:
        st.subheader("Khmer-dubbed video", anchor=False)
        render_video_player(dubbed_path)
        cropped_res = upload_video_cropper(
            dubbed_path,
            load_settings(),
            key_prefix=f"history_crop_{selected}",
            target_path=dubbed_path,
        )
        if cropped_res is not None:
            st.success("Khmer-dubbed video cropped.")
            st.rerun()
        trimmed_res = video_trimmer(
            dubbed_path,
            load_settings(),
            key_prefix=f"history_trim_{selected}",
            target_path=dubbed_path,
        )
        if trimmed_res is not None:
            st.success("Khmer-dubbed video duration updated.")
            st.rerun()
        covered_res = video_cover_editor(
            dubbed_path,
            load_settings(),
            key_prefix=f"history_cover_{selected}",
            target_path=dubbed_path,
            in_expander=True,
        )
        if covered_res is not None:
            st.success("Cover applied to Khmer-dubbed video.")
            st.rerun()
        logo_res = video_logo_editor(
            dubbed_path,
            load_settings(),
            key_prefix=f"history_logo_{selected}",
            target_path=dubbed_path,
            in_expander=True,
        )
        if logo_res is not None:
            st.success("Logo added to Khmer-dubbed video.")
            st.rerun()
        stem = Path(job.project.name).stem.removesuffix(".km")
        st.download_button(
            "Download Khmer-dubbed MP4",
            lazy_file_bytes(dubbed_path),
            f"{stem}.km.mp4",
            mime="video/mp4",
            icon=":material/download:",
            key=f"download_history_mp4_{selected}",
            on_click="ignore",
        )
else:
    if job.error:
        st.error(job.error)
    if st.button("Open translation job", type="primary", icon=":material/query_stats:"):
        if st.session_state.get("active_translation_id") != selected:
            reset_movie()
            st.session_state["active_translation_id"] = selected
        st.switch_page(TRANSLATOR)

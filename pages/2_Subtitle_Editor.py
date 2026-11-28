from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import Path

import streamlit as st

from config.settings import language_label, normalize_source_language, session_settings
from core.subtitle_editor import build_cue, import_srt, matching_indexes, merge_cues
from core.subtitle_generator import generate_webvtt
from frontend.components import (
    VIDEO_TYPES,
    editor_downloads,
    icon,
    khmer_dub_exporter,
    page_heading,
    project_labels,
    render_video_player,
    saved_source_video,
    subtitle_frame,
    workspace,
)
from frontend.demo import SAMPLE_VIDEO, DemoJob
from models.subtitle_model import Subtitle
from utils.time_formatter import format_timestamp


_NEW_CUE = -1


@dataclass(frozen=True)
class Draft:
    cues: tuple[Subtitle, ...]
    base: DemoJob | None
    version: int = 0


def attach_video(widget_key: str, project_key: str) -> None:
    video = st.session_state[widget_key]
    if video is not None:
        st.session_state["editor_attachment"] = (project_key, video)
    elif st.session_state.get("editor_attachment", (None,))[0] == project_key:
        st.session_state.pop("editor_attachment", None)


def resolve_preview_video(project_key: str, job: DemoJob | None) -> object | None:
    attachment_key, attached = st.session_state.get("editor_attachment", (None, None))
    active_job = st.session_state.get("active_translation_id")
    active_video = st.session_state.get("movie_upload") if job and job.project.id == active_job else None
    saved_video = saved_source_video(job.project.id) if job else None
    video = (attached if attachment_key == project_key else None) or active_video or saved_video
    if video == "sample" or (video is None and job and job.sample_video):
        return SAMPLE_VIDEO
    return video


def movie_preview(project_key: str, job: DemoJob | None, draft: Draft, cue: Subtitle | None) -> None:
    st.subheader("Movie preview", anchor=False)
    video = resolve_preview_video(project_key, job)

    with st.expander("Choose preview video", expanded=video is None):
        widget_key = f"editor_video_{project_key}"
        st.file_uploader(
            "Preview movie", type=list(VIDEO_TYPES), key=widget_key,
            on_change=attach_video, args=(widget_key, project_key),
            help="Use H.264 MP4 or WebM for the widest browser compatibility.",
        )
    if video is None:
        st.html(f'<div class="preview-empty">{icon("play_circle")}<strong>Choose a movie to preview subtitles</strong></div>')
        return

    tracks = {"Khmer": generate_webvtt(draft.cues)} if draft.cues else {}
    if any(item.source_text.strip() for item in draft.cues):
        normalized = normalize_source_language(job.project.source_language) if job else None
        source_track = language_label(normalized) if normalized else "Original"
        tracks[source_track] = generate_webvtt(draft.cues, original=True)
    mime = VIDEO_TYPES[Path(video.name).suffix.lower().lstrip(".")]
    seek_key = f"editor_seek_{project_key}"
    if st.button("Jump to cue", icon=":material/skip_next:", disabled=cue is None):
        st.session_state[seek_key] = cue.start_ms // 1000
    render_video_player(video, format=mime, subtitles=tracks or None, start_time=st.session_state.get(seek_key, 0))
    st.caption("The player uses the draft. Use the caption menu to switch tracks.")


page_heading("Subtitle Editor", "Edit timed Khmer subtitle cues and check them against the movie.")
session = workspace()
projects = {job.project.id: job for job in session.jobs() if job.started_at is None}
labels = project_labels(list(projects.values()))
if (incoming := st.session_state.pop("demo_editor_pending", None)) in projects:
    st.session_state["demo_editor_project"] = incoming

with st.container(key="editor_controls"):
    picker, exports = st.columns([1.4, 1], vertical_alignment="bottom")
    options = [*sorted(projects, key=lambda identifier: not projects[identifier].sample_video), "import"]
    selected = picker.selectbox(
        "Subtitle project", options, key="demo_editor_project",
        format_func=lambda choice: labels.get(choice, "Import an SRT file"),
    )
    job = projects.get(selected)
    if job is None:
        upload = st.file_uploader("Subtitle file", type=["srt"], key="demo_srt_upload")
        if upload is None:
            st.stop()
        data = upload.getvalue()
        try:
            base_cues = import_srt(data)
        except ValueError as exc:
            st.error(str(exc))
            st.stop()
        fingerprint = sha256(upload.name.encode("utf-8") + b"\x00" + data).hexdigest()
        project_key = f"import_{fingerprint}"
        name = upload.name
    else:
        project_key = job.project.id
        base_cues = job.project.subtitles
        name = job.project.name

    drafts = st.session_state.setdefault("subtitle_editor_drafts", {})
    draft = drafts.get(project_key, Draft(tuple(sorted(base_cues, key=lambda item: item.start_ms)), job))
    if st.session_state.pop("demo_editor_saved", False):
        st.success("Subtitles saved to the project.")
    if project_key in drafts:
        st.caption("Unsaved draft")
        if st.button("Reload saved cues" if job else "Reload imported cues", icon=":material/refresh:"):
            drafts.pop(project_key)
            st.rerun()
    elif job and job.saved:
        st.caption("Saved on this device")
    with exports:
        editor_downloads(name, draft.cues, bilingual_srt=session.preferences.bilingual_srt)
    khmer_dub_exporter(
        project_key,
        name,
        draft.cues,
        resolve_preview_video(project_key, job),
        session_settings(st.session_state),
        key_prefix="editor",
    )

with st.container(key="cue_list"):
    normalized_source = normalize_source_language(job.project.source_language) if job else None
    source_label = language_label(normalized_source) if normalized_source else "Original"
    focus_key = f"editor_focus_{project_key}"
    search_col, select_col, add_col = st.columns([1.6, 1.4, .6], vertical_alignment="bottom")
    query = search_col.text_input(
        f"Search {source_label} or Khmer", placeholder="Search dialogue or subtitles", key=f"editor_search_{project_key}",
    )
    add_col.button(
        "Add cue", icon=":material/add:", on_click=lambda: st.session_state.update({focus_key: _NEW_CUE}),
    )
    indexes = matching_indexes(draft.cues, query)
    choices = [*indexes, _NEW_CUE]
    pending = st.session_state.pop("editor_pending_focus", None)
    if pending is not None and pending[0] == project_key:
        if pending[1] not in choices:
            st.info("The edited cue is hidden by the current search. Clear search to see it.")
        else:
            st.session_state[focus_key] = pending[1]
    if st.session_state.get(focus_key) not in choices:
        st.session_state[focus_key] = choices[0]
    focus = select_col.selectbox(
        "Cue to edit", choices, key=focus_key,
        format_func=lambda index: (
            "New cue" if index == _NEW_CUE else f"Cue {index + 1} · {format_timestamp(draft.cues[index].start_ms)}"
        ),
    )
cue = draft.cues[focus] if focus != _NEW_CUE else None
with st.container(key="editor_workspace"):
    preview, editor = st.columns([1.06, 1], gap="medium")
    with preview, st.container(key="editor_preview"):
        movie_preview(project_key, job, draft, cue)

    with editor, st.container(key="cue_panel"):
        st.subheader(f"Edit cue {focus + 1}" if cue else "New cue", anchor=False)
        next_start = max((item.end_ms for item in draft.cues), default=0) if cue is None else cue.start_ms
        with st.form(f"editor_cue_{project_key}_{draft.version}_{focus}", border=False, enter_to_submit=False):
            start_col, end_col = st.columns(2)
            start = start_col.text_input("Start", value=format_timestamp(next_start), help="HH:MM:SS,mmm")
            end = end_col.text_input("End", value=format_timestamp(cue.end_ms if cue else next_start + 2000), help="HH:MM:SS,mmm")
            with st.container(key="editor_languages"):
                chinese_col, khmer_col = st.columns(2)
                source = chinese_col.text_area(
                    f"{source_label} dialogue", value=cue.source_text if cue else "", disabled=cue is not None,
                    height=118, placeholder="Optional original dialogue" if cue is None else None,
                )
                khmer = khmer_col.text_area("Khmer subtitle", value=cue.text if cue else "", height=118)
            st.caption("Apply a cue to update the preview. Save project also applies the current edit.")
            apply_col, save_col = st.columns(2)
            apply = apply_col.form_submit_button("Apply cue", icon=":material/check:")
            save = save_col.form_submit_button("Save project", type="primary", icon=":material/save:")
            merge_col, delete_col = st.columns(2)
            merge = merge_col.form_submit_button(
                "Merge with next cue", icon=":material/merge:", disabled=cue is None or focus >= len(draft.cues) - 1,
                help="Merge with the next cue in time order, even when it is hidden by search.",
            )
            delete = delete_col.form_submit_button("Delete cue", icon=":material/delete:", disabled=cue is None)

        if apply or save or merge or delete:
            try:
                updated = list(draft.cues)
                new_focus = focus
                if delete:
                    del updated[focus]
                    new_focus = min(focus, len(updated) - 1)
                elif cue is not None or khmer.strip() or source.strip() or apply:
                    edited = build_cue(start, end, khmer, cue.source_text if cue else source.strip())
                    if merge:
                        edited = merge_cues(edited, updated[focus + 1])
                    if cue is None:
                        updated.append(edited)
                    else:
                        updated[focus : focus + (2 if merge else 1)] = [edited]
                    updated.sort(key=lambda item: item.start_ms)
                    new_focus = next(index for index, item in enumerate(updated) if item is edited)

                updated_draft = replace(draft, cues=tuple(updated), version=draft.version + 1)
                drafts[project_key] = updated_draft
                target_key = project_key
                if save:
                    saved = (
                        session.save_subtitles(updated_draft.base, updated_draft.cues)
                        if updated_draft.base else session.import_subtitles(name, updated_draft.cues)
                    )
                    target_key = saved.project.id
                    drafts.pop(project_key, None)
                    if (attached := st.session_state.get("editor_attachment")) and attached[0] == project_key:
                        st.session_state["editor_attachment"] = (target_key, attached[1])
                    st.session_state["demo_editor_pending"] = target_key
                    st.session_state["demo_editor_saved"] = True
                st.session_state["editor_pending_focus"] = (target_key, new_focus)
                st.rerun()
            except ValueError as exc:
                st.error(str(exc))
            except OSError:
                st.error("Could not save the project. Check access to the output folder and try again.")

st.subheader("Subtitle cues", anchor=False)
st.caption(f"{len(indexes):,} of {len(draft.cues):,} cues")
if indexes:
    frame = subtitle_frame(tuple(draft.cues[index] for index in indexes))
    frame.insert(0, "Cue", [index + 1 for index in indexes])
    st.dataframe(
        frame, hide_index=True, width="stretch", height=min(285, 40 + 43 * len(indexes)), row_height=42,
        column_order=("Cue", "Start", "End", "Original", "Subtitle"),
        column_config={
            "Cue": st.column_config.NumberColumn("Cue", width=62),
            "Start": st.column_config.TextColumn("Start", width=120),
            "End": st.column_config.TextColumn("End", width=120),
            "Original": st.column_config.TextColumn(f"{source_label} dialogue", width=280),
            "Subtitle": st.column_config.TextColumn("Khmer subtitle", width=300),
        },
    )
else:
    st.info("No cues match your search." if query.strip() else "Add a cue to begin editing.")

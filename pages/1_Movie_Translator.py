from html import escape
from pathlib import Path
from sqlite3 import Error as DatabaseError

import streamlit as st

from config.settings import KHMER_VOICES, OUTPUT_DIR, SOURCE_LANGUAGES, language_label, session_settings
from core.dub_store import DUB_ACTIVE, DUB_RESUMABLE
from core.job_store import ACTIVE, STAGES, TranslationJob
from core.subtitle_generator import generate_srt
from frontend.components import (
    MAX_MERGE_VIDEOS,
    SETTINGS,
    VIDEO_TYPES,
    _dub_worker,
    _format_mmss,
    _get_video_duration_seconds,
    _live_dub_progress,
    _render_crop_controls,
    crop_video_file,
    cue_columns,
    download_srt,
    dub_mix_controls,
    dub_progress,
    dub_voice_controls,
    history_jobs,
    icon,
    lazy_file_bytes,
    merge_uploaded_videos,
    open_editor,
    parse_dub_voices,
    render_video_player,
    reset_movie,
    saved_dub_controls,
    saved_source_video,
    stage_video_for_playback,
    status_markup,
    subtitle_frame,
    translation_worker,
    upload_video_cropper,
    video_cover_editor,
    video_logo_editor,
    video_trimmer,
    workspace,
)
from frontend.demo import SAMPLE_VIDEO, DemoJob
from services.ffmpeg_service import FFmpegError
from services.tts_service import TTSError, is_edge_voice


def upload_changed(key: str) -> None:
    raw = st.session_state.get(key)
    files = list(raw) if isinstance(raw, list) else ([raw] if raw is not None else [])
    st.session_state.pop("cropped_upload_path", None)
    st.session_state.pop("merge_upload_error", None)
    if not files:
        st.session_state.pop("movie_upload", None)
        st.session_state.pop("movie_uploads", None)
        st.session_state.pop("movie_uploads_truncated", None)
        st.session_state.pop("merged_upload_path", None)
        st.session_state.pop("merged_upload_signature", None)
        st.session_state.pop("merged_upload_name", None)
        st.session_state.pop("merged_upload_names", None)
        return

    st.session_state.pop("active_translation_id", None)
    st.session_state.pop("new_translation_mode", None)
    if len(files) == 1:
        st.session_state["movie_upload"] = files[0]
        st.session_state.pop("movie_uploads", None)
        st.session_state.pop("movie_uploads_truncated", None)
        st.session_state.pop("merged_upload_path", None)
        st.session_state.pop("merged_upload_signature", None)
        st.session_state.pop("merged_upload_name", None)
        st.session_state.pop("merged_upload_names", None)
    else:
        capped = files[:MAX_MERGE_VIDEOS]
        st.session_state["movie_upload"] = capped[0]
        st.session_state["movie_uploads"] = capped
        st.session_state["movie_uploads_truncated"] = len(files) > MAX_MERGE_VIDEOS
        sig = tuple((f.name, int(getattr(f, "size", 0) or 0)) for f in capped)
        if st.session_state.get("merged_upload_signature") != sig:
            st.session_state.pop("merged_upload_path", None)
            st.session_state.pop("merged_upload_signature", None)
            st.session_state.pop("merged_upload_name", None)
            st.session_state.pop("merged_upload_names", None)


def progress_strip(job: TranslationJob | None) -> None:
    active_stage = next((i for i, (stage, _) in enumerate(STAGES) if job and stage == job.stage), 0)
    progress = (active_stage + job.progress) / len(STAGES) if job else 0.0
    if job and job.status == "Completed":
        progress = 1.0
    st.progress(progress, text=(job.detail or job.status) if job else "Ready · Import media and click AI Translation")
    stages = []
    for index, (_, label) in enumerate(STAGES):
        if job and (index < active_stage or job.status == "Completed"):
            state, symbol, tone = "Done", "check_circle", "complete"
        elif job and index == active_stage:
            state = {"In progress": "Working", "Failed": "Failed"}.get(job.status, job.status)
            if job.status in ACTIVE and job.progress > 0:
                state = f"{job.progress:.0%}"
            symbol = "error" if job.status == "Failed" else "pending"
            tone = "failed" if job.status == "Failed" else "working"
        else:
            state, symbol, tone = "Wait", "radio_button_unchecked", "neutral"
        stages.append(f'<li class="{tone}">{icon(symbol)}<span>{label}</span><small>{state}</small></li>')
    st.html(f'<ol class="studio-stages" aria-label="Processing stages">{"".join(stages)}</ol>')
    if job and job.error:
        st.error(job.error)


@st.fragment(run_every=1.5)
def live_progress(identifier: str) -> None:
    job = translation_worker().store.get(identifier)
    if job is None or job.status not in ACTIVE:
        st.rerun()
    progress_strip(job)


def render_nle_timeline(name: str, subtitles: tuple, total_seconds: float | None, has_dub: bool) -> None:
    last_sec = max((cue.end_ms / 1000.0 for cue in subtitles), default=0.0)
    duration = max(total_seconds or 0.0, last_sec, 1.0)
    ticks = "".join(f"<span>{_format_mmss(duration * frac)}</span>" for frac in (0.0, 0.25, 0.5, 0.75, 1.0))
    blocks = []
    for cue in subtitles[:240]:
        left = min(99.5, max(0.0, (cue.start_ms / 1000.0) / duration * 100.0))
        width = max(0.35, min(100.0 - left, ((cue.end_ms - cue.start_ms) / 1000.0) / duration * 100.0))
        blocks.append(f'<span class="nle-cue-block" style="left:{left:.2f}%;width:{width:.2f}%"></span>')
    audio_note = "Khmer Voice Track Ready" if has_dub else f"{len(subtitles):,} Khmer cues"
    st.html(
        '<div class="nle-timeline">'
        f'<div class="nle-ruler">{ticks}</div>'
        '<div class="nle-track-row">'
        f'<span class="nle-track-label">{icon("movie")} Video</span>'
        f'<div class="nle-track-lane"><div class="nle-video-bar">{escape(name)} · {_format_mmss(duration)}</div></div>'
        '</div>'
        '<div class="nle-track-row">'
        f'<span class="nle-track-label">{icon("graphic_eq")} Khmer</span>'
        f'<div class="nle-track-lane">{"".join(blocks) if blocks else f"<div class=nle-video-bar style=opacity:.45>{audio_note}</div>"}</div>'
        '</div></div>'
    )


settings = session_settings(st.session_state)
worker = translation_worker()
session = workspace()
dub_worker = _dub_worker()

active_id = st.session_state.get("active_translation_id")
pending_uploads = st.session_state.get("movie_uploads") or []
if len(pending_uploads) >= 2:
    merge_sig = tuple((f.name, int(getattr(f, "size", 0) or 0)) for f in pending_uploads)
    merged_str = st.session_state.get("merged_upload_path")
    if (
        st.session_state.get("merged_upload_signature") != merge_sig
        or not (merged_str and Path(merged_str).is_file())
    ) and not st.session_state.get("merge_upload_error"):
        with st.spinner(f"Auto-merging {len(pending_uploads)} videos into one MP4…"):
            try:
                merged_path = merge_uploaded_videos(pending_uploads, settings)
                st.session_state["merged_upload_path"] = str(merged_path)
                st.session_state["merged_upload_signature"] = merge_sig
                st.session_state["merged_upload_names"] = [f.name for f in pending_uploads]
                st.session_state["merged_upload_name"] = (
                    f"{Path(pending_uploads[0].name).stem}_merged_{len(pending_uploads)}videos.mp4"
                )
                st.session_state["cropped_upload_path"] = str(merged_path)
            except (FFmpegError, ValueError) as exc:
                st.session_state["merge_upload_error"] = str(exc)
            except OSError:
                st.session_state["merge_upload_error"] = "Could not merge the uploaded videos. Check disk space and permissions."

video = st.session_state.get("movie_upload")
merged_upload_str = st.session_state.get("merged_upload_path")
merged_upload = Path(merged_upload_str) if merged_upload_str and Path(merged_upload_str).is_file() else None
merged_upload_name = st.session_state.get("merged_upload_name")
merged_upload_names = st.session_state.get("merged_upload_names") or []
recent_jobs = history_jobs()
if active_id is None and video is None and merged_upload is None and not st.session_state.get("new_translation_mode") and recent_jobs:
    active_id = recent_jobs[0].project.id
    st.session_state["active_translation_id"] = active_id

active = worker.store.get(active_id) if active_id else None
running = active is not None and active.status in ACTIVE
saved = (
    next((job for job in recent_jobs if job.project.id == active_id and isinstance(job, DemoJob)), None)
    if active_id
    else None
)
saved_video_path = saved_source_video(active_id) if active_id else None

cropped_upload_str = st.session_state.get("cropped_upload_path")
cropped_upload = Path(cropped_upload_str) if cropped_upload_str and Path(cropped_upload_str).is_file() else None
active_media = cropped_upload or merged_upload or (
    video if video is not None else (saved_video_path or (SAMPLE_VIDEO if saved and saved.sample_video else None))
)

safe_id = "".join(ch for ch in (active_id or "movie") if ch.isalnum() or ch in ("-", "_")) or "movie"
dub_job_key = safe_id
dub_output_path = OUTPUT_DIR / "dubbed" / f"{safe_id}.km.mp4"
dub_job = dub_worker.get(dub_job_key)
dub_running = dub_job is not None and dub_job.status in DUB_ACTIVE

project_name = (
    merged_upload_name
    if merged_upload is not None and merged_upload_name
    else (video.name if video is not None else (saved.project.name if saved else (active.project.name if active else "Untitled")))
)
overall_status = (
    "In progress"
    if (running or dub_running)
    else (active.status if active else ("Completed" if saved else "Ready"))
)
display_lang = (
    active.project.source_language
    if active is not None
    else saved.project.source_language
    if saved is not None
    else st.session_state.get("movie_source_language", "auto")
)

# --- Top Filmora-Style Header Bar ---
st.html(
    '<div class="studio-topbar">'
    '<div class="studio-brand">'
    '<h1>Khmer Movie Editor</h1><span class="studio-badge">AI Translation</span>'
    '</div>'
    f'<div class="studio-title-center">{escape(project_name)}</div>'
    '<div class="studio-meta">'
    f'<span class="studio-chip">{escape(language_label(display_lang))} → Khmer</span>'
    f'{status_markup(overall_status)}'
    '</div></div>'
)

if not settings.gemini_api_key:
    st.info("Set GEMINI_API_KEY on the server to start AI Translation.")
    st.page_link(SETTINGS, label="Open Settings", icon=":material/settings:")

# --- Upper Split Workspace (Left: Media & Tools Bin | Right: Player Monitor) ---
bin_col, player_col = st.columns([1.05, 1.15], gap="small")

with bin_col:
    with st.container(border=True, key="nle_media_bin"):
        tool_tab = st.segmented_control(
            "Workspace",
            ["Media", "AI Translation", "Audio Dub", "Crop", "Duration", "Cover", "Logo"],
            default="Media",
            label_visibility="collapsed",
            key="nle_tool_tab",
        )

        # Ensure language & voice defaults exist even when viewing other tabs
        selected_language = st.session_state.get("movie_source_language", "auto")
        options_key = f"nle_dub_options_{safe_id}"
        if dub_job is not None and saved is not None and options_key not in st.session_state:
            st.session_state[options_key] = saved_dub_controls(dub_job_key, saved.project.subtitles)
        dub_options = st.session_state.get(options_key, {})
        selected_voice = dub_options.get("voice", "auto")
        keep_background = dub_options.get("keep_background", True)
        background_volume = dub_options.get("background_volume", 0.18)
        voice_volume = dub_options.get("voice_volume", 1.0)
        overrides_text = dub_options.get("overrides", "")
        active_result_crop = dub_options.get("crop")

        if tool_tab == "Media":
            m_head, m_new = st.columns([2.2, 1], vertical_alignment="center")
            m_head.html('<div class="studio-section-title">Project Media · Import</div>')
            if m_new.button("+ New", width="stretch", disabled=running or dub_running):
                reset_movie()
                st.rerun()
            upload_key = f"movie_upload_{st.session_state.get('movie_upload_version', 0)}"
            st.file_uploader(
                f"Import Media (up to {MAX_MERGE_VIDEOS} videos · auto-merges into one MP4)",
                type=list(VIDEO_TYPES),
                accept_multiple_files=True,
                key=upload_key,
                on_change=upload_changed,
                args=(upload_key,),
                disabled=running or dub_running,
            )
            if st.session_state.get("movie_uploads_truncated"):
                st.warning(f"Maximum {MAX_MERGE_VIDEOS} videos can be merged at once. Using the first {MAX_MERGE_VIDEOS} videos.")
            if merge_err := st.session_state.get("merge_upload_error"):
                st.error(merge_err)
            elif merged_upload is not None and merged_upload_names:
                order_text = " → ".join(f"{idx}. {name}" for idx, name in enumerate(merged_upload_names, 1))
                st.success(f"Auto-merged {len(merged_upload_names)} videos ({merged_upload.stat().st_size / 1024**2:.1f} MB)")
                st.caption(order_text)
            selected_language = st.selectbox(
                "Movie spoken language (choose exact language for best accuracy)",
                list(SOURCE_LANGUAGES),
                key="movie_source_language",
                format_func=lambda code: f"{SOURCE_LANGUAGES[code][0]} ({SOURCE_LANGUAGES[code][1]})",
                disabled=running,
            )
            if video is not None and ".km." in video.name.lower() and merged_upload is None:
                st.warning(
                    "This file (`*.km.*`) looks like a movie already dubbed into Khmer. "
                    "Upload the original foreign-language movie instead for accurate translation."
                )
            if cropped_upload is not None and cropped_upload != merged_upload and video is not None:
                st.caption(f"Active edited clip: {project_name} ({cropped_upload.stat().st_size / 1024**2:.1f} MB)")
                if st.button("Reset crop/trim/edits", icon=":material/restart_alt:", disabled=running or dub_running):
                    if merged_upload is not None:
                        st.session_state["cropped_upload_path"] = str(merged_upload)
                    else:
                        st.session_state.pop("cropped_upload_path", None)
                    st.rerun()
            if recent_jobs:
                st.caption("Recent project media")
                recent_map = {j.project.id: j.project.name for j in recent_jobs[:12]}
                pick_col, load_col = st.columns([2.4, 1], vertical_alignment="bottom")
                chosen_recent = pick_col.selectbox(
                    "Open recent",
                    list(recent_map),
                    index=list(recent_map).index(active_id) if active_id in recent_map else 0,
                    format_func=recent_map.__getitem__,
                    label_visibility="collapsed",
                    key="nle_recent_picker",
                )
                if load_col.button("Load", width="stretch", disabled=running or dub_running):
                    st.session_state.pop("movie_upload", None)
                    st.session_state.pop("movie_uploads", None)
                    st.session_state.pop("movie_uploads_truncated", None)
                    st.session_state.pop("cropped_upload_path", None)
                    st.session_state.pop("merged_upload_path", None)
                    st.session_state.pop("merged_upload_signature", None)
                    st.session_state.pop("merged_upload_name", None)
                    st.session_state.pop("merged_upload_names", None)
                    st.session_state.pop("merge_upload_error", None)
                    st.session_state.pop("new_translation_mode", None)
                    st.session_state["active_translation_id"] = chosen_recent
                    st.rerun()

        elif tool_tab == "AI Translation":
            st.html('<div class="studio-section-title">AI Translation · Speech-to-Text &amp; Khmer</div>')
            selected_language = st.selectbox(
                "Source language",
                list(SOURCE_LANGUAGES),
                key="movie_source_language",
                format_func=lambda code: f"{SOURCE_LANGUAGES[code][0]} ({SOURCE_LANGUAGES[code][1]})",
                disabled=running,
            )
            st.caption("Whisper transcribes speech locally; Gemini translates every cue into pure Khmer script.")
            if running:
                live_progress(active.project.id)
            else:
                progress_strip(active)

        elif tool_tab == "Audio Dub":
            st.html('<div class="studio-section-title">Audio · Khmer AI Voiceover</div>')
            selected_voice = st.selectbox(
                "Khmer voice",
                list(KHMER_VOICES),
                index=list(KHMER_VOICES).index(selected_voice),
                format_func=KHMER_VOICES.__getitem__,
                key=f"nle_voice_{safe_id}",
                disabled=dub_running,
            )
            audio_mode = st.segmented_control(
                "Original movie audio",
                ["Keep low", "Replace"],
                default="Keep low" if keep_background else "Replace",
                key=f"nle_audio_mode_{safe_id}",
                disabled=dub_running,
            )
            keep_background = audio_mode != "Replace"
            background_volume, voice_volume = dub_mix_controls(
                f"nle_{safe_id}", keep_background, dub_running, background_volume, voice_volume,
            )
            overrides_text = dub_voice_controls(f"nle_{safe_id}", selected_voice, dub_running, overrides_text)
            use_result_crop = st.toggle(
                "Crop result video on export",
                value=bool(active_result_crop),
                key=f"nle_res_crop_toggle_{safe_id}",
                disabled=dub_running,
            )
            active_result_crop = None
            if use_result_crop:
                crop_src = dub_output_path if dub_output_path.is_file() else active_media
                box = _render_crop_controls(crop_src, key_prefix=f"nle_res_{safe_id}", disabled=dub_running)
                if any(box):
                    active_result_crop = box
            st.session_state[options_key] = {
                "voice": selected_voice, "keep_background": keep_background, "background_volume": background_volume,
                "voice_volume": voice_volume, "overrides": overrides_text, "crop": active_result_crop,
            }
            if dub_running:
                _live_dub_progress(dub_job_key)
            else:
                dub_progress(dub_job_key, dub_job, settings)

        elif tool_tab == "Crop":
            st.html('<div class="studio-section-title">Crop Video Frame</div>')
            crop_target_choice = st.segmented_control(
                "Target",
                ["Uploaded video", "Dubbed result"] if dub_output_path.is_file() else ["Uploaded video"],
                default="Uploaded video",
                key=f"nle_crop_target_{safe_id}",
                disabled=running or dub_running,
            )
            if crop_target_choice == "Dubbed result" and dub_output_path.is_file():
                box = _render_crop_controls(dub_output_path, key_prefix=f"nle_crop_dub_{safe_id}", disabled=dub_running)
                if st.button("Apply crop to dubbed MP4", type="primary", icon=":material/crop:", disabled=not any(box), width="stretch"):
                    with st.spinner("Cropping Khmer-dubbed MP4…"):
                        try:
                            crop_video_file(dub_output_path, dub_output_path, box, settings)
                            st.success("Dubbed video cropped.")
                            st.rerun()
                        except (FFmpegError, ValueError) as exc:
                            st.error(str(exc))
            elif active_media is not None:
                crop_target = saved_video_path if (video is None and saved_video_path is not None) else None
                cropped_res = upload_video_cropper(
                    active_media,
                    settings,
                    key_prefix=f"upload_crop_{active_id or 'new'}",
                    target_path=crop_target,
                    disabled=running or dub_running,
                )
                if cropped_res is not None:
                    if video is not None:
                        st.session_state["cropped_upload_path"] = str(cropped_res)
                    st.success("Video cropped.")
                    st.rerun()
            else:
                st.info("Import a movie in the Media tab first.")

        elif tool_tab == "Duration":
            st.html('<div class="studio-section-title">Trim / Set Playback Duration (Minutes)</div>')
            trim_target_choice = st.segmented_control(
                "Target",
                ["Uploaded video", "Dubbed result"] if dub_output_path.is_file() else ["Uploaded video"],
                default="Uploaded video",
                key=f"nle_trim_target_{safe_id}",
                disabled=running or dub_running,
            )
            if trim_target_choice == "Dubbed result" and dub_output_path.is_file():
                trimmed_res = video_trimmer(
                    dub_output_path,
                    settings,
                    key_prefix=f"nle_dub_trim_{safe_id}",
                    target_path=dub_output_path,
                    disabled=dub_running,
                )
                if trimmed_res is not None:
                    st.success("Dubbed video duration updated.")
                    st.rerun()
            elif active_media is not None:
                trim_target = saved_video_path if (video is None and saved_video_path is not None) else None
                trimmed_res = video_trimmer(
                    active_media,
                    settings,
                    key_prefix=f"upload_trim_{active_id or 'new'}",
                    target_path=trim_target,
                    disabled=running or dub_running,
                )
                if trimmed_res is not None:
                    if video is not None:
                        st.session_state["cropped_upload_path"] = str(trimmed_res)
                    st.success("Video duration updated.")
                    st.rerun()
            else:
                st.info("Import a movie in the Media tab first.")

        elif tool_tab == "Cover":
            st.html('<div class="studio-section-title">Movie Cover · Thumbnail &amp; Intro</div>')
            cover_choices = ["Dubbed result", "Uploaded video"] if dub_output_path.is_file() else ["Uploaded video"]
            cover_target_choice = st.segmented_control(
                "Target",
                cover_choices,
                default=cover_choices[0],
                key=f"nle_cover_target_{safe_id}",
                disabled=running or dub_running,
            )
            if cover_target_choice == "Dubbed result" and dub_output_path.is_file():
                covered_res = video_cover_editor(
                    dub_output_path,
                    settings,
                    key_prefix=f"nle_dub_cover_{safe_id}",
                    target_path=dub_output_path,
                    disabled=dub_running,
                )
                if covered_res is not None:
                    st.success("Cover applied to Khmer-dubbed MP4.")
                    st.rerun()
            elif active_media is not None:
                cover_target = saved_video_path if (video is None and saved_video_path is not None) else None
                covered_res = video_cover_editor(
                    active_media,
                    settings,
                    key_prefix=f"upload_cover_{active_id or 'new'}",
                    target_path=cover_target,
                    disabled=running or dub_running,
                )
                if covered_res is not None:
                    if video is not None:
                        st.session_state["cropped_upload_path"] = str(covered_res)
                    st.success("Cover applied to video.")
                    st.rerun()
            else:
                st.info("Import a movie in the Media tab first.")

        elif tool_tab == "Logo":
            st.html('<div class="studio-section-title">Video Logo · Top-Left Overlay</div>')
            logo_choices = ["Dubbed result", "Uploaded video"] if dub_output_path.is_file() else ["Uploaded video"]
            logo_target_choice = st.segmented_control(
                "Target",
                logo_choices,
                default=logo_choices[0],
                key=f"nle_logo_target_{safe_id}",
                disabled=running or dub_running,
            )
            if logo_target_choice == "Dubbed result" and dub_output_path.is_file():
                logo_res = video_logo_editor(
                    dub_output_path,
                    settings,
                    key_prefix=f"nle_dub_logo_{safe_id}",
                    target_path=dub_output_path,
                    disabled=dub_running,
                )
                if logo_res is not None:
                    st.success("Logo added to Khmer-dubbed MP4.")
                    st.rerun()
            elif active_media is not None:
                logo_target = saved_video_path if (video is None and saved_video_path is not None) else None
                logo_res = video_logo_editor(
                    active_media,
                    settings,
                    key_prefix=f"upload_logo_{active_id or 'new'}",
                    target_path=logo_target,
                    disabled=running or dub_running,
                )
                if logo_res is not None:
                    if video is not None:
                        st.session_state["cropped_upload_path"] = str(logo_res)
                    st.success("Logo added to video.")
                    st.rerun()
            else:
                st.info("Import a movie in the Media tab first.")

with player_col:
    with st.container(border=True, key="nle_player_monitor"):
        p_head, p_switch = st.columns([1.4, 1.6], vertical_alignment="center")
        p_head.html('<div class="studio-section-title">Player</div>')
        player_choices = ["Khmer-Dubbed MP4", "Original Video"] if dub_output_path.is_file() else ["Original Video"]
        player_mode = p_switch.segmented_control(
            "Monitor",
            player_choices,
            default=player_choices[0],
            label_visibility="collapsed",
            key=f"nle_player_mode_{safe_id}",
        )

        orig_dur = _get_video_duration_seconds(active_media) if active_media is not None else None
        if player_mode == "Khmer-Dubbed MP4" and dub_output_path.is_file():
            render_video_player(dub_output_path)
            dub_dur = _get_video_duration_seconds(dub_output_path)
            st.caption(f"Khmer-dubbed output · {_format_mmss(dub_dur) if dub_dur else 'Ready'}")
        elif active_media is not None:
            render_video_player(active_media)
            st.caption(f"{project_name} · {_format_mmss(orig_dur) if orig_dur else ''}")
        else:
            st.html(
                f'<div class="preview-empty">{icon("play_circle")}'
                '<strong>Import a movie to preview</strong><span>MP4, MKV, MOV, WebM</span></div>'
            )

# --- Bottom Full-Width Filmora Timeline & Action Toolbar ---
with st.container(border=True, key="nle_timeline_panel"):
    t1, t2, t3, t4, t5 = st.columns([1.2, 1.35, 0.9, 0.9, 1.2], vertical_alignment="center")
    with t1:
        try:
            if active and active.can_retry:
                if st.button("Retry AI Translate", type="primary", icon=":material/refresh:", width="stretch", disabled=not settings.gemini_api_key):
                    worker.retry(active_id, settings)
                    st.rerun()
            elif st.button(
                "AI Translation",
                type="primary" if saved is None else "secondary",
                icon=":material/translate:",
                width="stretch",
                disabled=video is None or not settings.gemini_api_key or running or saved is not None,
            ):
                limit = st.get_option("server.maxUploadSize") * 1024**2
                if cropped_upload is not None:
                    cropped_name = (
                        merged_upload_name
                        if merged_upload_name
                        else f"{Path(video.name).stem}.mp4"
                    )
                    with cropped_upload.open("rb") as handle:
                        st.session_state["active_translation_id"] = worker.start(
                            handle, cropped_name, cropped_upload.stat().st_size, settings,
                            source_language=selected_language, max_bytes=limit,
                        )
                else:
                    st.session_state["active_translation_id"] = worker.start(
                        video, video.name, video.size, settings,
                        source_language=selected_language, max_bytes=limit,
                    )
                st.rerun()
        except ValueError as exc:
            st.error(str(exc))
        except (OSError, DatabaseError):
            st.error("Could not start translation. Check disk space and permissions.")

    with t2:
        needs_tts_key = not is_edge_voice(selected_voice) and not settings.gemini_api_key
        can_dub = saved is not None and bool(saved.project.subtitles) and active_media is not None and not needs_tts_key
        if st.button(
            "AI Dub (Speak Khmer)",
            type="primary" if (saved is not None and not dub_output_path.is_file()) else "secondary",
            icon=":material/record_voice_over:",
            width="stretch",
            disabled=not can_dub or dub_running or dub_worker.is_busy(),
        ):
            try:
                video_name = active_media.name if hasattr(active_media, "name") else saved.project.name
                _, staged = stage_video_for_playback(active_media)
                dub_worker.start(
                    dub_job_key,
                    staged or active_media,
                    video_name,
                    saved.project.subtitles,
                    dub_output_path,
                    settings,
                    voice=selected_voice,
                    keep_background_audio=keep_background,
                    background_volume=background_volume,
                    voice_volume=voice_volume,
                    crop=active_result_crop,
                    voice_overrides=parse_dub_voices(overrides_text, len(saved.project.subtitles)),
                )
                st.rerun()
            except (TTSError, FFmpegError, ValueError) as exc:
                st.error(str(exc))
            except (OSError, DatabaseError):
                st.error("Could not stage the video for dubbing.")

    with t3:
        if st.button("Edit Cues", icon=":material/edit:", width="stretch", disabled=saved is None):
            open_editor(saved)

    with t4:
        if saved is not None:
            download_srt(saved, session.preferences, key="download_translation")
        else:
            st.button("SRT", icon=":material/download:", width="stretch", disabled=True)

    with t5:
        if not dub_running and dub_output_path.is_file():
            download_name = f"{Path(project_name).stem.removesuffix('.km')}.km.mp4"
            st.download_button(
                "Export MP4",
                lazy_file_bytes(dub_output_path),
                download_name,
                mime="video/mp4",
                type="primary",
                icon=":material/download:",
                key=f"nle_export_mp4_{safe_id}",
                on_click="ignore",
                width="stretch",
            )
        else:
            st.button("Export MP4", icon=":material/download:", width="stretch", disabled=True)

    if not settings.gemini_api_key:
        st.warning("AI Translation is disabled until `GEMINI_API_KEY` is configured in Streamlit Cloud Secrets or in **Settings**.")
    if running and tool_tab != "AI Translation":
        live_progress(active.project.id)
    if tool_tab != "Audio Dub" and dub_job is not None:
        if dub_running:
            _live_dub_progress(dub_job_key)
        elif dub_job.status in DUB_RESUMABLE:
            dub_progress(dub_job_key, dub_job, settings)
    if active and active.error and tool_tab != "AI Translation":
        st.error(active.error)

    render_nle_timeline(
        project_name,
        saved.project.subtitles if saved else (),
        orig_dur,
        dub_output_path.is_file(),
    )

    cues_head, cues_view = st.columns([2, 1], vertical_alignment="center")
    cues_head.html(f'<div class="studio-section-title">Subtitle Track · {len(saved.project.subtitles) if saved else 0:,} cues</div>')
    view_mode = cues_view.segmented_control(
        "Track view",
        ["Cue Table", "SRT Text"],
        default="Cue Table",
        label_visibility="collapsed",
        key="nle_cue_view",
    )
    if saved and saved.project.subtitles:
        if view_mode == "SRT Text":
            st.code(generate_srt(saved.project.subtitles), language="text", height=260)
        else:
            frame = subtitle_frame(saved.project.subtitles)
            frame.insert(0, "№", range(1, len(saved.project.subtitles) + 1))
            cols = cue_columns(
                show_chinese=session.preferences.show_chinese,
                source_language=saved.project.source_language,
            )
            cols["№"] = st.column_config.NumberColumn("№", width="small")
            st.dataframe(frame, hide_index=True, width="stretch", height=260, column_config=cols)
    else:
        st.caption("Import a movie in the Media bin above, then click **AI Translation** to populate the Khmer timeline.")

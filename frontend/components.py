from collections import Counter
from dataclasses import replace
from html import escape
import io
from pathlib import Path
from sqlite3 import Error as DatabaseError
from uuid import uuid4
from zoneinfo import ZoneInfo

import av
import pandas as pd
from PIL import Image
import streamlit as st

from config.settings import KHMER_VOICES, OUTPUT_DIR, TEMP_DIR, Settings, language_label, normalize_source_language
from core.job_store import ACTIVE, JobStore, TranslationJob
from core.subtitle_generator import generate_ass, generate_srt
from core.translation_jobs import TranslationJobs
from core.video_dubber import DubbingWorker
from frontend.demo import DemoJob, DemoPreferences, DemoWorkspace
from models.subtitle_model import Subtitle
from services.ffmpeg_service import FFmpegError, crop_video, trim_video
from services.tts_service import TTSError, is_edge_voice
from utils.file_manager import delete_project, normalize_renamed_filename, rename_project, stage_upload, temporary_folder
from utils.time_formatter import format_timestamp
from utils.validators import validate_video


DASHBOARD = "pages/0_Dashboard.py"
TRANSLATOR = "pages/1_Movie_Translator.py"
EDITOR = "pages/2_Subtitle_Editor.py"
HISTORY = "pages/3_History.py"
SETTINGS = "pages/4_Settings.py"
VIDEO_TYPES = {
    "mp4": "video/mp4",
    "m4v": "video/mp4",
    "webm": "video/webm",
    "mov": "video/quicktime",
    "mkv": "video/x-matroska",
    "avi": "video/x-msvideo",
}


def workspace() -> DemoWorkspace:
    if "project_workspace" not in st.session_state:
        st.session_state["project_workspace"] = DemoWorkspace(output_dir=OUTPUT_DIR, seed_samples=False)
    return st.session_state["project_workspace"]


@st.cache_resource
def _worker(output_dir: Path, temp_dir: Path) -> TranslationJobs:
    return TranslationJobs(output_dir, temp_dir)


def translation_worker() -> TranslationJobs:
    try:
        return _worker(OUTPUT_DIR, TEMP_DIR)
    except RuntimeError as exc:
        st.error(str(exc))
    except (OSError, DatabaseError):
        st.error("Could not open translation storage. Check available disk space and folder permissions.")
    st.stop()


def history_jobs() -> list[DemoJob | TranslationJob]:
    saved = {job.project.id: job for job in workspace().jobs()}
    worker = translation_worker()
    jobs = {job.project.id: job for job in worker.store.unfinished()}
    jobs.update(saved)
    return sorted(jobs.values(), key=lambda job: job.project.created_at, reverse=True)


def load_styles() -> None:
    st.html(Path(__file__).with_name("styles.css"))


def icon(name: str) -> str:
    return f'<span class="cinema-icon" aria-hidden="true">{name}</span>'


def page_heading(title: str, description: str) -> None:
    st.html(f'<div class="page-heading"><h1>{escape(title)}</h1><p>{escape(description)}</p></div>')


def status_markup(status: str) -> str:
    tone = {"Completed": "complete", "In progress": "working", "Failed": "failed"}.get(status, "neutral")
    return f'<span class="status-pill {tone}"><i></i>{escape(status)}</span>'


def stats_grid(jobs: list[DemoJob | TranslationJob]) -> None:
    stats = (
        ("movie", "Total projects", len(jobs), "gold"),
        ("check_circle", "Completed", sum(job.status == "Completed" for job in jobs), "green"),
        ("hourglass_top", "In progress", sum(job.status in ACTIVE for job in jobs), "blue"),
        ("subtitles", "Subtitle cues", sum(len(job.project.subtitles) for job in jobs), "purple"),
    )
    cards = "".join(
        f'<div class="stat-card"><div class="stat-icon {color}">{icon(symbol)}</div>'
        f'<div class="stat-count">{number:,}</div><div class="stat-label">{label}</div></div>'
        for symbol, label, number, color in stats
    )
    st.html(f'<div class="stats-grid">{cards}</div>')


def display_date(job: DemoJob | TranslationJob) -> str:
    return job.project.created_at.astimezone(ZoneInfo("Asia/Phnom_Penh")).strftime("%b %d, %Y")


def project_labels(jobs: list[DemoJob | TranslationJob]) -> dict[str, str]:
    labels = {job.project.id: f"{job.project.name} · {display_date(job)}" for job in jobs}
    duplicates = Counter(labels.values())
    return {
        identifier: f"{label} · {identifier[:8]}" if duplicates[label] > 1 else label
        for identifier, label in labels.items()
    }


def jobs_table(jobs: list[DemoJob | TranslationJob], label: str) -> None:
    rows = []
    for job in jobs:
        project = job.project
        if job.sample_video:
            artwork = '<img src="./app/static/lanterns.webp" width="40" height="40" alt="">'
        else:
            symbol = "subtitles" if project.source_language is None else "movie"
            artwork = f'<span class="job-art">{icon(symbol)}</span>'
        name = escape(Path(project.name).stem)
        file_kind = escape(Path(project.name).suffix.lstrip(".").upper())
        route = f"{escape(language_label(project.source_language))} to Khmer" if project.source_language else "SRT import"
        cues = f"{len(project.subtitles):,}" if project.subtitles else "—"
        rows.append(
            f'<tr><td><div class="job-name">{artwork}<div><strong>{name}</strong><small>{file_kind}</small></div>'
            f'</div></td><td>{route}</td><td>{display_date(job)}</td><td>{cues}</td>'
            f'<td>{status_markup(job.status)}</td></tr>'
        )
    st.html(
        f'<div class="table-wrap" role="region" aria-label="{escape(label)}" tabindex="0">'
        '<table class="cinema-table"><thead><tr><th scope="col">Movie</th><th scope="col">Language</th>'
        '<th scope="col">Created</th><th scope="col">Cues</th><th scope="col">Status</th>'
        f'</tr></thead><tbody>{"".join(rows)}</tbody></table></div>'
    )


def subtitle_frame(subtitles: tuple[Subtitle, ...]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "Start": format_timestamp(cue.start_ms),
                "End": format_timestamp(cue.end_ms),
                "Subtitle": cue.text,
                "Original": cue.source_text,
            }
            for cue in subtitles
        ],
        columns=("Start", "End", "Subtitle", "Original"),
        dtype="string",
    )


def cue_columns(*, show_chinese: bool, source_language: str | None = None) -> dict:
    normalized = normalize_source_language(source_language)
    source_header = f"{language_label(normalized)} dialogue" if normalized else "Original dialogue"
    return {
        "Start": st.column_config.TextColumn("Start", width="small"),
        "End": st.column_config.TextColumn("End", width="small"),
        "Subtitle": st.column_config.TextColumn("Khmer subtitle", width="large"),
        "Original": st.column_config.TextColumn(source_header, width="large") if show_chinese else None,
    }


def download_srt(job: DemoJob, preferences: DemoPreferences, *, key: str) -> None:
    cues = _srt_cues(job.project.subtitles, preferences.bilingual_srt)
    stem = Path(job.project.name).stem
    suffix = ".km.srt" if job.project.source_language else ".srt"
    st.download_button(
        "Download SRT", generate_srt(cues).encode("utf-8"), f"{stem}{suffix}",
        mime="application/x-subrip", icon=":material/download:", key=key, on_click="ignore",
    )


def editor_downloads(name: str, cues: tuple[Subtitle, ...], *, bilingual_srt: bool) -> None:
    stem = Path(name).stem.removesuffix(".km")
    srt, ass = st.columns(2)
    srt.download_button(
        "Export SRT", generate_srt(_srt_cues(cues, bilingual_srt)).encode("utf-8"), f"{stem}.km.srt",
        mime="application/x-subrip", icon=":material/download:", on_click="ignore", disabled=not cues,
    )
    ass.download_button(
        "Export ASS", generate_ass(cues).encode("utf-8-sig"), f"{stem}.km.ass",
        mime="text/x-ssa", icon=":material/download:", on_click="ignore", disabled=not cues,
    )


def _srt_cues(cues: tuple[Subtitle, ...], bilingual: bool) -> tuple[Subtitle, ...]:
    if not bilingual:
        return cues
    return tuple(replace(cue, text=f"{cue.text}\n{cue.source_text}") if cue.source_text else cue for cue in cues)


def open_editor(job: DemoJob) -> None:
    st.session_state["demo_editor_pending"] = job.project.id
    st.switch_page(EDITOR)


def saved_source_video(project_id: str) -> Path | None:
    safe_id = "".join(ch for ch in project_id if ch.isalnum() or ch in ("-", "_"))
    if not safe_id:
        return None
    videos_dir = OUTPUT_DIR / "videos"
    if not videos_dir.is_dir():
        return None
    for ext in VIDEO_TYPES:
        candidate = videos_dir / f"{safe_id}.{ext}"
        if candidate.is_file():
            return candidate
    return None


def saved_dubbed_video(project_id: str) -> Path | None:
    safe_id = "".join(ch for ch in project_id if ch.isalnum() or ch in ("-", "_"))
    if not safe_id:
        return None
    candidate = OUTPUT_DIR / "dubbed" / f"{safe_id}.km.mp4"
    return candidate if candidate.is_file() else None


def reset_movie() -> None:
    st.session_state.pop("active_translation_id", None)
    st.session_state.pop("movie_upload", None)
    st.session_state.pop("cropped_upload_path", None)
    st.session_state["new_translation_mode"] = True
    st.session_state["movie_upload_version"] = st.session_state.get("movie_upload_version", 0) + 1


_CROP_PRESETS: dict[str, tuple[int, int, int, int]] = {
    "Custom": (0, 0, 0, 0),
    "Remove bottom subtitles (Bottom 12%)": (0, 12, 0, 0),
    "Remove top & bottom bars (Top 10%, Bottom 12%)": (10, 12, 0, 0),
    "Remove side bars (Left 12%, Right 12%)": (0, 0, 12, 12),
}


@st.cache_data(max_entries=16, show_spinner=False)
def _extract_frame_from_path(path_str: str, mtime_ns: int) -> bytes | None:
    try:
        with av.open(path_str) as container:
            if not container.streams.video:
                return None
            stream = container.streams.video[0]
            if container.duration and container.duration > 2_000_000:
                try:
                    container.seek(int(container.duration * 0.15))
                except Exception:
                    pass
            for frame in container.decode(stream):
                image = frame.to_image()
                image.thumbnail((720, 480))
                out = io.BytesIO()
                image.save(out, format="JPEG", quality=82)
                return out.getvalue()
    except Exception:
        return None
    return None


@st.cache_data(max_entries=8, show_spinner=False)
def _extract_frame_from_upload(name: str, size: int, _video: object) -> bytes | None:
    try:
        data = _video.getvalue()
        with av.open(io.BytesIO(data)) as container:
            if not container.streams.video:
                return None
            for frame in container.decode(video=0):
                image = frame.to_image()
                image.thumbnail((720, 480))
                out = io.BytesIO()
                image.save(out, format="JPEG", quality=82)
                return out.getvalue()
    except Exception:
        return None
    return None


def _preview_frame_bytes(video: object | None) -> bytes | None:
    if isinstance(video, Path) and video.is_file():
        return _extract_frame_from_path(str(video), video.stat().st_mtime_ns)
    if video is not None and hasattr(video, "getvalue") and hasattr(video, "name"):
        size = int(getattr(video, "size", 0) or 0)
        return _extract_frame_from_upload(str(video.name), size, video)
    return None


def _render_crop_controls(
    video: object | None, *, key_prefix: str, disabled: bool = False
) -> tuple[int, int, int, int]:
    preset_key = f"{key_prefix}_crop_preset"
    top_key = f"{key_prefix}_crop_top"
    bottom_key = f"{key_prefix}_crop_bottom"
    left_key = f"{key_prefix}_crop_left"
    right_key = f"{key_prefix}_crop_right"

    def _apply_preset() -> None:
        chosen = st.session_state.get(preset_key, "Custom")
        if chosen != "Custom":
            t, b, l, r = _CROP_PRESETS[chosen]
            st.session_state[top_key] = t
            st.session_state[bottom_key] = b
            st.session_state[left_key] = l
            st.session_state[right_key] = r

    st.selectbox(
        "Crop preset",
        list(_CROP_PRESETS),
        key=preset_key,
        on_change=_apply_preset,
        disabled=disabled,
    )
    c1, c2 = st.columns(2)
    top = c1.slider("Top %", 0, 40, key=top_key, disabled=disabled)
    bottom = c2.slider("Bottom %", 0, 40, key=bottom_key, disabled=disabled)
    c3, c4 = st.columns(2)
    left = c3.slider("Left %", 0, 40, key=left_key, disabled=disabled)
    right = c4.slider("Right %", 0, 40, key=right_key, disabled=disabled)

    frame_bytes = _preview_frame_bytes(video)
    if frame_bytes and (top or bottom or left or right):
        img = Image.open(io.BytesIO(frame_bytes))
        w, h = img.size
        x0, y0 = int(w * left / 100), int(h * top / 100)
        x1, y1 = max(x0 + 2, int(w * (100 - right) / 100)), max(y0 + 2, int(h * (100 - bottom) / 100))
        st.image(img.crop((x0, y0, x1, y1)), caption="Cropped frame preview", width="content")
    return top, bottom, left, right


def crop_video_file(
    video: object,
    target_path: Path,
    crop_box: tuple[float, float, float, float],
    settings: Settings,
    *,
    fallback_name: str = "movie.mp4",
) -> Path:
    top, bottom, left, right = crop_box
    if isinstance(video, Path):
        crop_video(
            video,
            target_path,
            top_pct=top,
            bottom_pct=bottom,
            left_pct=left,
            right_pct=right,
            binary=settings.ffmpeg_binary,
        )
        return target_path

    name = getattr(video, "name", fallback_name)
    suffix = validate_video(name, None, None)
    with temporary_folder(TEMP_DIR, "crop-src-") as folder:
        staged = folder / f"source.{suffix}"
        stage_upload(video, staged, None, None)
        crop_video(
            staged,
            target_path,
            top_pct=top,
            bottom_pct=bottom,
            left_pct=left,
            right_pct=right,
            binary=settings.ffmpeg_binary,
        )
    return target_path


@st.cache_data(max_entries=16, show_spinner=False)
def _video_duration_from_path(path_str: str, mtime_ns: int) -> float | None:
    try:
        with av.open(path_str) as container:
            if container.duration and container.duration > 0:
                return float(container.duration) / 1_000_000.0
    except Exception:
        return None
    return None


@st.cache_data(max_entries=8, show_spinner=False)
def _video_duration_from_upload(name: str, size: int, _video: object) -> float | None:
    try:
        data = _video.getvalue()
        with av.open(io.BytesIO(data)) as container:
            if container.duration and container.duration > 0:
                return float(container.duration) / 1_000_000.0
    except Exception:
        return None
    return None


def _get_video_duration_seconds(video: object | None) -> float | None:
    if isinstance(video, Path) and video.is_file():
        return _video_duration_from_path(str(video), video.stat().st_mtime_ns)
    if video is not None and hasattr(video, "getvalue") and hasattr(video, "name"):
        size = int(getattr(video, "size", 0) or 0)
        return _video_duration_from_upload(str(video.name), size, video)
    return None


def _format_mmss(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    mins, secs = divmod(total, 60)
    return f"{mins:02d}:{secs:02d}"


def trim_video_file(
    video: object,
    target_path: Path,
    start_seconds: float,
    end_seconds: float,
    settings: Settings,
    *,
    fallback_name: str = "movie.mp4",
) -> Path:
    if isinstance(video, Path):
        trim_video(
            video,
            target_path,
            start_seconds=start_seconds,
            end_seconds=end_seconds,
            binary=settings.ffmpeg_binary,
        )
        return target_path

    name = getattr(video, "name", fallback_name)
    suffix = validate_video(name, None, None)
    with temporary_folder(TEMP_DIR, "trim-src-") as folder:
        staged = folder / f"source.{suffix}"
        stage_upload(video, staged, None, None)
        trim_video(
            staged,
            target_path,
            start_seconds=start_seconds,
            end_seconds=end_seconds,
            binary=settings.ffmpeg_binary,
        )
    return target_path


def video_trimmer(
    video: object,
    settings: Settings,
    *,
    key_prefix: str,
    target_path: Path | None = None,
    disabled: bool = False,
) -> Path | None:
    exp = st.expander("Trim / Set duration (minutes)", icon=":material/content_cut:", key=f"{key_prefix}_trim_exp", on_change="rerun")
    if not exp.open:
        return None
    with exp:
        total_sec = _get_video_duration_seconds(video)
        if total_sec is None or total_sec < 1.0:
            st.info("Could not read video duration for trimming.")
            return None

        total_min = round(total_sec / 60.0, 2)
        st.caption(f"Original length: **{_format_mmss(total_sec)}** ({total_min:.2f} min)")

        start_key = f"{key_prefix}_trim_start_min"
        dur_key = f"{key_prefix}_trim_dur_min"
        if start_key not in st.session_state:
            st.session_state[start_key] = 0.0
        if dur_key not in st.session_state:
            st.session_state[dur_key] = total_min

        # Clamp stored values if video changed
        st.session_state[start_key] = min(max(0.0, float(st.session_state[start_key])), max(0.0, total_min - 0.05))
        max_remaining = max(0.05, round(total_min - st.session_state[start_key], 2))
        st.session_state[dur_key] = min(max(0.05, float(st.session_state[dur_key])), max_remaining)

        preset_options = [p for p in (1.0, 3.0, 5.0, 10.0) if p < total_min]
        if preset_options:
            preset_cols = st.columns(len(preset_options) + 1)
            for idx, mins in enumerate(preset_options):
                if preset_cols[idx].button(f"{int(mins)} min", key=f"{key_prefix}_p_{int(mins)}", disabled=disabled, width="stretch"):
                    st.session_state[start_key] = 0.0
                    st.session_state[dur_key] = mins
                    st.rerun()
            if preset_cols[-1].button("Full", key=f"{key_prefix}_p_full", disabled=disabled, width="stretch"):
                st.session_state[start_key] = 0.0
                st.session_state[dur_key] = total_min
                st.rerun()

        c1, c2 = st.columns(2)
        start_min = c1.number_input(
            "Start (minutes)",
            min_value=0.0,
            max_value=max(0.0, round(total_min - 0.05, 2)),
            step=0.25,
            format="%.2f",
            key=start_key,
            disabled=disabled,
        )
        max_dur = max(0.05, round(total_min - start_min, 2))
        duration_min = c2.number_input(
            "Playback duration (minutes)",
            min_value=0.05,
            max_value=max_dur,
            step=0.25,
            format="%.2f",
            key=dur_key,
            disabled=disabled,
        )

        start_sec = start_min * 60.0
        end_sec = min(total_sec, (start_min + duration_min) * 60.0)
        st.caption(
            f"Clip range: **{_format_mmss(start_sec)} → {_format_mmss(end_sec)}** "
            f"(**{_format_mmss(end_sec - start_sec)}** · {(end_sec - start_sec) / 60.0:.2f} min)"
        )
        is_trimmed = start_sec > 0.05 or (total_sec - end_sec) > 0.25
        if st.button(
            "Apply playback duration",
            type="primary",
            icon=":material/content_cut:",
            key=f"{key_prefix}_trim_apply",
            disabled=disabled or not is_trimmed,
            width="stretch",
        ):
            dest = target_path or (TEMP_DIR / "cropped-uploads" / f"{uuid4().hex}.mp4")
            with st.spinner("Trimming video with FFmpeg…"):
                try:
                    trim_video_file(video, dest, start_sec, end_sec, settings)
                    return dest
                except (FFmpegError, ValueError) as exc:
                    st.error(str(exc))
                except OSError:
                    st.error("Could not write the trimmed video. Check disk space and permissions.")
    return None


def upload_video_cropper(
    video: object,
    settings: Settings,
    *,
    key_prefix: str,
    target_path: Path | None = None,
    disabled: bool = False,
) -> Path | None:
    exp = st.expander("Crop video", icon=":material/crop:", key=f"{key_prefix}_exp", on_change="rerun")
    if not exp.open:
        return None
    with exp:
        st.caption("Trim top/bottom bars, watermarks, or hardcoded subtitles from the video.")
        top, bottom, left, right = _render_crop_controls(video, key_prefix=key_prefix, disabled=disabled)
        has_crop = any((top, bottom, left, right))
        if st.button(
            "Apply crop to video",
            type="primary",
            icon=":material/crop:",
            key=f"{key_prefix}_apply",
            disabled=disabled or not has_crop,
            width="stretch",
        ):
            dest = target_path or (TEMP_DIR / "cropped-uploads" / f"{uuid4().hex}.mp4")
            with st.spinner("Cropping video with FFmpeg…"):
                try:
                    crop_video_file(video, dest, (top, bottom, left, right), settings)
                    return dest
                except (FFmpegError, ValueError) as exc:
                    st.error(str(exc))
                except OSError:
                    st.error("Could not write the cropped video. Check disk space and permissions.")
    return None


def rename_movie_project(project_id: str, current_name: str, new_name: str) -> str:
    final_name = normalize_renamed_filename(current_name, new_name)
    session = workspace()
    if hasattr(session, "rename"):
        session.rename(project_id, final_name)
    else:
        try:
            rename_project(project_id, final_name, OUTPUT_DIR)
        except FileNotFoundError:
            pass
    worker = translation_worker()
    if worker.store.get(project_id) is not None:
        if hasattr(worker.store, "rename"):
            worker.store.rename(project_id, final_name)
        else:
            JobStore(worker.store.path.parent).rename(project_id, final_name)
    return final_name


def delete_movie_project(project_id: str) -> None:
    worker = translation_worker()
    job = worker.store.get(project_id)
    if job is not None and job.status in ACTIVE:
        raise ValueError("Wait for this movie to finish processing before deleting it.")
    session = workspace()
    if hasattr(session, "delete"):
        session.delete(project_id)
    else:
        delete_project(project_id, OUTPUT_DIR)
        if hasattr(session, "_jobs"):
            session._jobs.pop(project_id, None)
    if hasattr(worker.store, "delete"):
        worker.store.delete(project_id)
    else:
        JobStore(worker.store.path.parent).delete(project_id)
    if st.session_state.get("active_translation_id") == project_id:
        st.session_state.pop("active_translation_id", None)
    if st.session_state.get("demo_editor_project") == project_id:
        st.session_state.pop("demo_editor_project", None)
    drafts = st.session_state.get("subtitle_editor_drafts")
    if isinstance(drafts, dict):
        drafts.pop(project_id, None)
    attached = st.session_state.get("editor_attachment")
    if attached and attached[0] == project_id:
        st.session_state.pop("editor_attachment", None)


@st.cache_resource
def _dub_worker() -> DubbingWorker:
    return DubbingWorker()


@st.fragment(run_every=1.2)
def _live_dub_progress(job_key: str) -> None:
    job = _dub_worker().get(job_key)
    if job is None or job.status != "In progress":
        st.rerun()
    st.progress(job.progress, text=job.detail or "Generating Khmer voiceover…")


def khmer_dub_exporter(
    project_id: str,
    name: str,
    cues: tuple[Subtitle, ...],
    video: object | None,
    settings: Settings,
    *,
    key_prefix: str,
) -> None:
    safe_id = "".join(ch for ch in project_id if ch.isalnum() or ch in ("-", "_")) or "movie"
    job_key = f"{key_prefix}_{safe_id}"
    output_path = OUTPUT_DIR / "dubbed" / f"{safe_id}.km.mp4"
    download_name = f"{Path(name).stem.removesuffix('.km')}.km.mp4"
    worker = _dub_worker()
    job = worker.get(job_key)
    running = job is not None and job.status == "In progress"

    exp = st.expander(
        "Export Khmer-dubbed video (Speak Khmer MP4)",
        expanded=running,
        icon=":material/record_voice_over:",
        key=f"{job_key}_expander",
        on_change="rerun",
    )
    if not exp.open:
        return

    with exp:
        st.caption("Generate Khmer voiceover from the translated subtitles and mix it into the video.")
        if not cues:
            st.info("Translate or add Khmer subtitles before exporting a dubbed video.")
            return
        if video is None:
            st.info("Keep the uploaded movie selected (or attach a preview video in Subtitle Editor) to export a Khmer-dubbed MP4.")
            return

        voice_col, mix_col = st.columns([1, 1], vertical_alignment="bottom")
        voice = voice_col.selectbox(
            "Khmer voice",
            list(KHMER_VOICES),
            format_func=KHMER_VOICES.__getitem__,
            key=f"{key_prefix}_dub_voice_{safe_id}",
            disabled=running,
        )
        audio_mode = mix_col.segmented_control(
            "Original movie audio",
            ["Keep low background", "Replace completely"],
            default="Keep low background",
            key=f"{key_prefix}_dub_mode_{safe_id}",
            disabled=running,
        )
        keep_background = audio_mode != "Replace completely"
        needs_key = not is_edge_voice(voice) and not settings.gemini_api_key
        if needs_key:
            st.info("Set GEMINI_API_KEY on the server to use Gemini voices, or pick Sreymom / Piseth (Fast, Free).")

        use_crop = st.toggle(
            "Crop result video",
            value=False,
            key=f"{key_prefix}_dub_crop_toggle_{safe_id}",
            disabled=running,
        )
        crop_box: tuple[int, int, int, int] = (0, 0, 0, 0)
        if use_crop:
            crop_source = output_path if output_path.is_file() else video
            crop_box = _render_crop_controls(crop_source, key_prefix=f"{key_prefix}_dub_{safe_id}", disabled=running)

        active_crop = crop_box if use_crop and any(crop_box) else None
        if st.button(
            "Generate Khmer-dubbed MP4",
            type="primary",
            icon=":material/movie_edit:",
            key=f"{key_prefix}_dub_generate_{safe_id}",
            width="stretch",
            disabled=running or worker.is_busy() or needs_key,
        ):
            try:
                video_name = video.name if hasattr(video, "name") else name
                worker.start(
                    job_key,
                    video,
                    video_name,
                    cues,
                    output_path,
                    settings,
                    voice=voice,
                    keep_background_audio=keep_background,
                    crop=active_crop,
                )
                st.rerun()
            except (TTSError, FFmpegError, ValueError) as exc:
                st.error(str(exc))
            except OSError:
                st.error("Could not stage the video for dubbing. Check available disk space and folder permissions.")

        if running:
            _live_dub_progress(job_key)
        elif job is not None and job.status == "Failed" and job.error:
            st.error(job.error)
        elif job is not None and job.status == "Completed":
            st.success("Khmer-dubbed video is ready.")

        if not running and output_path.is_file():
            if use_crop and any(crop_box):
                if st.button(
                    "Crop existing result MP4 (fast, keeps Khmer voice)",
                    icon=":material/crop:",
                    key=f"{key_prefix}_dub_crop_existing_{safe_id}",
                    width="stretch",
                ):
                    with st.spinner("Cropping Khmer-dubbed MP4…"):
                        try:
                            crop_video_file(output_path, output_path, crop_box, settings)
                            st.success("Result video cropped.")
                            st.rerun()
                        except (FFmpegError, ValueError) as exc:
                            st.error(str(exc))
            st.video(output_path)
            trimmed_result = video_trimmer(
                output_path,
                settings,
                key_prefix=f"{key_prefix}_dub_{safe_id}",
                target_path=output_path,
            )
            if trimmed_result is not None:
                st.success("Result video duration updated.")
                st.rerun()
            with output_path.open("rb") as handle:
                st.download_button(
                    "Download Khmer-dubbed MP4",
                    handle,
                    download_name,
                    mime="video/mp4",
                    icon=":material/download:",
                    key=f"{key_prefix}_dub_download_{safe_id}",
                    on_click="ignore",
                    width="stretch",
                )

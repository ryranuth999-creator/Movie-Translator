from collections import Counter
from dataclasses import replace
from hashlib import sha256
from html import escape
import io
import os
from pathlib import Path
import re
from sqlite3 import Error as DatabaseError
from uuid import uuid4
from zoneinfo import ZoneInfo

import av
import pandas as pd
from PIL import Image
import streamlit as st

from config.settings import KHMER_VOICES, OUTPUT_DIR, TEMP_DIR, Settings, language_label, normalize_source_language
from core.dub_store import DUB_ACTIVE, DUB_RESUMABLE, DubJob
from core.dubbing_jobs import DubbingWorker
from core.job_store import ACTIVE, JobStore, TranslationJob
from core.subtitle_generator import generate_ass, generate_srt
from core.translation_jobs import TranslationJobs
from frontend.demo import DemoJob, DemoPreferences, DemoWorkspace
from models.subtitle_model import Subtitle
from services.ffmpeg_service import (
    FFmpegError,
    crop_percentages_for_aspect,
    crop_video,
    is_browser_playable_video,
    remove_video_interval,
    transcode_for_browser,
    trim_video,
)
from services.local_media_server import LocalMediaServer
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
_STATIC_MEDIA_DIR = Path(__file__).resolve().parents[1] / "static" / "_media"
_UPLOAD_CACHE_DIR = TEMP_DIR / "playback-cache"
_MAX_STATIC_MEDIA_FILES = 8
_MAX_UPLOAD_CACHE_FILES = 4
# Streamlit's /app/static/ endpoint returns 404 for files > 200 MB (MAX_APP_STATIC_FILE_SIZE).
_STATIC_SERVING_MAX_BYTES = 195 * 1024 * 1024


@st.cache_resource
def _local_media_server() -> LocalMediaServer | None:
    try:
        return LocalMediaServer()
    except OSError:
        return None


def _prune_dir(directory: Path, max_files: int, keep: Path | None = None) -> None:
    if not directory.is_dir():
        return
    entries = [p for p in directory.iterdir() if p.is_file()]
    if len(entries) <= max_files:
        return
    entries.sort(key=lambda p: p.stat().st_mtime_ns, reverse=True)
    for stale in entries[max_files:]:
        if keep is not None and stale == keep:
            continue
        try:
            stale.unlink(missing_ok=True)
        except OSError:
            pass


def _can_use_local_media_server() -> bool:
    """Only use the loopback Range server when serving a browser on this machine (not cloud hosts)."""
    if os.environ.get("STREAMLIT_SHARING_MODE") or os.environ.get("SPACE_ID"):
        return False
    try:
        host = str(st.context.headers.get("host", "") or "").strip().lower()
    except Exception:
        host = ""
    if host and not host.startswith(("localhost", "127.0.0.1", "[::1]")):
        return False
    return True


def _url_for_local_video(path: Path) -> str | Path:
    """Return a fast streaming URL for a local video Path, handling files >200 MB seamlessly."""
    try:
        stat = path.stat()
    except OSError:
        return path

    if stat.st_size <= _STATIC_SERVING_MAX_BYTES:
        try:
            _STATIC_MEDIA_DIR.mkdir(parents=True, exist_ok=True)
            suffix = path.suffix.lower() or ".mp4"
            digest = sha256(f"{path.resolve()}|{stat.st_mtime_ns}|{stat.st_size}".encode("utf-8")).hexdigest()[:16]
            target = _STATIC_MEDIA_DIR / f"f_{digest}{suffix}"
            if not target.exists():
                os.link(path, target)
                _prune_dir(_STATIC_MEDIA_DIR, _MAX_STATIC_MEDIA_FILES, keep=target)
            return f"/app/static/_media/{target.name}"
        except OSError:
            pass

    if _can_use_local_media_server():
        server = _local_media_server()
        if server is not None:
            try:
                return server.register(path)
            except OSError:
                pass
    return path


def stage_video_for_playback(video: object | None) -> tuple[str | object | None, Path | None]:
    """Return a fast streaming URL (no RAM copy, no 200 MB cap) plus local disk Path."""
    if video is None:
        return None, None

    if isinstance(video, Path):
        if not video.is_file():
            return video, None
        return _url_for_local_video(video), video

    if hasattr(video, "name") and hasattr(video, "read"):
        try:
            _UPLOAD_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        except OSError:
            return video, None
        suffix = Path(str(video.name)).suffix.lower() or ".mp4"
        size = int(getattr(video, "size", 0) or 0)
        digest = sha256(f"{video.name}|{size}".encode("utf-8")).hexdigest()[:16]
        target = _UPLOAD_CACHE_DIR / f"u_{digest}{suffix}"
        if not target.exists() or (size > 0 and target.stat().st_size != size):
            tmp = _UPLOAD_CACHE_DIR / f".tmp_{digest}_{uuid4().hex[:6]}{suffix}"
            try:
                pos = video.tell() if hasattr(video, "tell") else None
                if hasattr(video, "seek"):
                    video.seek(0)
                with tmp.open("wb") as out:
                    while chunk := video.read(1024 * 1024):
                        out.write(chunk)
                if pos is not None and hasattr(video, "seek"):
                    video.seek(pos)
                tmp.replace(target)
                _prune_dir(_UPLOAD_CACHE_DIR, _MAX_UPLOAD_CACHE_FILES, keep=target)
            except OSError:
                tmp.unlink(missing_ok=True)
                return video, None
        return _url_for_local_video(target), target

    return video, None


@st.cache_data(max_entries=32, show_spinner=False)
def _cached_is_browser_playable(path_str: str, mtime_ns: int, size: int) -> bool:
    return is_browser_playable_video(Path(path_str))


def _ensure_browser_playable_path(local_path: Path) -> Path:
    """Convert non-H.264 videos (e.g. HEVC/H.265, MKV, AVI) once into a cached H.264 MP4 for browser preview."""
    try:
        stat = local_path.stat()
    except OSError:
        return local_path
    if _cached_is_browser_playable(str(local_path), stat.st_mtime_ns, stat.st_size):
        return local_path

    try:
        _UPLOAD_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    except OSError:
        return local_path
    digest = sha256(f"h264|{local_path.resolve()}|{stat.st_mtime_ns}|{stat.st_size}".encode("utf-8")).hexdigest()[:16]
    converted = _UPLOAD_CACHE_DIR / f"h264_{digest}.mp4"
    if converted.is_file() and converted.stat().st_size > 0:
        return converted

    with st.spinner("Converting video codec (HEVC/non-H.264 → H.264) for browser preview…"):
        try:
            transcode_for_browser(local_path, converted)
            _prune_dir(_UPLOAD_CACHE_DIR, _MAX_UPLOAD_CACHE_FILES + 4, keep=converted)
            return converted
        except FFmpegError:
            return local_path


def render_video_player(
    video: object | None,
    *,
    format: str | None = None,
    subtitles: object = None,
    start_time: int = 0,
) -> None:
    """Render st.video via static/Range serving and auto-convert HEVC/non-H.264 videos for browser playback."""
    if video is None:
        return
    source, local_path = stage_video_for_playback(video)
    if local_path is not None and local_path.is_file():
        playable = _ensure_browser_playable_path(local_path)
        if playable != local_path:
            source = _url_for_local_video(playable)
            local_path = playable
            format = "video/mp4"
    if format is None:
        ref_name = local_path.name if local_path is not None else getattr(video, "name", "movie.mp4")
        suffix = Path(str(ref_name)).suffix.lower().lstrip(".")
        format = VIDEO_TYPES.get(suffix, "video/mp4")
    kwargs: dict[str, object] = {"format": format}
    if subtitles is not None:
        kwargs["subtitles"] = subtitles
    if start_time:
        kwargs["start_time"] = start_time
    st.video(source, **kwargs)


def lazy_file_bytes(path: Path):
    """Return a zero-arg callable for st.download_button so large MP4s are read only on click."""
    def _read() -> bytes:
        return path.read_bytes()

    return _read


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
    _, local_path = stage_video_for_playback(video)
    if local_path is not None and local_path.is_file():
        return _extract_frame_from_path(str(local_path), local_path.stat().st_mtime_ns)
    if isinstance(video, Path) and video.is_file():
        return _extract_frame_from_path(str(video), video.stat().st_mtime_ns)
    if video is not None and hasattr(video, "getvalue") and hasattr(video, "name"):
        size = int(getattr(video, "size", 0) or 0)
        return _extract_frame_from_upload(str(video.name), size, video)
    return None


def _render_crop_controls(
    video: object | None, *, key_prefix: str, disabled: bool = False
) -> tuple[float, float, float, float]:
    preset_key = f"{key_prefix}_crop_preset"
    top_key = f"{key_prefix}_crop_top"
    bottom_key = f"{key_prefix}_crop_bottom"
    left_key = f"{key_prefix}_crop_left"
    right_key = f"{key_prefix}_crop_right"
    aspect_key = f"{key_prefix}_aspect_ratio"
    frame_bytes = _preview_frame_bytes(video)

    def _apply_aspect_ratio() -> None:
        ratio_name = st.session_state.get(aspect_key, "Keep original")
        ratios = {"9:16 · Portrait": 9 / 16, "1:1 · Square": 1.0, "16:9 · Landscape": 16 / 9, "4:3 · Classic": 4 / 3}
        if ratio_name == "Keep original":
            margins = (0.0, 0.0, 0.0, 0.0)
        elif ratio_name in ratios and frame_bytes:
            with Image.open(io.BytesIO(frame_bytes)) as image:
                margins = crop_percentages_for_aspect(image.width, image.height, ratios[ratio_name])
        else:
            return
        st.session_state[preset_key] = "Custom"
        st.session_state[top_key], st.session_state[bottom_key], st.session_state[left_key], st.session_state[right_key] = margins

    st.selectbox(
        "Video aspect ratio",
        ["Keep original", "9:16 · Portrait", "1:1 · Square", "16:9 · Landscape", "4:3 · Classic", "Custom crop"],
        key=aspect_key,
        on_change=_apply_aspect_ratio,
        disabled=disabled,
        help="Choose a ratio to crop the video around its center, or keep the original frame.",
    )

    def _apply_preset() -> None:
        chosen = st.session_state.get(preset_key, "Custom")
        if chosen != "Custom":
            t, b, l, r = _CROP_PRESETS[chosen]
            st.session_state[top_key] = t
            st.session_state[bottom_key] = b
            st.session_state[left_key] = l
            st.session_state[right_key] = r
            st.session_state[aspect_key] = "Custom crop"

    st.selectbox(
        "Crop preset",
        list(_CROP_PRESETS),
        key=preset_key,
        on_change=_apply_preset,
        disabled=disabled,
    )
    c1, c2 = st.columns(2)
    mark_custom = lambda: st.session_state.__setitem__(aspect_key, "Custom crop")
    top = c1.slider("Top %", 0.0, 40.0, step=0.1, key=top_key, disabled=disabled, on_change=mark_custom)
    bottom = c2.slider("Bottom %", 0.0, 40.0, step=0.1, key=bottom_key, disabled=disabled, on_change=mark_custom)
    c3, c4 = st.columns(2)
    left = c3.slider("Left %", 0.0, 40.0, step=0.1, key=left_key, disabled=disabled, on_change=mark_custom)
    right = c4.slider("Right %", 0.0, 40.0, step=0.1, key=right_key, disabled=disabled, on_change=mark_custom)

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
    _, local_path = stage_video_for_playback(video)
    if local_path is not None and local_path.is_file():
        return _video_duration_from_path(str(local_path), local_path.stat().st_mtime_ns)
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


def remove_dubbed_video_section(
    video: Path,
    settings: Settings,
    *,
    key_prefix: str,
    disabled: bool = False,
) -> bool:
    duration = _get_video_duration_seconds(video)
    if duration is None or duration < 1.0:
        st.info("Could not read the dubbed video's duration.")
        return False

    st.subheader("Remove a middle section", anchor=False)
    st.caption("Enter times as MM:SS. The app removes that part from both video and audio, then joins the remaining parts.")
    start_col, end_col = st.columns(2)
    start_text = start_col.text_input("Remove from (MM:SS)", placeholder="02:32", key=f"{key_prefix}_remove_start")
    end_text = end_col.text_input("Remove through (MM:SS)", placeholder="02:35", key=f"{key_prefix}_remove_end")
    st.caption("This replaces the dubbed MP4 and uses one CPU thread to keep the computer responsive. Subtitle cue times and SRT are not shifted.")

    def parse_timecode(value: str) -> float:
        parts = value.strip().split(":")
        if len(parts) != 2 or not parts[0].isdigit():
            raise ValueError("Use MM:SS timecodes, such as 02:32.")
        try:
            seconds = float(parts[1])
        except ValueError as exc:
            raise ValueError("Use MM:SS timecodes, such as 02:32.") from exc
        if not 0 <= seconds < 60:
            raise ValueError("Seconds must be between 00 and 59.")
        return int(parts[0]) * 60 + seconds

    start = end = None
    problem = "Enter both timecodes."
    if start_text and end_text:
        try:
            start, end = parse_timecode(start_text), parse_timecode(end_text)
            if end <= start:
                problem = "The end time must be after the start time."
            elif end >= duration:
                problem = f"The end time must be before the video's end ({_format_mmss(duration)})."
            else:
                problem = ""
                st.caption(f"This removes {_format_mmss(end - start)} and leaves about {_format_mmss(duration - (end - start))}.")
        except ValueError as exc:
            problem = str(exc)
    if problem and start_text and end_text:
        st.warning(problem)

    if st.button(
        "Remove section from dubbed MP4",
        type="primary",
        icon=":material/content_cut:",
        key=f"{key_prefix}_remove_apply",
        disabled=disabled or not start_text or not end_text or bool(problem),
        width="stretch",
    ):
        assert start is not None and end is not None
        with st.spinner("Removing the selected section and joining video/audio. This can take several minutes…"):
            try:
                remove_video_interval(
                    video,
                    video,
                    start_seconds=start,
                    end_seconds=end,
                    binary=settings.ffmpeg_binary,
                )
                st.success("Section removed from the dubbed MP4. Video and audio remain in sync.")
                st.caption("This changes the dubbed MP4 only; the subtitle cue times and SRT remain unchanged.")
                return True
            except (FFmpegError, ValueError) as exc:
                st.error(str(exc))
            except OSError:
                st.error("Could not write the edited video. Check disk space and permissions.")
    return False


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
    if _dub_worker().get(project_id):
        _dub_worker().delete(project_id)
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
    if _STATIC_MEDIA_DIR.is_dir():
        for entry in _STATIC_MEDIA_DIR.iterdir():
            if entry.name.startswith("f_") and entry.is_file():
                try:
                    if entry.stat().st_nlink <= 1:
                        entry.unlink(missing_ok=True)
                except OSError:
                    pass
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
    return DubbingWorker(OUTPUT_DIR, TEMP_DIR)


@st.fragment(run_every=1.5)
def _live_dub_progress(job_key: str) -> None:
    job = _dub_worker().get(job_key)
    if job is None or job.status not in DUB_ACTIVE:
        st.rerun()
    dub_progress(job_key, job, None)


def dub_progress(job_key: str, job: DubJob | None, settings: Settings | None) -> None:
    if job is None:
        return
    st.progress(job.progress, text=f"{job.status} · {job.detail}")
    if job.total:
        st.caption(
            f"TTS generation · {job.completed:,} / {job.total:,} ({job.progress:.0%}) · "
            f"Completed {job.completed:,} · Processing {len(job.processing):,} · "
            f"Failed {job.failed:,} · Cached {job.cached:,}"
        )
    if job.status == "In progress" and job.current is not None and job.detail == "Generating Khmer speech":
        current = ", ".join(map(str, job.processing)) or str(job.current)
        eta = f" · About {_format_mmss(job.eta_seconds)} remaining for speech" if job.eta_seconds else ""
        st.caption(f"Current segment {current}{eta}")
    if job.error:
        st.error(job.error)
    if job.timing_warnings:
        with st.popover(f"Timing notes · {len(job.timing_warnings)} segments"):
            for warning in job.timing_warnings:
                st.caption(warning)

    worker = _dub_worker()
    try:
        if job.status in DUB_ACTIVE:
            pause, cancel = st.columns(2)
            if pause.button("Pause", key=f"dub_pause_{job_key}", disabled=job.status != "In progress"):
                worker.control(job_key)
                st.rerun()
            if cancel.button("Cancel", key=f"dub_cancel_{job_key}", disabled=job.status == "Cancelling"):
                worker.control(job_key, cancel=True)
                st.rerun()
        elif settings and job.status in DUB_RESUMABLE:
            resume, cancel = st.columns(2)
            label = "Retry failed segments" if job.status == "Failed" and job.failed else "Resume"
            if resume.button(label, key=f"dub_resume_{job_key}", disabled=worker.is_busy()):
                worker.resume(job_key, settings)
                st.rerun()
            if cancel.button("Cancel saved job", key=f"dub_discard_{job_key}", disabled=worker.is_busy()):
                worker.control(job_key, cancel=True)
                st.rerun()
    except (ValueError, RuntimeError) as exc:
        st.error(str(exc))
    except (OSError, DatabaseError):
        st.error("Could not update the saved dubbing job.")


def dub_mix_controls(
    key: str, keep_background: bool, disabled: bool, original: float = 0.18, voice: float = 1.0,
) -> tuple[float, float]:
    background, khmer = st.columns(2)
    original_volume = background.slider("Original audio volume", 0, 100, round(original * 100), format="%d%%",
                                        key=f"{key}_background", disabled=disabled or not keep_background)
    voice_volume = khmer.slider("Khmer voice volume", 0, 150, round(voice * 100), format="%d%%",
                               key=f"{key}_khmer", disabled=disabled)
    return original_volume / 100, voice_volume / 100


_AUTO_DUB_VOICES = ("auto", "piseth-sreymom", "gemini-auto")
_VOICE_ALIASES = {
    "piseth": "km-KH-PisethNeural",
    "sreymom": "km-KH-SreymomNeural",
}


def dub_voice_controls(
    key: str, voice: str, disabled: bool, overrides: str = "", swap_auto_gender: bool = False,
) -> tuple[str, bool]:
    if voice not in _AUTO_DUB_VOICES:
        st.caption("Single voice selected: this voice will be used for every cue. Speaker overrides are only available in auto or multi-voice mode.")
        return "", False
    if voice in _AUTO_DUB_VOICES:
        st.caption("Auto voices estimate speaker gender from source pitch. Check the result and swap the mapping if the voices sound reversed.")
    with st.popover("Voice overrides"):
        override_text = st.text_area(
            "Cue numbers and named voices", value=overrides, placeholder="1, 3-5 = Piseth\n2, 6 = Sreymom",
            key=f"{key}_overrides", disabled=disabled,
            help="Enter one assignment per line using cue numbers (e.g. 1, 3-5 = Piseth or 2, 6 = Sreymom). Gemini voice names and full Edge IDs also work.",
        )
        swap = st.toggle(
            "Swap male/female auto voices",
            value=swap_auto_gender,
            key=f"{key}_swap_auto_gender",
            disabled=disabled or voice not in _AUTO_DUB_VOICES,
            help="Use this when the automatic pitch detection assigns the male and female voices backwards.",
        )
        return override_text, swap


def parse_dub_voices(text: str, cue_count: int) -> dict[int, str]:
    overrides: dict[int, str] = {}
    for line in filter(str.strip, text.splitlines()):
        numbers, sep, voice = line.partition("=")
        voice = voice.strip()
        voice = _VOICE_ALIASES.get(voice.lower(), voice)
        if not sep or voice not in KHMER_VOICES or voice in _AUTO_DUB_VOICES:
            raise ValueError("Use a named voice for each line, such as 1, 3-5 = Piseth or 2, 6 = Sreymom.")
        for group in numbers.split(","):
            match = re.fullmatch(r"\s*([0-9]{1,8})(?:\s*-\s*([0-9]{1,8}))?\s*", group)
            if match is None:
                raise ValueError("Enter cue numbers or ranges, such as 1, 3-5.")
            start = int(match[1])
            end = int(match[2]) if match[2] else start
            if not 1 <= start <= end <= cue_count:
                raise ValueError("Voice override cue numbers must be in the current subtitle list.")
            for number in range(start, end + 1):
                if number in overrides:
                    raise ValueError(f"Cue {number} has more than one voice override.")
                overrides[number] = voice
    return overrides


def saved_dub_controls(job_key: str, cues: tuple[Subtitle, ...]) -> dict:
    stored = _dub_worker().saved_options(job_key)
    if stored is None:
        return {}
    old_cues = stored["subtitles"]
    timings = Counter((cue.start_ms, cue.end_ms) for cue in cues)
    current_numbers = {(cue.start_ms, cue.end_ms): number for number, cue in enumerate(cues, 1)}
    assignments: dict[str, list[int]] = {}
    for number, voice in stored["voice_overrides"].items():
        index = int(number) - 1
        if not 0 <= index < len(old_cues):
            continue
        cue = old_cues[index]
        timing = (cue["start_ms"], cue["end_ms"])
        if timings[timing] == 1:
            assignments.setdefault(voice, []).append(current_numbers[timing])
    return {
        "voice": stored["voice"], "keep_background": stored["keep_background_audio"],
        "background_volume": stored["background_volume"], "voice_volume": stored["voice_volume"],
        "overrides": "\n".join(f"{', '.join(map(str, sorted(numbers)))} = {voice}" for voice, numbers in assignments.items()),
        "swap_auto_gender": bool(stored.get("swap_auto_gender", False)),
    }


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
    job_key = safe_id
    widget_key = f"{key_prefix}_{safe_id}"
    output_path = OUTPUT_DIR / "dubbed" / f"{safe_id}.km.mp4"
    download_name = f"{Path(name).stem.removesuffix('.km')}.km.mp4"
    worker = _dub_worker()
    job = worker.get(job_key)
    running = job is not None and job.status in DUB_ACTIVE

    exp = st.expander(
        "Export Khmer-dubbed video (Speak Khmer MP4)",
        expanded=running or (job is not None and job.status in DUB_RESUMABLE),
        icon=":material/record_voice_over:",
        key=f"{widget_key}_expander",
        on_change="rerun",
    )
    if not exp.open:
        return

    with exp:
        st.caption("Generate Khmer voiceover from the translated subtitles and mix it into the video.")
        if running:
            _live_dub_progress(job_key)
        else:
            dub_progress(job_key, job, settings)
        if not cues:
            st.info("Translate or add Khmer subtitles before exporting a dubbed video.")
            return
        if video is None:
            st.info("Keep the uploaded movie selected (or attach a preview video in Subtitle Editor) to export a Khmer-dubbed MP4.")
            return

        options_key = f"{widget_key}_choices"
        if options_key not in st.session_state:
            st.session_state[options_key] = saved_dub_controls(job_key, cues)
        options = st.session_state[options_key]
        voice_col, mix_col = st.columns([1, 1], vertical_alignment="bottom")
        voice = voice_col.selectbox(
            "Khmer voice",
            list(KHMER_VOICES),
            index=list(KHMER_VOICES).index(options.get("voice", "auto")),
            format_func=KHMER_VOICES.__getitem__,
            key=f"{key_prefix}_dub_voice_{safe_id}",
            disabled=running,
        )
        audio_mode = mix_col.segmented_control(
            "Original movie audio",
            ["Keep low background", "Replace completely"],
            default="Keep low background" if options.get("keep_background", True) else "Replace completely",
            key=f"{key_prefix}_dub_mode_{safe_id}",
            disabled=running,
        )
        keep_background = audio_mode != "Replace completely"
        background_volume, voice_volume = dub_mix_controls(
            widget_key, keep_background, running, options.get("background_volume", 0.18), options.get("voice_volume", 1.0),
        )
        overrides_text, swap_auto_gender = dub_voice_controls(
            widget_key, voice, running, options.get("overrides", ""), options.get("swap_auto_gender", False),
        )
        st.session_state[options_key] = {
            "voice": voice, "keep_background": keep_background, "background_volume": background_volume,
            "voice_volume": voice_volume, "overrides": overrides_text, "swap_auto_gender": swap_auto_gender,
        }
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
                _, staged = stage_video_for_playback(video)
                video_name = video.name if hasattr(video, "name") else name
                worker.start(
                    job_key,
                    staged or video,
                    video_name,
                    cues,
                    output_path,
                    settings,
                    voice=voice,
                    keep_background_audio=keep_background,
                    background_volume=background_volume,
                    voice_volume=voice_volume,
                    crop=active_crop,
                    voice_overrides=parse_dub_voices(overrides_text, len(cues)),
                    swap_auto_gender=swap_auto_gender,
                )
                st.rerun()
            except (TTSError, FFmpegError, ValueError) as exc:
                st.error(str(exc))
            except (OSError, DatabaseError):
                st.error("Could not stage the video for dubbing. Check available disk space and folder permissions.")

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
            render_video_player(output_path)
            trimmed_result = video_trimmer(
                output_path,
                settings,
                key_prefix=f"{key_prefix}_dub_{safe_id}",
                target_path=output_path,
            )
            if trimmed_result is not None:
                st.success("Result video duration updated.")
                st.rerun()
            st.download_button(
                "Download Khmer-dubbed MP4",
                lazy_file_bytes(output_path),
                download_name,
                mime="video/mp4",
                icon=":material/download:",
                key=f"{key_prefix}_dub_download_{safe_id}",
                on_click="ignore",
                width="stretch",
            )

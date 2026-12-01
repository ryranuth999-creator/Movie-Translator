from __future__ import annotations

from hashlib import sha256
from pathlib import Path

import streamlit as st

from config.settings import OUTPUT_DIR, Settings
from frontend.components import lazy_file_bytes
from services.ffmpeg_service import FFmpegError, export_reel_video, render_reel_preview


REEL_SIZES = {
    "Facebook Reel · 9:16": (1080, 1920),
    "Square · 1:1": (1080, 1080),
    "Landscape · 16:9": (1920, 1080),
    "Classic · 4:3": (1440, 1080),
}
FIT_MODES = {
    "Fill screen · crop": "cover",
    "Show full video": "contain",
    "Blur sides": "blur",
}


def render_reel_export(project_id: str, project_name: str, sources: dict[str, Path], settings: Settings) -> dict:
    """A short, step-based interface for reframing and exporting a social video."""
    state_prefix = f"reel_studio_{project_id}"
    st.markdown("#### 1 · Choose a video")
    if not sources:
        st.info("Load a movie or create a dubbed video first.")
        return {"preview": None, "output": None, "ratio": None}

    source_name = st.selectbox("Video", list(sources), key=f"{state_prefix}_source")
    source = sources[source_name]
    st.caption("This changes the video framing. Create a Facebook post cover separately in the Thumbnail tab.")
    st.markdown("#### 2 · Choose the screen shape")
    ratio_name = st.segmented_control(
        "Output aspect ratio", list(REEL_SIZES),
        key=f"{state_prefix}_ratio", label_visibility="collapsed", default="Facebook Reel · 9:16",
    ) or "Facebook Reel · 9:16"
    width, height = REEL_SIZES[ratio_name]
    st.caption(f"Output size · {width} × {height}")
    mode_name = st.segmented_control(
        "How should the video fit?", list(FIT_MODES),
        key=f"{state_prefix}_fit", label_visibility="collapsed", default="Fill screen · crop",
        help="Fill crops the edges. Show full video adds borders. Blur sides keeps the full video over a blurred background.",
    ) or "Fill screen · crop"
    fit_mode = FIT_MODES[mode_name]
    position_x = position_y = 0.5
    background = "#000000"
    crop = (0.0, 0.0, 0.0, 0.0)
    with st.expander("Advanced framing", expanded=False):
        pos_x_col, pos_y_col = st.columns(2)
        position_x = pos_x_col.slider("Horizontal framing", 0.0, 1.0, 0.5, 0.01, key=f"{state_prefix}_x")
        position_y = pos_y_col.slider("Vertical framing", 0.0, 1.0, 0.5, 0.01, key=f"{state_prefix}_y")
        if fit_mode == "contain":
            background = st.color_picker("Border color", "#000000", key=f"{state_prefix}_bg")
        if st.toggle("Crop black borders inside the video", value=False, key=f"{state_prefix}_inner"):
            crop_cols = st.columns(4)
            crop = tuple(
                crop_cols[index].slider(label, 0.0, 40.0, 0.0, 0.5, key=f"{state_prefix}_crop_{index}")
                for index, label in enumerate(("Top %", "Bottom %", "Left %", "Right %"))
            )
    st.markdown("#### 3 · Preview, then export")
    duration = 1.0
    try:
        from core.audio_extractor import get_video_duration
        duration = max(0.05, get_video_duration(source, source.suffix.lower().lstrip("."), settings.ffmpeg_binary))
    except (FFmpegError, ValueError):
        pass
    preview_second = st.number_input(
        "Preview frame time (seconds)", min_value=0.0, max_value=max(0.0, duration - 0.01),
        value=min(1.0, max(0.0, duration - 0.01)), step=1.0, key=f"{state_prefix}_time",
    )
    signature_text = repr((str(source.resolve()), source.stat().st_mtime_ns, width, height, fit_mode, position_x, position_y, background, crop, preview_second))
    signature = sha256(signature_text.encode()).hexdigest()[:12]
    folder = OUTPUT_DIR / "reels" / project_id
    preview_path = folder / f"preview-{signature}.jpg"
    output_path = folder / f"{Path(project_name).stem}.reel-{width}x{height}-{signature}.mp4"
    preview_cols = st.columns([1, 1.2])
    if preview_cols[0].button("Preview frame", key=f"{state_prefix}_preview"):
        with st.spinner("Preparing preview…"):
            try:
                render_reel_preview(
                    source, preview_path, width=width, height=height, fit_mode=fit_mode,
                    position_x=position_x, position_y=position_y, background_color=background,
                    crop=crop, timestamp_seconds=preview_second, binary=settings.ffmpeg_binary,
                )
                st.session_state[f"{state_prefix}_preview_ready"] = signature
            except (FFmpegError, OSError, ValueError) as exc:
                st.error(str(exc))
    if st.session_state.get(f"{state_prefix}_preview_ready") == signature and preview_path.is_file():
        st.image(str(preview_path), caption=f"Preview · {width} × {height}", use_container_width=True)
    if preview_cols[1].button("Create Reel MP4", type="primary", key=f"{state_prefix}_export", disabled=st.session_state.get(f"{state_prefix}_preview_ready") != signature):
        with st.spinner("Rendering a separate Reel MP4 with one CPU thread…"):
            try:
                export_reel_video(
                    source, output_path, width=width, height=height, fit_mode=fit_mode,
                    position_x=position_x, position_y=position_y, background_color=background,
                    crop=crop, binary=settings.ffmpeg_binary,
                )
                st.session_state[f"{state_prefix}_output_ready"] = signature
                st.success("Reel video created. The source file is unchanged.")
            except (FFmpegError, OSError, ValueError) as exc:
                st.error(str(exc))
    if st.session_state.get(f"{state_prefix}_output_ready") == signature and output_path.is_file():
        st.download_button(
            "Download Reel MP4", lazy_file_bytes(output_path), output_path.name,
            mime="video/mp4", key=f"{state_prefix}_download", on_click="ignore",
        )
    return {
        "preview": preview_path if st.session_state.get(f"{state_prefix}_preview_ready") == signature else None,
        "output": output_path if st.session_state.get(f"{state_prefix}_output_ready") == signature else None,
        "ratio": f"{width} × {height}",
    }

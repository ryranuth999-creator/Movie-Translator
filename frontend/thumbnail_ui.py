from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import zipfile

from PIL import Image
import streamlit as st
import streamlit.components.v1 as components

from config.settings import OUTPUT_DIR, Settings
from core.subtitle_generator import generate_srt
from core.thumbnail_editor import (
    GRADIENTS,
    PLATFORM_PRESETS,
    add_safe_area_guides,
    available_khmer_fonts,
    capture_video_frame,
    default_design,
    load_project_design,
    load_templates,
    project_thumbnail_dir,
    remove_project_image,
    render_thumbnail,
    save_project_design,
    save_template,
    save_uploaded_image,
    suggest_video_frames,
    make_shifted_srt,
)
from models.subtitle_model import Subtitle
from services.ffmpeg_service import FFmpegError, extract_video_frame, prepend_thumbnail_intro
from utils.validators import VIDEO_FORMATS
from frontend.components import _ensure_browser_playable_path, lazy_file_bytes, stage_video_for_playback


_CAPTURE_COMPONENT = components.declare_component(
    "thumbnail_frame_capture",
    path=str(Path(__file__).with_name("thumbnail_capture")),
)


@st.dialog("Thumbnail preview", width="large")
def _show_fullscreen_preview(image_path: str) -> None:
    st.image(image_path, use_container_width=True)


def _apply_saved_template(project_id: str, select_key: str, design_key: str) -> None:
    name = st.session_state.get(select_key)
    template = load_templates().get(name, {})
    design = {**default_design(), **template, "source_image": "", "logo_path": ""}
    prefix = f"thumb_{project_id}_"
    for field, value in design.items():
        if field not in ("source_image", "logo_path", "source_mode", "frame_time"):
            st.session_state[f"{prefix}{field}"] = value
    st.session_state[design_key] = design


def _reset_design(project_id: str, state_key: str, prefix: str, *, remove_assets: bool = False) -> None:
    design = default_design()
    if remove_assets:
        for kind in ("source", "logo"):
            remove_project_image(project_id, kind)
        folder = project_thumbnail_dir(project_id)
        for path in folder.glob("*"):
            if path.is_file() and not path.is_symlink() and path.name != "templates.json":
                path.unlink(missing_ok=True)
        st.session_state[f"{prefix}source_upload_version"] = st.session_state.get(f"{prefix}source_upload_version", 0) + 1
        st.session_state[f"{prefix}logo_upload_version"] = st.session_state.get(f"{prefix}logo_upload_version", 0) + 1
        st.session_state.pop(f"{prefix}source_upload_digest", None)
        st.session_state.pop(f"{prefix}logo_upload_digest", None)
        (folder / "design.json").unlink(missing_ok=True)
    else:
        previous = st.session_state.get(state_key, {})
        design["source_image"] = previous.get("source_image", "")
        design["logo_path"] = previous.get("logo_path", "")
        design["source_mode"] = previous.get("source_mode", "Capture video frame")
        design["frame_time"] = previous.get("frame_time", 0.0)
    for field, value in design.items():
        st.session_state[f"{prefix}{field}"] = value
    st.session_state[state_key] = design


def _safe_asset(project_id: str, relative: str) -> Path | None:
    if not relative:
        return None
    folder = project_thumbnail_dir(project_id).resolve()
    candidate = (folder / relative).resolve()
    try:
        candidate.relative_to(folder)
    except ValueError:
        return None
    return candidate if candidate.is_file() and not candidate.is_symlink() else None


def _video_source_options(original: Path | None, dubbed: Path | None) -> dict[str, Path]:
    options: dict[str, Path] = {}
    if original is not None and original.is_file():
        options["Original video"] = original
    if dubbed is not None and dubbed.is_file():
        options["Khmer-dubbed video"] = dubbed
    return options


def _thumbnail_video_component(video: Path, project_id: str, timestamp: float) -> float | None:
    source, local_path = stage_video_for_playback(video)
    if local_path is not None and local_path.is_file():
        playable = _ensure_browser_playable_path(local_path)
        source, _ = stage_video_for_playback(playable)
    if not isinstance(source, str):
        return None
    suffix = video.suffix.lower().lstrip(".")
    if suffix not in VIDEO_FORMATS:
        return None
    value = _CAPTURE_COMPONENT(
        video_url=source,
        default_value=float(timestamp),
        key=f"thumb_capture_player_{project_id}_{sha256(str(video).encode()).hexdigest()[:8]}",
    )
    try:
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def render_thumbnail_editor(
    project_id: str,
    project_name: str,
    original_video: Path | None,
    dubbed_video: Path | None,
    subtitles: tuple[Subtitle, ...],
    settings: Settings,
) -> tuple[Path | None, dict]:
    """Render the Thumbnail workspace and return its live preview path and current design."""
    state_key = f"thumbnail_design_{project_id}"
    if state_key not in st.session_state:
        st.session_state[state_key] = load_project_design(project_id)
    design = dict(st.session_state[state_key])
    folder = project_thumbnail_dir(project_id)
    prefix = f"thumb_{project_id}_"
    image_path = _safe_asset(project_id, str(design.get("source_image", "")))
    logo_path = _safe_asset(project_id, str(design.get("logo_path", "")))

    st.html('<div class="studio-section-title">Cover image · Select or create your video cover</div>')
    cover_tab, design_tab, export_tab = st.tabs(["1 · Cover source", "2 · Design & branding", "3 · Export"])
    with cover_tab:
        source_mode = st.radio(
            "Cover source",
            ["Upload custom image", "Capture video frame", "Automatic frame suggestions"],
            index=["Upload custom image", "Capture video frame", "Automatic frame suggestions"].index(
                design.get("source_mode", "Capture video frame")
                if design.get("source_mode") in ("Upload custom image", "Capture video frame", "Automatic frame suggestions")
                else "Capture video frame"
            ),
            key=f"{prefix}source_mode",
            horizontal=True,
        )
        design["source_mode"] = source_mode
        video_options = _video_source_options(original_video, dubbed_video)

        if source_mode == "Upload custom image":
            upload_version_key = f"{prefix}source_upload_version"
            upload_key = f"{prefix}source_upload_{st.session_state.get(upload_version_key, 0)}"
            uploaded = st.file_uploader(
                "Upload cover image · JPG, JPEG, PNG, or WEBP (maximum 20 MB)",
                type=["jpg", "jpeg", "png", "webp"],
                key=upload_key,
                help="Drag an image here or browse. Images are stored only in this local project workspace.",
            )
            if uploaded is not None:
                upload_digest = sha256(uploaded.getvalue()).hexdigest()
                digest_key = f"{prefix}source_upload_digest"
                if st.session_state.get(digest_key) != upload_digest:
                    try:
                        image_path = save_uploaded_image(project_id, uploaded.name, uploaded.getvalue(), kind="source")
                        design["source_image"] = image_path.relative_to(folder).as_posix()
                        st.session_state[digest_key] = upload_digest
                        st.success(f"Image loaded · {image_path.name}")
                    except ValueError as exc:
                        st.error(str(exc))
            if image_path is not None and st.button("Remove uploaded image", key=f"{prefix}remove_source_upload"):
                remove_project_image(project_id, "source")
                design["source_image"] = ""
                st.session_state[upload_version_key] = st.session_state.get(upload_version_key, 0) + 1
                st.session_state.pop(f"{prefix}source_upload_digest", None)
                st.session_state[state_key] = design
                st.rerun()
        elif source_mode == "Capture video frame":
            if not video_options:
                st.info("Import a video or load a translated project to capture a frame.")
            else:
                selected_label = st.selectbox(
                    "Frame source",
                    list(video_options),
                    index=0,
                    key=f"{prefix}capture_source",
                )
                source_video = video_options[selected_label]
                captured_time = _thumbnail_video_component(source_video, project_id, float(design.get("frame_time", 0.0)))
                time_key = f"{prefix}frame_time"
                if captured_time is not None:
                    st.session_state[time_key] = captured_time
                    design["frame_time"] = captured_time
                duration = None
                try:
                    from core.audio_extractor import get_video_duration
                    duration = get_video_duration(source_video, source_video.suffix.lower().lstrip("."), settings.ffmpeg_binary)
                except (FFmpegError, ValueError):
                    pass
                time_seconds = st.number_input(
                    "Frame timestamp (seconds)",
                    min_value=0.0,
                    max_value=max(0.0, float(duration or 1.0) - 0.01),
                    value=min(float(design.get("frame_time", 0.0)), max(0.0, float(duration or 1.0) - 0.01)),
                    step=0.5,
                    key=time_key,
                )
                design["frame_time"] = time_seconds
                if st.button("Capture frame at selected time", type="primary", key=f"{prefix}capture_frame"):
                    try:
                        image_path = capture_video_frame(source_video, project_id, time_seconds, binary=settings.ffmpeg_binary)
                        design["source_image"] = image_path.relative_to(folder).as_posix()
                        st.success(f"Captured frame at {time_seconds:.2f} seconds.")
                    except (FFmpegError, ValueError) as exc:
                        st.error(str(exc))
        else:
            if not video_options:
                st.info("Import a video or load a translated project to create frame suggestions.")
            else:
                selected_label = st.selectbox("Suggestion source", list(video_options), key=f"{prefix}suggest_source")
                source_video = video_options[selected_label]
                suggestions_key = f"{prefix}suggestions"
                if st.button("Generate five frame suggestions", type="primary", key=f"{prefix}generate_suggestions"):
                    with st.spinner("Checking frames across the video…"):
                        try:
                            st.session_state[suggestions_key] = suggest_video_frames(
                                source_video, project_id, binary=settings.ffmpeg_binary,
                            )
                        except (FFmpegError, ValueError) as exc:
                            st.error(str(exc))
                suggestions = st.session_state.get(suggestions_key, [])
                if suggestions:
                    suggestion_cols = st.columns(min(5, len(suggestions)))
                    for col, suggestion in zip(suggestion_cols, suggestions):
                        col.image(str(suggestion["path"]), use_container_width=True)
                        col.caption(f"{suggestion['seconds']:.1f}s")
                    selected_frame = st.selectbox(
                        "Preferred frame",
                        list(range(len(suggestions))),
                        format_func=lambda index: f"{index + 1} · {suggestions[index]['seconds']:.1f}s",
                        key=f"{prefix}selected_suggestion",
                    )
                    st.caption("Black frames are skipped when brighter alternatives are available.")
                    if st.button("Use selected frame", key=f"{prefix}use_suggestion"):
                        suggestion_path = Path(suggestions[selected_frame]["path"])
                        design["source_image"] = suggestion_path.relative_to(folder).as_posix()
                        design["frame_time"] = float(suggestions[selected_frame]["seconds"])
                        image_path = suggestion_path

    with design_tab:
        st.divider()
        design_col, branding_col = st.columns(2)
        with design_col:
            st.subheader("Cover aspect ratio and layout", anchor=False)
            preset = st.selectbox(
                "Cover ratio / platform preset",
                list(PLATFORM_PRESETS),
                index=list(PLATFORM_PRESETS).index(design.get("preset", "Facebook Reels")),
                key=f"{prefix}preset",
            )
            design["preset"] = preset
            if preset == "Custom resolution":
                custom_cols = st.columns(2)
                design["width"] = custom_cols[0].number_input("Width", 64, 4096, int(design.get("width", 1080)), 16, key=f"{prefix}width")
                design["height"] = custom_cols[1].number_input("Height", 64, 4096, int(design.get("height", 1920)), 16, key=f"{prefix}height")
            else:
                design["width"], design["height"] = PLATFORM_PRESETS[preset]
                st.caption(f"Output size · {design['width']} × {design['height']}")
            design["fit"] = st.selectbox(
                "Image fit", ["cover", "contain", "crop"], index=["cover", "contain", "crop"].index(design.get("fit", "cover")),
                key=f"{prefix}fit",
            )
            design["brightness"] = st.slider("Background brightness", 0.1, 1.5, float(design.get("brightness", 0.72)), 0.05, key=f"{prefix}brightness")
            design["background_gradient"] = st.selectbox(
                "Background gradient", list(GRADIENTS), index=list(GRADIENTS).index(design.get("background_gradient", "Dark")),
                key=f"{prefix}gradient",
            )
            design["image_x"] = st.slider("Image horizontal crop", 0.0, 1.0, float(design.get("image_x", 0.5)), 0.01, key=f"{prefix}image_x")
            design["image_y"] = st.slider("Image vertical crop", 0.0, 1.0, float(design.get("image_y", 0.5)), 0.01, key=f"{prefix}image_y")
            st.subheader("Text", anchor=False)
            design["title"] = st.text_input("Movie title (Khmer or English)", value=str(design.get("title", "")), key=f"{prefix}title")
            design["episode"] = st.text_input("Episode label", value=str(design.get("episode", "ភាគទី ១")), key=f"{prefix}episode")
            design["subtitle"] = st.text_input("Additional subtitle", value=str(design.get("subtitle", "")), key=f"{prefix}subtitle")
            font_choices = available_khmer_fonts()
            family = design.get("font_family", font_choices[0])
            if family not in font_choices:
                family = font_choices[0]
            design["font_family"] = st.selectbox("Khmer font", font_choices, index=font_choices.index(family), key=f"{prefix}font_family")
            title_size_col, episode_size_col, sub_size_col = st.columns(3)
            design["title_size"] = title_size_col.slider("Title size", 24, 180, int(design.get("title_size", 92)), 2, key=f"{prefix}title_size")
            design["episode_size"] = episode_size_col.slider("Episode size", 16, 120, int(design.get("episode_size", 54)), 2, key=f"{prefix}episode_size")
            design["subtitle_size"] = sub_size_col.slider("Subtitle size", 16, 120, int(design.get("subtitle_size", 44)), 2, key=f"{prefix}subtitle_size")
            design["alignment"] = st.selectbox("Text alignment", ["left", "center", "right"], index=["left", "center", "right"].index(design.get("alignment", "center")), key=f"{prefix}alignment")
            text_x_col, text_y_col = st.columns(2)
            design["text_x"] = text_x_col.slider("Text X position", 0.05, 0.95, float(design.get("text_x", 0.5)), 0.01, key=f"{prefix}text_x")
            design["text_y"] = text_y_col.slider("Text Y position", 0.05, 0.95, float(design.get("text_y", 0.62)), 0.01, key=f"{prefix}text_y")
            color_cols = st.columns(3)
            design["title_color"] = color_cols[0].color_picker("Title color", str(design.get("title_color", "#FFD166")), key=f"{prefix}title_color")
            design["episode_color"] = color_cols[1].color_picker("Episode color", str(design.get("episode_color", "#FFFFFF")), key=f"{prefix}episode_color")
            design["subtitle_color"] = color_cols[2].color_picker("Subtitle color", str(design.get("subtitle_color", "#FFFFFF")), key=f"{prefix}subtitle_color")
            design["outline_color"] = st.color_picker("Text outline", str(design.get("outline_color", "#050505")), key=f"{prefix}outline_color")
            design["outline_width"] = st.slider("Outline width", 0, 12, int(design.get("outline_width", 4)), key=f"{prefix}outline_width")
            design["shadow"] = st.toggle("Text shadow", value=bool(design.get("shadow", True)), key=f"{prefix}shadow")
            design["safe_area"] = st.toggle("Show platform safe-area guides in preview", value=bool(design.get("safe_area", True)), key=f"{prefix}safe_area")

        with branding_col:
            st.subheader("Branding", anchor=False)
            design["page_name"] = st.text_input("Page name", value=str(design.get("page_name", "ពិភពរឿង AI")), key=f"{prefix}page_name")
            logo_upload_key = f"{prefix}logo_upload_{st.session_state.get(f'{prefix}logo_upload_version', 0)}"
            logo_upload = st.file_uploader(
                "Optional page logo (PNG recommended)", type=["png", "jpg", "jpeg", "webp"], key=logo_upload_key,
            )
            if logo_upload is not None:
                digest = sha256(logo_upload.getvalue()).hexdigest()
                digest_key = f"{prefix}logo_upload_digest"
                if st.session_state.get(digest_key) != digest:
                    try:
                        logo_path = save_uploaded_image(project_id, logo_upload.name, logo_upload.getvalue(), kind="logo")
                        design["logo_path"] = logo_path.relative_to(folder).as_posix()
                        st.session_state[digest_key] = digest
                    except ValueError as exc:
                        st.error(str(exc))
            if logo_path is not None:
                logo_cols = st.columns(2)
                design["logo_size"] = logo_cols[0].slider("Logo size", 5, 40, int(design.get("logo_size", 18)), key=f"{prefix}logo_size")
                design["logo_opacity"] = logo_cols[1].slider("Logo opacity", 10, 100, int(design.get("logo_opacity", 90)), key=f"{prefix}logo_opacity")
                logo_x_col, logo_y_col = st.columns(2)
                design["logo_x"] = logo_x_col.slider("Logo X position", 0.0, 1.0, float(design.get("logo_x", 0.76)), 0.01, key=f"{prefix}logo_x")
                design["logo_y"] = logo_y_col.slider("Logo Y position", 0.0, 1.0, float(design.get("logo_y", 0.05)), 0.01, key=f"{prefix}logo_y")
                if st.button("Remove page logo", key=f"{prefix}remove_logo"):
                    remove_project_image(project_id, "logo")
                    design["logo_path"] = ""
                    st.session_state[f"{prefix}logo_upload_version"] = st.session_state.get(f"{prefix}logo_upload_version", 0) + 1
                    st.session_state.pop(f"{prefix}logo_upload_digest", None)
                    st.session_state[state_key] = design
                    st.rerun()

        st.subheader("Branding templates", anchor=False)
        templates = load_templates()
        template_cols = st.columns([2, 1, 1])
        template_name = template_cols[0].selectbox("Saved template", list(templates), key=f"{prefix}template_select")
        template_cols[1].button(
            "Load template",
            key=f"{prefix}template_load",
            on_click=_apply_saved_template,
            args=(project_id, f"{prefix}template_select", state_key),
        )
        new_template_name = template_cols[2].text_input("Save as", placeholder="My page style", key=f"{prefix}template_name")
        if st.button("Save reusable branding template", key=f"{prefix}template_save"):
            try:
                save_template(new_template_name, design)
                st.success("Branding template saved.")
            except ValueError as exc:
                st.error(str(exc))

    with export_tab:
        st.divider()
        st.subheader("Save and export", anchor=False)
        design["output_format"] = st.selectbox("Thumbnail format", ["JPG", "PNG"], index=["JPG", "PNG"].index(design.get("output_format", "JPG")), key=f"{prefix}output_format")
        export_mode = st.radio(
            "Video export option",
            ["Separate thumbnail (default)", "Add thumbnail intro", "Video + thumbnail ZIP"],
            key=f"{prefix}export_mode",
            horizontal=False,
        )
        intro_duration = 1.0
        if export_mode == "Add thumbnail intro":
            intro_duration = st.slider("Silent thumbnail intro duration (seconds)", 0.5, 3.0, 1.0, 0.1, key=f"{prefix}intro_duration")
        design_key = state_key
        st.session_state[design_key] = design
        action_cols = st.columns(2)
        save_clicked = action_cols[0].button("Save design settings", key=f"{prefix}save_design")
        apply_clicked = action_cols[1].button("Apply thumbnail to project", type="primary", key=f"{prefix}apply_thumbnail")
        if save_clicked:
            try:
                save_project_design(project_id, design)
                st.success("Thumbnail settings saved for this project.")
            except (OSError, ValueError) as exc:
                st.error(f"Could not save thumbnail settings: {exc}")

        extension = "jpg" if design["output_format"] == "JPG" else "png"
        exported_thumbnail = folder / f"thumbnail.{extension}"
        preview_path = folder / "preview.png"
        try:
            preview_design = {**design, "output_format": "PNG"}
            preview = render_thumbnail(image_path, preview_design, preview_path)
        except (OSError, ValueError) as exc:
            st.error(str(exc))
            preview = None
            preview_path = None

        if preview is not None:
            try:
                render_thumbnail(image_path, design, exported_thumbnail)
            except (OSError, ValueError) as exc:
                st.error(f"Could not export the current preview: {exc}")

        if apply_clicked and preview is not None:
            try:
                save_project_design(project_id, design)
                st.success("Thumbnail design and project cover saved.")
            except (OSError, ValueError) as exc:
                st.error(f"Could not save the thumbnail design: {exc}")

        if preview is not None and exported_thumbnail.is_file():
            download_cols = st.columns(2)
            download_cols[0].download_button(
                "Download thumbnail",
                data=exported_thumbnail.read_bytes(),
                file_name=f"{Path(project_name).stem}.thumbnail.{extension}",
                mime="image/jpeg" if extension == "jpg" else "image/png",
                key=f"{prefix}download_thumbnail",
                on_click="ignore",
            )
            if dubbed_video is not None and dubbed_video.is_file():
                download_cols[1].download_button(
                    "Download dubbed MP4",
                    data=lazy_file_bytes(dubbed_video),
                    file_name=f"{Path(project_name).stem}.km.mp4",
                    mime="video/mp4",
                    key=f"{prefix}download_dubbed",
                    on_click="ignore",
                )

        intro_preview_path: Path | None = None
        if preview is not None and export_mode == "Add thumbnail intro":
            intro_tag = f"{intro_duration:.1f}s"
            intro_path = folder / f"{Path(project_name).stem}.thumbnail-intro-{intro_tag}.mp4"
            if st.button("Create separate intro MP4", type="primary", key=f"{prefix}create_intro", disabled=not exported_thumbnail.is_file() or dubbed_video is None):
                if dubbed_video is None or not dubbed_video.is_file():
                    st.error("Create an AI-dubbed MP4 first.")
                else:
                    with st.spinner("Creating a new video with a silent thumbnail intro… This may take a while."):
                        try:
                            prepend_thumbnail_intro(
                                dubbed_video, exported_thumbnail, intro_path, intro_duration, binary=settings.ffmpeg_binary,
                            )
                            st.success("Intro video created. The original dubbed MP4 is unchanged.")
                        except (FFmpegError, OSError, ValueError) as exc:
                            st.error(str(exc))
            if intro_path.is_file():
                intro_preview_path = intro_path
                st.download_button(
                    "Download intro MP4",
                    data=lazy_file_bytes(intro_path),
                    file_name=f"{Path(project_name).stem}.thumbnail-intro-{intro_tag}.mp4",
                    mime="video/mp4",
                    key=f"{prefix}download_intro",
                    on_click="ignore",
                )
                if subtitles:
                    shifted_srt = make_shifted_srt(generate_srt(subtitles), intro_duration)
                    st.download_button(
                        "Download SRT with shifted times",
                        data=shifted_srt.encode("utf-8-sig"),
                        file_name=f"{Path(project_name).stem}.km.intro.srt",
                        mime="application/x-subrip",
                        key=f"{prefix}download_shifted_srt",
                        on_click="ignore",
                    )

        if preview is not None and export_mode == "Video + thumbnail ZIP":
            package_path = folder / "thumbnail-package.zip"
            if st.button("Create video + thumbnail ZIP", type="primary", key=f"{prefix}create_zip", disabled=not exported_thumbnail.is_file() or dubbed_video is None):
                if dubbed_video is None or not dubbed_video.is_file():
                    st.error("Create an AI-dubbed MP4 first.")
                else:
                    try:
                        zip_thumbnail = folder / "zip-thumbnail.jpg"
                        render_thumbnail(image_path, {**design, "output_format": "JPG"}, zip_thumbnail)
                        with zipfile.ZipFile(package_path, "w", compression=zipfile.ZIP_STORED) as bundle:
                            bundle.write(dubbed_video, "movie.mp4")
                            bundle.write(zip_thumbnail, "thumbnail.jpg")
                            if subtitles:
                                bundle.writestr("subtitles_km.srt", generate_srt(subtitles).encode("utf-8-sig"))
                        st.success("ZIP package created.")
                    except OSError as exc:
                        st.error(f"Could not create the ZIP package: {exc}")
            if package_path.is_file():
                st.download_button(
                    "Download ZIP package",
                    data=lazy_file_bytes(package_path),
                    file_name=f"{Path(project_name).stem}.thumbnail-package.zip",
                    mime="application/zip",
                    key=f"{prefix}download_zip",
                    on_click="ignore",
                )

        reset_cols = st.columns(2)
        reset_cols[0].button(
            "Reset design",
            key=f"{prefix}reset_design",
            on_click=_reset_design,
            args=(project_id, state_key, prefix),
        )
        reset_cols[1].button(
            "Remove thumbnail",
            key=f"{prefix}remove_thumbnail",
            on_click=_reset_design,
            args=(project_id, state_key, prefix),
            kwargs={"remove_assets": True},
        )

    st.session_state[state_key] = design
    preview_display = add_safe_area_guides(preview) if preview is not None and design.get("safe_area") else preview
    return preview_path, {
        **design,
        "_preview": preview_display,
        "_source_path": image_path,
        "_intro_video_path": str(intro_preview_path) if intro_preview_path is not None else "",
    }


def show_thumbnail_fullscreen(preview_path: Path | None) -> None:
    if preview_path is not None and preview_path.is_file():
        _show_fullscreen_preview(str(preview_path))


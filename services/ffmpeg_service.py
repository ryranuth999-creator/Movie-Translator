import logging
import re
import shutil
import subprocess
import wave
from collections.abc import Callable, Sequence
from math import isfinite
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryFile
from typing import BinaryIO


logger = logging.getLogger(__name__)
_DURATION = re.compile(rb"^\s*Duration:\s*(\d+):(\d{2}):(\d{2}\.\d+),", re.MULTILINE)
_PROGRESS_TIME = re.compile(rb"^out_time_us=(\d+)[\r]?$", re.MULTILINE)


class FFmpegError(RuntimeError):
    """FFmpeg could not inspect the movie or produce usable audio."""


def resolve_ffmpeg(binary: str | None = None) -> str:
    executable = shutil.which(binary or "ffmpeg")
    if executable:
        return executable
    if binary:
        raise FFmpegError("FFMPEG_BINARY does not point to an executable.")

    try:
        from imageio_ffmpeg import get_ffmpeg_exe

        return get_ffmpeg_exe()
    except (ImportError, RuntimeError) as exc:
        raise FFmpegError("Install FFmpeg or set FFMPEG_BINARY in .env.") from exc


def probe_duration(
    source: Path, input_format: str, binary: str | None = None, *, timeout: float | None = None
) -> float:
    """Check for movie and audio streams and return the movie duration in seconds."""
    command = [resolve_ffmpeg(binary), "-hide_banner", "-nostdin", "-nostats"]
    stream_copy = [*_input_args(source, input_format), "-map", "0:V:0", "-map", "0:a:0", "-c", "copy"]
    diagnostics = _run_ffmpeg(
        [*command, "-loglevel", "info", *stream_copy, "-t", "0", "-f", "null", "-"],
        action="inspect the video", timeout=timeout, read_header=True,
    )
    match = _DURATION.search(diagnostics)
    if match:
        hours, minutes, seconds = match.groups()
        duration = int(hours) * 3600 + int(minutes) * 60 + float(seconds)
        if duration > 0:
            return duration

    # Some Matroska files made with a non-seekable output omit the duration.
    # Stream-copy their packets to the null muxer to read the timeline without decoding frames.
    with TemporaryFile() as progress:
        _run_ffmpeg(
            [*command, "-loglevel", "error", "-xerror", "-progress", "pipe:1",
             *stream_copy, "-f", "null", "-"],
            action="read the video duration", timeout=timeout, stdout=progress,
        )
        timestamps = _PROGRESS_TIME.findall(_read_tail(progress))
        if timestamps and int(timestamps[-1]) > 0:
            return int(timestamps[-1]) / 1_000_000
    raise FFmpegError("FFmpeg could not determine a positive video duration.")


def extract_wav(
    source: Path, target: Path, input_format: str, binary: str | None = None,
    *, timeout: float | None = None,
) -> None:
    """Decode the first audio track directly to a mono 16 kHz PCM WAV on disk."""
    executable = resolve_ffmpeg(binary)
    try:
        with NamedTemporaryFile(dir=target.parent, suffix=".wav", delete=False) as handle:
            scratch = Path(handle.name)
        try:
            _run_ffmpeg(
                [executable, "-hide_banner", "-loglevel", "error", "-nostdin", "-nostats", "-xerror", "-y",
                 *_input_args(source, input_format), "-map", "0:V:0", "-map", "0:a:0", "-vn",
                 "-af", "aresample=async=1:first_pts=0", "-ar", "16000", "-ac", "1",
                 "-c:a", "pcm_s16le", "-f", "wav", str(scratch.resolve())],
                action="extract the audio", timeout=timeout,
            )
            with wave.open(str(scratch), "rb") as audio:
                if not audio.getnframes():
                    raise FFmpegError("The video has an empty audio track.")
                if (audio.getnchannels(), audio.getframerate(), audio.getsampwidth()) != (1, 16000, 2):
                    raise FFmpegError("FFmpeg produced audio in an unexpected WAV format.")
            scratch.replace(target)
        finally:
            scratch.unlink(missing_ok=True)
    except (OSError, EOFError, wave.Error) as exc:
        raise FFmpegError("FFmpeg could not read or write the WAV file.") from exc


def _atempo_chain(tempo: float) -> list[str]:
    """Build chained FFmpeg atempo filters (each within [0.5, 2.0]) for any speed factor in [0.5, 4.0]."""
    remaining = max(0.5, min(4.0, float(tempo)))
    filters: list[str] = []
    while remaining > 2.0:
        filters.append("atempo=2.0000")
        remaining /= 2.0
    while remaining < 0.5:
        filters.append("atempo=0.5000")
        remaining /= 0.5
    if abs(remaining - 1.0) > 0.005:
        filters.append(f"atempo={remaining:.4f}")
    return filters


def normalize_audio_wav(
    source: Path,
    target: Path,
    *,
    sample_rate: int = 24_000,
    tempo: float = 1.0,
    binary: str | None = None,
    timeout: float | None = None,
) -> None:
    """Convert an audio file to mono 16-bit PCM WAV, optionally adjusting playback speed."""
    executable = resolve_ffmpeg(binary)
    filters = _atempo_chain(tempo)
    filters.append(f"aresample={sample_rate}")
    try:
        with NamedTemporaryFile(dir=target.parent, suffix=".wav", delete=False) as handle:
            scratch = Path(handle.name)
        try:
            _run_ffmpeg(
                [executable, "-hide_banner", "-loglevel", "error", "-nostdin", "-nostats", "-xerror", "-y",
                 "-i", str(source.resolve()), "-vn",
                 "-af", ",".join(filters), "-ar", str(sample_rate), "-ac", "1",
                 "-c:a", "pcm_s16le", "-f", "wav", str(scratch.resolve())],
                action="normalize the dubbed audio", timeout=timeout,
            )
            scratch.replace(target)
        finally:
            scratch.unlink(missing_ok=True)
    except OSError as exc:
        raise FFmpegError("FFmpeg could not write the normalized WAV file.") from exc


def build_crop_filter(
    top_pct: float = 0.0,
    bottom_pct: float = 0.0,
    left_pct: float = 0.0,
    right_pct: float = 0.0,
) -> str | None:
    """Build an FFmpeg crop filter using edge percentages (0-45%) with even pixel dimensions."""
    top, bottom, left, right = float(top_pct), float(bottom_pct), float(left_pct), float(right_pct)
    if min(top, bottom, left, right) < 0:
        raise ValueError("Crop percentages cannot be negative.")
    if top + bottom >= 90 or left + right >= 90:
        raise ValueError("Crop percentages are too large; keep at least 10% of the video frame.")
    if top == 0 and bottom == 0 and left == 0 and right == 0:
        return None
    w_frac = (100.0 - left - right) / 100.0
    h_frac = (100.0 - top - bottom) / 100.0
    x_frac = left / 100.0
    y_frac = top / 100.0
    return (
        f"crop=max(2\\,trunc(iw*{w_frac:.6f}/2)*2):"
        f"max(2\\,trunc(ih*{h_frac:.6f}/2)*2):"
        f"trunc(iw*{x_frac:.6f}/2)*2:"
        f"trunc(ih*{y_frac:.6f}/2)*2"
    )


def trim_video(
    source: Path,
    target: Path,
    *,
    start_seconds: float = 0.0,
    end_seconds: float | None = None,
    binary: str | None = None,
    timeout: float | None = None,
) -> None:
    """Trim a video to [start_seconds, end_seconds] and write a frame-accurate MP4 atomically."""
    start = float(start_seconds)
    if start < 0:
        raise ValueError("Start time cannot be negative.")
    duration: float | None = None
    if end_seconds is not None:
        end = float(end_seconds)
        if end <= start:
            raise ValueError("End time must be later than start time.")
        duration = end - start

    executable = resolve_ffmpeg(binary)
    target.parent.mkdir(parents=True, exist_ok=True)
    command = [
        executable, "-hide_banner", "-loglevel", "error", "-nostdin", "-nostats", "-xerror", "-y",
        "-ss", f"{start:.3f}",
        "-i", str(source.resolve()),
    ]
    if duration is not None:
        command.extend(["-t", f"{duration:.3f}"])
    command.extend([
        "-map", "0:V:0", "-map", "0:a:0?",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "22", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k",
        "-movflags", "+faststart", "-f", "mp4",
    ])
    try:
        with NamedTemporaryFile(dir=target.parent, suffix=".mp4", delete=False) as handle:
            scratch = Path(handle.name)
        try:
            _run_ffmpeg([*command, str(scratch.resolve())], action="trim the video", timeout=timeout)
            scratch.replace(target)
        finally:
            scratch.unlink(missing_ok=True)
    except OSError as exc:
        raise FFmpegError("FFmpeg could not write the trimmed video file.") from exc


def _probe_video_geometry(source: Path) -> tuple[int, int, float, bool]:
    """Return (even_width, even_height, fps, has_audio) for a video file."""
    width, height, fps, has_audio = 1280, 720, 30.0, False
    try:
        import av

        with av.open(str(source)) as container:
            if container.streams.video:
                stream = container.streams.video[0]
                ctx = stream.codec_context
                if ctx.width and ctx.height:
                    width = max(2, (int(ctx.width) // 2) * 2)
                    height = max(2, (int(ctx.height) // 2) * 2)
                rate = stream.average_rate or stream.base_rate
                if rate is not None:
                    val = float(rate)
                    if isfinite(val) and 5.0 <= val <= 120.0:
                        fps = val
            has_audio = bool(container.streams.audio)
    except Exception:
        pass
    return width, height, fps, has_audio


def add_video_cover(
    source: Path,
    cover_image: Path,
    target: Path,
    *,
    mode: str = "poster_and_intro",
    intro_seconds: float = 2.0,
    fit: str = "fill",
    binary: str | None = None,
    timeout: float | None = None,
) -> None:
    """Apply a cover image to an MP4 as an embedded poster thumbnail, an intro card, or both."""
    if mode not in ("poster", "intro", "poster_and_intro"):
        raise ValueError("Cover mode must be 'poster', 'intro', or 'poster_and_intro'.")
    if fit not in ("fill", "fit"):
        raise ValueError("Cover fit must be 'fill' or 'fit'.")
    if not source.is_file():
        raise ValueError("Source video file does not exist.")
    if not cover_image.is_file():
        raise ValueError("Cover image file does not exist.")

    intro_dur = float(intro_seconds)
    if mode in ("intro", "poster_and_intro") and not (0.2 <= intro_dur <= 15.0):
        raise ValueError("Intro cover duration must be between 0.2 and 15 seconds.")

    executable = resolve_ffmpeg(binary)
    target.parent.mkdir(parents=True, exist_ok=True)

    # Normalize any uploaded image (PNG/WebP/RGBA/CMYK) to clean RGB JPEG for universal MP4 compatibility.
    from PIL import Image

    try:
        with NamedTemporaryFile(dir=target.parent, suffix=".jpg", delete=False) as img_handle:
            normalized_cover = Path(img_handle.name)
        with NamedTemporaryFile(dir=target.parent, suffix=".mp4", delete=False) as out_handle:
            scratch = Path(out_handle.name)
        try:
            try:
                with Image.open(cover_image) as img:
                    rgb = img.convert("RGB")
                    rgb.save(normalized_cover, format="JPEG", quality=92)
            except Exception as exc:
                raise ValueError("Could not read the cover image. Upload a valid JPG, PNG, or WebP file.") from exc

            if mode == "poster":
                head = [
                    executable, "-hide_banner", "-loglevel", "error", "-nostdin", "-nostats", "-xerror", "-y",
                    "-i", str(source.resolve()),
                    "-i", str(normalized_cover.resolve()),
                    "-map", "0:V:0", "-map", "0:a:0?", "-map", "1:v:0",
                ]
                tail = [
                    "-c:v:1", "mjpeg", "-disposition:v:1", "attached_pic",
                    "-movflags", "+faststart", "-f", "mp4",
                    str(scratch.resolve()),
                ]
                if is_browser_playable_video(source):
                    try:
                        _run_ffmpeg(
                            [*head, "-c:v:0", "copy", "-c:a", "copy", *tail],
                            action="embed the video cover thumbnail", timeout=timeout,
                        )
                    except FFmpegError:
                        _run_ffmpeg(
                            [*head, "-c:v:0", "libx264", "-preset", "veryfast", "-crf", "22",
                             "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", *tail],
                            action="embed the video cover thumbnail", timeout=timeout,
                        )
                else:
                    _run_ffmpeg(
                        [*head, "-vf:v:0", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
                         "-c:v:0", "libx264", "-preset", "veryfast", "-crf", "22",
                         "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", *tail],
                        action="embed the video cover thumbnail", timeout=timeout,
                    )
            else:
                width, height, fps, has_audio = _probe_video_geometry(source)
                if fit == "fill":
                    cover_scale = f"scale={width}:{height}:force_original_aspect_ratio=increase,crop={width}:{height}"
                else:
                    cover_scale = f"scale={width}:{height}:force_original_aspect_ratio=decrease,pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:black"
                fade_filter = f",fade=t=out:st={max(0.0, intro_dur - 0.3):.3f}:d=0.3" if intro_dur >= 0.8 else ""
                filter_parts = [
                    f"[1:v]{cover_scale},setsar=1,fps={fps:.3f},format=yuv420p{fade_filter},setpts=PTS-STARTPTS[vintro]",
                    f"[0:V:0]scale={width}:{height}:flags=bicubic,setsar=1,fps={fps:.3f},format=yuv420p,setpts=PTS-STARTPTS[vmain]",
                    "[vintro][vmain]concat=n=2:v=1:a=0[vout]",
                ]
                cmd = [
                    executable, "-hide_banner", "-loglevel", "error", "-nostdin", "-nostats", "-xerror", "-y",
                    "-i", str(source.resolve()),
                    "-loop", "1", "-t", f"{intro_dur:.3f}", "-i", str(normalized_cover.resolve()),
                ]
                if mode == "poster_and_intro":
                    cmd.extend(["-i", str(normalized_cover.resolve())])
                if has_audio:
                    filter_parts.extend([
                        f"anullsrc=r=48000:cl=stereo,atrim=duration={intro_dur:.3f},asetpts=PTS-STARTPTS[aintro]",
                        "[0:a:0]aresample=48000,aformat=channel_layouts=stereo,asetpts=PTS-STARTPTS[amain]",
                        "[aintro][amain]concat=n=2:v=0:a=1[aout]",
                    ])
                cmd.extend(["-filter_complex", ";".join(filter_parts), "-map", "[vout]"])
                if has_audio:
                    cmd.extend(["-map", "[aout]"])
                if mode == "poster_and_intro":
                    cmd.extend(["-map", "2:v:0"])
                cmd.extend([
                    "-c:v:0", "libx264", "-preset", "veryfast", "-crf", "22", "-pix_fmt", "yuv420p",
                ])
                if has_audio:
                    cmd.extend(["-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2"])
                if mode == "poster_and_intro":
                    cmd.extend(["-c:v:1", "mjpeg", "-disposition:v:1", "attached_pic"])
                cmd.extend(["-movflags", "+faststart", "-f", "mp4", str(scratch.resolve())])
                _run_ffmpeg(cmd, action="add the movie cover to the video", timeout=timeout)

            scratch.replace(target)
        finally:
            scratch.unlink(missing_ok=True)
            normalized_cover.unlink(missing_ok=True)
    except OSError as exc:
        raise FFmpegError("FFmpeg could not write the video with the cover image.") from exc


def add_video_logo(
    source: Path,
    logo_image: Path,
    target: Path,
    *,
    position: str = "top-left",
    size_pct: float = 16.0,
    opacity: float = 1.0,
    margin_x_pct: float = 3.0,
    margin_y_pct: float = 3.0,
    binary: str | None = None,
    timeout: float | None = None,
) -> None:
    """Overlay a logo image (PNG/JPG/WebP with alpha support) onto a video atomically."""
    if position not in ("top-left", "top-right", "bottom-left", "bottom-right"):
        raise ValueError("Logo position must be 'top-left', 'top-right', 'bottom-left', or 'bottom-right'.")
    if not source.is_file():
        raise ValueError("Source video file does not exist.")
    if not logo_image.is_file():
        raise ValueError("Logo image file does not exist.")

    size = float(size_pct)
    alpha = float(opacity)
    mx = float(margin_x_pct)
    my = float(margin_y_pct)
    if not (2.0 <= size <= 60.0):
        raise ValueError("Logo size must be between 2% and 60% of the video width.")
    if not (0.05 <= alpha <= 1.0):
        raise ValueError("Logo opacity must be between 5% and 100%.")
    if not (0.0 <= mx <= 45.0 and 0.0 <= my <= 45.0):
        raise ValueError("Logo margins must be between 0% and 45%.")

    executable = resolve_ffmpeg(binary)
    target.parent.mkdir(parents=True, exist_ok=True)
    width, height, _, _ = _probe_video_geometry(source)
    logo_w = max(2, int(round(width * size / 100.0) // 2) * 2)
    pad_x = max(0, int(round(width * mx / 100.0)))
    pad_y = max(0, int(round(height * my / 100.0)))

    coords = {
        "top-left": (f"{pad_x}", f"{pad_y}"),
        "top-right": (f"main_w-overlay_w-{pad_x}", f"{pad_y}"),
        "bottom-left": (f"{pad_x}", f"main_h-overlay_h-{pad_y}"),
        "bottom-right": (f"main_w-overlay_w-{pad_x}", f"main_h-overlay_h-{pad_y}"),
    }
    x_expr, y_expr = coords[position]

    from PIL import Image

    try:
        with NamedTemporaryFile(dir=target.parent, suffix=".png", delete=False) as img_handle:
            normalized_logo = Path(img_handle.name)
        with NamedTemporaryFile(dir=target.parent, suffix=".mp4", delete=False) as out_handle:
            scratch = Path(out_handle.name)
        try:
            try:
                with Image.open(logo_image) as img:
                    rgba = img.convert("RGBA")
                    rgba.save(normalized_logo, format="PNG")
            except Exception as exc:
                raise ValueError("Could not read the logo image. Upload a valid PNG, JPG, or WebP file.") from exc

            filter_complex = (
                f"[0:V:0]scale=trunc(iw/2)*2:trunc(ih/2)*2[base];"
                f"[1:v]scale={logo_w}:-1,format=rgba,colorchannelmixer=aa={alpha:.3f}[logo];"
                f"[base][logo]overlay=x={x_expr}:y={y_expr}:format=auto[vout]"
            )
            base_cmd = [
                executable, "-hide_banner", "-loglevel", "error", "-nostdin", "-nostats", "-xerror", "-y",
                "-i", str(source.resolve()),
                "-i", str(normalized_logo.resolve()),
                "-filter_complex", filter_complex,
                "-map", "[vout]", "-map", "0:a:0?",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "22", "-pix_fmt", "yuv420p",
            ]
            tail = ["-movflags", "+faststart", "-f", "mp4", str(scratch.resolve())]
            try:
                _run_ffmpeg(
                    [*base_cmd, "-c:a", "copy", *tail],
                    action="add the logo overlay to the video", timeout=timeout,
                )
            except FFmpegError:
                _run_ffmpeg(
                    [*base_cmd, "-c:a", "aac", "-b:a", "192k", *tail],
                    action="add the logo overlay to the video", timeout=timeout,
                )
            scratch.replace(target)
        finally:
            scratch.unlink(missing_ok=True)
            normalized_logo.unlink(missing_ok=True)
    except OSError as exc:
        raise FFmpegError("FFmpeg could not write the video with the logo overlay.") from exc


def _probe_video_duration_fallback(source: Path) -> float:
    try:
        import av

        with av.open(str(source)) as container:
            if container.duration and container.duration > 0:
                return max(0.1, float(container.duration) / 1_000_000.0)
    except Exception:
        pass
    return 1.0


def merge_videos(
    sources: Sequence[Path],
    target: Path,
    *,
    binary: str | None = None,
    timeout: float | None = None,
) -> Path:
    """Concatenate 2 or more videos (mixed resolutions/codecs/audio) into one synced H.264 MP4."""
    paths = [Path(p) for p in sources]
    if len(paths) < 2:
        raise ValueError("Select at least 2 videos to merge.")
    for src in paths:
        if not src.is_file():
            raise ValueError(f"Video file does not exist: {src.name}")

    executable = resolve_ffmpeg(binary)
    target.parent.mkdir(parents=True, exist_ok=True)
    width, height, fps, _ = _probe_video_geometry(paths[0])

    inputs: list[str] = []
    filter_parts: list[str] = []
    concat_inputs: list[str] = []
    for idx, src in enumerate(paths):
        inputs.extend(["-i", str(src.resolve())])
        _, _, _, has_audio = _probe_video_geometry(src)
        filter_parts.append(
            f"[{idx}:V:0]scale={width}:{height}:force_original_aspect_ratio=decrease,"
            f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:black,"
            f"setsar=1,fps={fps:.3f},format=yuv420p,setpts=PTS-STARTPTS[v{idx}]"
        )
        if has_audio:
            filter_parts.append(
                f"[{idx}:a:0]aresample=48000,aformat=channel_layouts=stereo,asetpts=PTS-STARTPTS[a{idx}]"
            )
        else:
            dur = _probe_video_duration_fallback(src)
            filter_parts.append(
                f"anullsrc=r=48000:cl=stereo,atrim=duration={dur:.3f},asetpts=PTS-STARTPTS[a{idx}]"
            )
        concat_inputs.append(f"[v{idx}][a{idx}]")

    filter_parts.append(f"{''.join(concat_inputs)}concat=n={len(paths)}:v=1:a=1[vout][aout]")
    command = [
        executable, "-hide_banner", "-loglevel", "error", "-nostdin", "-nostats", "-xerror", "-y",
        *inputs,
        "-filter_complex", ";".join(filter_parts),
        "-map", "[vout]", "-map", "[aout]",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "22", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2",
        "-movflags", "+faststart", "-f", "mp4",
    ]

    try:
        with NamedTemporaryFile(dir=target.parent, suffix=".mp4", delete=False) as handle:
            scratch = Path(handle.name)
        try:
            _run_ffmpeg([*command, str(scratch.resolve())], action="merge the uploaded videos", timeout=timeout)
            scratch.replace(target)
            return target
        finally:
            scratch.unlink(missing_ok=True)
    except OSError as exc:
        raise FFmpegError("FFmpeg could not write the merged video file.") from exc


def crop_video(
    source: Path,
    target: Path,
    *,
    top_pct: float = 0.0,
    bottom_pct: float = 0.0,
    left_pct: float = 0.0,
    right_pct: float = 0.0,
    binary: str | None = None,
    timeout: float | None = None,
) -> None:
    """Crop a video by edge percentages and write a browser-playable MP4 atomically."""
    vf = build_crop_filter(top_pct, bottom_pct, left_pct, right_pct)
    if vf is None:
        raise ValueError("Choose a crop amount greater than 0% on at least one side.")
    executable = resolve_ffmpeg(binary)
    target.parent.mkdir(parents=True, exist_ok=True)
    base = [
        executable, "-hide_banner", "-loglevel", "error", "-nostdin", "-nostats", "-xerror", "-y",
        "-i", str(source.resolve()),
        "-map", "0:V:0", "-map", "0:a:0?",
        "-vf", vf,
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "22", "-pix_fmt", "yuv420p",
    ]
    tail = ["-movflags", "+faststart", "-f", "mp4"]
    try:
        with NamedTemporaryFile(dir=target.parent, suffix=".mp4", delete=False) as handle:
            scratch = Path(handle.name)
        try:
            try:
                _run_ffmpeg(
                    [*base, "-c:a", "copy", *tail, str(scratch.resolve())],
                    action="crop the video", timeout=timeout,
                )
            except FFmpegError:
                _run_ffmpeg(
                    [*base, "-c:a", "aac", "-b:a", "192k", *tail, str(scratch.resolve())],
                    action="crop the video", timeout=timeout,
                )
            scratch.replace(target)
        finally:
            scratch.unlink(missing_ok=True)
    except OSError as exc:
        raise FFmpegError("FFmpeg could not write the cropped video file.") from exc


_BROWSER_PLAYABLE_PIX_FMTS = {"yuv420p", "yuvj420p", None}
_BROWSER_MP4_AUDIO = {"aac", "mp3", "opus"}


def is_browser_playable_video(source: Path) -> bool:
    """Return True only when the container and video/audio codecs play natively in all desktop browsers."""
    if not source.is_file():
        return False
    suffix = source.suffix.lower()
    if suffix not in (".mp4", ".m4v", ".webm"):
        return False
    try:
        import av

        with av.open(str(source)) as container:
            if not container.streams.video:
                return False
            v_ctx = container.streams.video[0].codec_context
            v_codec = (v_ctx.name or "").lower()
            pix_fmt = getattr(v_ctx, "pix_fmt", None)
            if suffix == ".webm":
                return v_codec in ("vp8", "vp9", "av1")
            if v_codec != "h264" or pix_fmt not in _BROWSER_PLAYABLE_PIX_FMTS:
                return False
            if container.streams.audio:
                a_codec = (container.streams.audio[0].codec_context.name or "").lower()
                if a_codec not in _BROWSER_MP4_AUDIO:
                    return False
            return True
    except Exception:
        return True


def transcode_for_browser(
    source: Path,
    target: Path,
    *,
    binary: str | None = None,
    crf: int = 25,
    preset: str = "veryfast",
    timeout: float | None = None,
) -> Path:
    """Transcode an HEVC/non-H.264/MKV/AVI video into a browser-compatible H.264 yuv420p MP4 atomically."""
    executable = resolve_ffmpeg(binary)
    target.parent.mkdir(parents=True, exist_ok=True)
    base = [
        executable, "-hide_banner", "-loglevel", "error", "-nostdin", "-nostats", "-xerror", "-y",
        "-i", str(source.resolve()),
        "-map", "0:V:0", "-map", "0:a:0?",
        "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
        "-c:v", "libx264", "-preset", preset, "-crf", str(crf), "-pix_fmt", "yuv420p",
    ]
    tail = ["-movflags", "+faststart", "-f", "mp4"]
    try:
        with NamedTemporaryFile(dir=target.parent, suffix=".mp4", delete=False) as handle:
            scratch = Path(handle.name)
        try:
            try:
                _run_ffmpeg(
                    [*base, "-c:a", "copy", *tail, str(scratch.resolve())],
                    action="convert the video for browser playback", timeout=timeout,
                )
            except FFmpegError:
                _run_ffmpeg(
                    [*base, "-c:a", "aac", "-b:a", "128k", *tail, str(scratch.resolve())],
                    action="convert the video for browser playback", timeout=timeout,
                )
            scratch.replace(target)
            return target
        finally:
            scratch.unlink(missing_ok=True)
    except OSError as exc:
        raise FFmpegError("FFmpeg could not write the browser-compatible preview video.") from exc


def mux_dubbed_video(
    video: Path,
    dubbed_audio: Path,
    target: Path,
    *,
    original_volume: float = 0.18,
    voice_volume: float = 1.0,
    crop: tuple[float, float, float, float] | None = None,
    binary: str | None = None,
    timeout: float | None = None,
    publish: Callable[[Path, Path], None] | None = None,
) -> None:
    """Mux a timed Khmer voiceover WAV into an MP4, optionally cropping and keeping low background audio."""
    if not all(isfinite(level) and 0 <= level <= 2 for level in (original_volume, voice_volume)):
        raise ValueError("Audio levels must be between 0% and 200%.")
    executable = resolve_ffmpeg(binary)
    target.parent.mkdir(parents=True, exist_ok=True)
    vf = build_crop_filter(*crop) if crop is not None else None
    dub_chain = (
        "highpass=f=85,"
        "acompressor=threshold=-20dB:ratio=3:attack=10:release=120:makeup=2dB,"
        f"volume={voice_volume:.3f},"
        "alimiter=limit=0.92:attack=5:release=50:level=false:latency=true"
    )
    if original_volume > 0:
        # True sidechain auto-ducking: background music/SFX stays balanced during pauses,
        # and automatically ducks smoothly whenever a Khmer character voice is speaking.
        audio_args = [
            "-filter_complex",
            (
                f"[1:a:0]{dub_chain},asplit=2[dub_out][dub_sc];"
                f"[0:a:0]asetpts=PTS-STARTPTS,volume={original_volume:.3f},apad[orig];"
                "[orig][dub_sc]sidechaincompress=threshold=0.02:ratio=8:attack=15:release=300:makeup=1[ducked];"
                "[dub_out][ducked]amix=inputs=2:duration=first:normalize=0,"
                "alimiter=limit=0.95:attack=5:release=60:level=false:latency=true[aout]"
            ),
            "-map", "0:V:0",
            "-map", "[aout]",
        ]
    else:
        audio_args = [
            "-filter_complex",
            f"[1:a:0]{dub_chain}[aout]",
            "-map", "0:V:0",
            "-map", "[aout]",
        ]

    base = [
        executable, "-hide_banner", "-loglevel", "error", "-nostdin", "-nostats", "-xerror", "-y",
        "-i", str(video.resolve()),
        "-i", str(dubbed_audio.resolve()),
        *audio_args,
    ]
    tail = ["-ar", "48000", "-ac", "2", "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", "-f", "mp4"]

    try:
        with NamedTemporaryFile(dir=target.parent, suffix=".mp4", delete=False) as handle:
            scratch = Path(handle.name)
        try:
            if vf is not None:
                _run_ffmpeg(
                    [*base, "-vf", vf, "-c:v", "libx264", "-preset", "veryfast", "-crf", "22",
                     "-pix_fmt", "yuv420p", *tail, str(scratch.resolve())],
                    action="export the cropped dubbed video", timeout=timeout,
                )
            elif is_browser_playable_video(video):
                try:
                    _run_ffmpeg(
                        [*base, "-c:v", "copy", *tail, str(scratch.resolve())],
                        action="export the dubbed video", timeout=timeout,
                    )
                except FFmpegError:
                    _run_ffmpeg(
                        [*base, "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
                         "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
                         "-pix_fmt", "yuv420p", *tail, str(scratch.resolve())],
                        action="export the dubbed video", timeout=timeout,
                    )
            else:
                _run_ffmpeg(
                    [*base, "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
                     "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
                     "-pix_fmt", "yuv420p", *tail, str(scratch.resolve())],
                    action="export the dubbed video", timeout=timeout,
                )
            if publish:
                publish(scratch, target)
            else:
                scratch.replace(target)
        finally:
            scratch.unlink(missing_ok=True)
    except OSError as exc:
        raise FFmpegError("FFmpeg could not write the exported video file.") from exc


def _input_args(source: Path, input_format: str) -> list[str]:
    return ["-protocol_whitelist", "file", "-f", input_format, "-i", str(source.resolve())]


def _read_tail(file: BinaryIO) -> bytes:
    end = file.seek(0, 2)
    file.seek(max(0, end - 8192))
    return file.read(8192)


def _run_ffmpeg(
    command: list[str], *, action: str, timeout: float | None,
    stdout: int | BinaryIO = subprocess.DEVNULL, read_header: bool = False,
) -> bytes:
    with TemporaryFile() as diagnostics:
        try:
            subprocess.run(
                command, stdin=subprocess.DEVNULL, stdout=stdout, stderr=diagnostics,
                check=True, timeout=timeout,
            )
        except subprocess.TimeoutExpired as exc:
            raise FFmpegError(f"FFmpeg timed out while trying to {action}.") from exc
        except subprocess.CalledProcessError as exc:
            logger.warning("FFmpeg failed while trying to %s (exit code %s)", action, exc.returncode)
            detail = _read_tail(diagnostics).lower()
            if b"matches no streams" in detail:
                raise FFmpegError("The file must contain a video track and an audio track.") from exc
            if b"no space left on device" in detail:
                raise FFmpegError("There is insufficient disk space for FFmpeg to finish.") from exc
            raise FFmpegError(f"FFmpeg could not {action}. Check that the movie is readable and complete.") from exc
        except OSError as exc:
            raise FFmpegError("FFmpeg could not start. Check the executable and permissions.") from exc
        if read_header:
            diagnostics.seek(0)
            return diagnostics.read(128 * 1024)
        return b""

from __future__ import annotations

from io import BytesIO
import json
from functools import lru_cache
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

from PIL import Image, ImageColor, ImageDraw, ImageEnhance, ImageFilter, ImageFont, ImageOps, ImageStat, features

from config.settings import OUTPUT_DIR
from core.audio_extractor import get_video_duration
from services.ffmpeg_service import extract_video_frame
from utils.atomic_file import write_atomic
from utils.validators import VIDEO_FORMATS


PLATFORM_PRESETS: dict[str, tuple[int, int]] = {
    "Facebook Reels": (1080, 1920),
    "YouTube Shorts": (1080, 1920),
    "TikTok": (1080, 1920),
    "YouTube Video": (1280, 720),
    "Facebook Square": (1080, 1080),
    "Portrait · 9:16": (1080, 1920),
    "Square · 1:1": (1080, 1080),
    "Landscape · 16:9": (1920, 1080),
    "Classic · 4:3": (1440, 1080),
    "Custom resolution": (1080, 1920),
}
GRADIENTS: dict[str, tuple[str, str]] = {
    "Dark": ("#17202b", "#030508"),
    "Gold": ("#493516", "#0b0804"),
    "Teal": ("#123e42", "#03090b"),
    "Purple": ("#352247", "#08050d"),
    "Black": ("#171717", "#000000"),
}
MAX_IMAGE_BYTES = 20 * 1024 * 1024
MAX_IMAGE_DIMENSION = 12_000
_FONT_QUERIES = ("Noto Sans Khmer", "Kantumruy Pro", "Battambang", "Noto Serif Khmer")
_FONT_FALLBACKS = {
    "Noto Sans Khmer": (
        "/usr/share/fonts/truetype/noto/NotoSansKhmer-Bold.ttf",
        "/usr/share/fonts/truetype/noto/NotoSansKhmer-Regular.ttf",
    ),
    "Noto Serif Khmer": (
        "/usr/share/fonts/truetype/noto/NotoSerifKhmer-Bold.ttf",
        "/usr/share/fonts/truetype/noto/NotoSerifKhmer-Regular.ttf",
    ),
}


def default_design() -> dict[str, Any]:
    fonts = available_khmer_fonts()
    return {
        "preset": "Facebook Reels",
        "width": 1080,
        "height": 1920,
        "fit": "cover",
        "background_gradient": "Dark",
        "brightness": 0.72,
        "title": "",
        "episode": "ភាគទី ១",
        "subtitle": "",
        "page_name": "ពិភពរឿង AI",
        "font_family": fonts[0] if fonts else "Noto Sans Khmer",
        "title_size": 92,
        "episode_size": 54,
        "subtitle_size": 44,
        "title_color": "#FFD166",
        "episode_color": "#FFFFFF",
        "subtitle_color": "#FFFFFF",
        "outline_color": "#050505",
        "outline_width": 4,
        "shadow": True,
        "alignment": "center",
        "text_x": 0.5,
        "text_y": 0.62,
        "image_x": 0.5,
        "image_y": 0.5,
        "safe_area": True,
        "logo_path": "",
        "logo_size": 18,
        "logo_opacity": 90,
        "logo_x": 0.76,
        "logo_y": 0.05,
        "output_format": "JPG",
        "source_image": "",
        "source_mode": "Capture video frame",
        "frame_time": 0.0,
    }


def project_thumbnail_dir(project_id: str, output_dir: Path = OUTPUT_DIR) -> Path:
    safe_id = "".join(char for char in str(project_id) if char.isalnum() or char in "-_")
    if not safe_id:
        raise ValueError("A valid project is required to store thumbnail files.")
    path = output_dir / "thumbnails" / safe_id
    path.mkdir(parents=True, exist_ok=True, mode=0o700)
    return path


def load_project_design(project_id: str, output_dir: Path = OUTPUT_DIR) -> dict[str, Any]:
    defaults = default_design()
    path = project_thumbnail_dir(project_id, output_dir) / "design.json"
    if not path.is_file():
        return defaults
    try:
        saved = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return defaults
    if not isinstance(saved, dict):
        return defaults
    design = {**defaults, **{key: value for key, value in saved.items() if key in defaults}}
    folder = project_thumbnail_dir(project_id, output_dir).resolve()
    for key in ("source_image", "logo_path"):
        raw = str(design.get(key, ""))
        candidate = (folder / raw).resolve() if raw else None
        try:
            candidate.relative_to(folder)
        except (ValueError, AttributeError):
            design[key] = ""
        else:
            if candidate is None or not candidate.is_file() or candidate.is_symlink():
                design[key] = ""
    return design


def save_project_design(project_id: str, design: dict[str, Any], output_dir: Path = OUTPUT_DIR) -> Path:
    safe_design = {key: value for key, value in design.items() if key in default_design()}
    for key in ("source_image", "logo_path"):
        value = str(safe_design.get(key, ""))
        if value and (Path(value).is_absolute() or ".." in Path(value).parts):
            raise ValueError("Thumbnail asset paths must stay inside the project workspace.")
    path = project_thumbnail_dir(project_id, output_dir) / "design.json"
    write_atomic(path, json.dumps(safe_design, ensure_ascii=False, indent=2).encode("utf-8"))
    return path


@lru_cache(maxsize=16)
def font_path(family: str) -> Path | None:
    if not features.check_feature("raqm"):
        return None
    for candidate in _FONT_FALLBACKS.get(family, ()):
        path = Path(candidate)
        if path.is_file():
            return path
    matcher = shutil.which("fc-match")
    if matcher:
        try:
            result = subprocess.run(
                [matcher, "-f", "%{family}|%{file}", family],
                capture_output=True,
                text=True,
                check=False,
                timeout=2,
            )
            matched_family, _, matched_path = result.stdout.partition("|")
            path = Path(matched_path.strip())
            if family.casefold() in matched_family.casefold() and path.is_file():
                return path
        except (OSError, subprocess.SubprocessError):
            pass
    return None


def available_khmer_fonts() -> list[str]:
    available = [family for family in _FONT_QUERIES if font_path(family) is not None]
    return available or ["Noto Sans Khmer"]


def _validate_image_bytes(data: bytes, filename: str) -> tuple[str, tuple[int, int]]:
    suffix = Path(str(filename).replace("\\", "/")).suffix.lower()
    if suffix not in (".jpg", ".jpeg", ".png", ".webp"):
        raise ValueError("Upload a JPG, JPEG, PNG, or WEBP image.")
    if not data or len(data) > MAX_IMAGE_BYTES:
        raise ValueError("The image must be between 1 byte and 20 MB.")
    try:
        with Image.open(BytesIO(data)) as image:
            fmt = (image.format or "").upper()
            width, height = image.size
            image.verify()
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        raise ValueError("The uploaded file is not a valid image.") from exc
    if fmt not in ("JPEG", "PNG", "WEBP"):
        raise ValueError("Upload a JPG, JPEG, PNG, or WEBP image.")
    if width < 16 or height < 16 or max(width, height) > MAX_IMAGE_DIMENSION:
        raise ValueError("Image dimensions must be at least 16 px and no larger than 12,000 px per side.")
    return fmt, (width, height)


def save_uploaded_image(
    project_id: str,
    filename: str,
    data: bytes,
    *,
    kind: str = "source",
    output_dir: Path = OUTPUT_DIR,
) -> Path:
    if kind not in ("source", "logo"):
        raise ValueError("Invalid image upload type.")
    fmt, _ = _validate_image_bytes(data, filename)
    suffix = ".png" if fmt == "PNG" else ".webp" if fmt == "WEBP" else ".jpg"
    path = project_thumbnail_dir(project_id, output_dir) / f"{kind}{suffix}"
    # Re-encode to a fixed project-owned name to remove metadata and avoid trusting client paths.
    try:
        with Image.open(BytesIO(data)) as image:
            keep_alpha = kind == "logo" and suffix in (".png", ".webp")
            clean = ImageOps.exif_transpose(image).convert("RGBA" if keep_alpha else "RGB")
            buffer = BytesIO()
            clean.save(buffer, format="PNG" if suffix == ".png" else "WEBP" if suffix == ".webp" else "JPEG", quality=92)
        for old in project_thumbnail_dir(project_id, output_dir).glob(f"{kind}.*"):
            old.unlink(missing_ok=True)
        write_atomic(path, buffer.getvalue())
    except (OSError, ValueError) as exc:
        raise ValueError("Could not safely store the uploaded image.") from exc
    return path


def remove_project_image(project_id: str, kind: str, output_dir: Path = OUTPUT_DIR) -> None:
    if kind not in ("source", "logo"):
        raise ValueError("Invalid image type.")
    folder = project_thumbnail_dir(project_id, output_dir)
    for path in folder.glob(f"{kind}.*"):
        if path.is_file() and not path.is_symlink():
            path.unlink(missing_ok=True)


def template_path(output_dir: Path = OUTPUT_DIR) -> Path:
    path = output_dir / "thumbnails" / "templates.json"
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    return path


def load_templates(output_dir: Path = OUTPUT_DIR) -> dict[str, dict[str, Any]]:
    path = template_path(output_dir)
    if not path.is_file():
        return {"ពិភពរឿង AI · Gold": _default_template()}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        data = {}
    if not isinstance(data, dict):
        data = {}
    valid = {str(name): value for name, value in data.items() if isinstance(value, dict)}
    valid.setdefault("ពិភពរឿង AI · Gold", _default_template())
    return valid


def save_template(name: str, design: dict[str, Any], output_dir: Path = OUTPUT_DIR) -> Path:
    cleaned = " ".join(name.split())
    if not cleaned or len(cleaned) > 60:
        raise ValueError("Enter a template name between 1 and 60 characters.")
    templates = load_templates(output_dir)
    templates[cleaned] = {
        key: value for key, value in design.items()
        if key in default_design() and key not in ("source_image", "logo_path", "source_mode", "frame_time")
    }
    path = template_path(output_dir)
    write_atomic(path, json.dumps(templates, ensure_ascii=False, indent=2).encode("utf-8"))
    return path


def _default_template() -> dict[str, Any]:
    design = default_design()
    design.update({"preset": "Facebook Reels", "page_name": "ពិភពរឿង AI", "episode": "ភាគទី ១", "title_color": "#FFD166"})
    return design


def capture_video_frame(
    video: Path,
    project_id: str,
    timestamp_seconds: float,
    *,
    binary: str | None = None,
    output_dir: Path = OUTPUT_DIR,
) -> Path:
    if not video.is_file():
        raise ValueError("Choose an existing original or dubbed video first.")
    suffix = video.suffix.lower().lstrip(".")
    if suffix not in VIDEO_FORMATS:
        raise ValueError("Choose a supported video file.")
    duration = get_video_duration(video, suffix, binary)
    if not 0 <= float(timestamp_seconds) < duration:
        raise ValueError(f"Frame time must be between 0 and {duration:.1f} seconds.")
    folder = project_thumbnail_dir(project_id, output_dir)
    return extract_video_frame(video, folder / "frame.jpg", timestamp_seconds, binary=binary)


def suggest_video_frames(
    video: Path,
    project_id: str,
    *,
    binary: str | None = None,
    output_dir: Path = OUTPUT_DIR,
) -> list[dict[str, Any]]:
    if not video.is_file():
        raise ValueError("Choose an existing original or dubbed video first.")
    suffix = video.suffix.lower().lstrip(".")
    if suffix not in VIDEO_FORMATS:
        raise ValueError("Choose a supported video file.")
    duration = get_video_duration(video, suffix, binary)
    if duration < 1.0:
        raise ValueError("The video is too short to suggest thumbnail frames.")
    folder = project_thumbnail_dir(project_id, output_dir) / "suggestions"
    if folder.exists():
        for old in folder.glob("frame_*.jpg"):
            if old.is_file() and not old.is_symlink():
                old.unlink(missing_ok=True)
    folder.mkdir(parents=True, exist_ok=True, mode=0o700)

    candidates: list[dict[str, Any]] = []
    for index, fraction in enumerate((0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95), start=1):
        timestamp = min(duration - 0.05, max(0.0, duration * fraction))
        path = folder / f"frame_{index}.jpg"
        try:
            extract_video_frame(video, path, timestamp, binary=binary)
            with Image.open(path) as image:
                small = ImageOps.grayscale(image).resize((32, 32), Image.Resampling.BILINEAR)
                brightness = ImageStat.Stat(small).mean[0]
            candidates.append({"path": path, "seconds": timestamp, "brightness": brightness})
        except (OSError, ValueError):
            continue
    if not candidates:
        raise ValueError("Could not extract thumbnail frames from this video.")

    # Prefer nonblack frames, while keeping suggestions spread across the movie.
    usable = [item for item in candidates if item["brightness"] >= 15.0] or candidates
    chosen: list[dict[str, Any]] = []
    min_gap = duration * 0.09
    for item in sorted(usable, key=lambda value: value["seconds"]):
        if all(abs(item["seconds"] - selected["seconds"]) >= min_gap for selected in chosen):
            chosen.append(item)
    if len(chosen) < min(5, len(usable)):
        for item in sorted(usable, key=lambda value: value["brightness"], reverse=True):
            if item not in chosen:
                chosen.append(item)
            if len(chosen) >= min(5, len(usable)):
                break
    return sorted(chosen[:5], key=lambda value: value["seconds"])


def _canvas_size(design: dict[str, Any]) -> tuple[int, int]:
    preset = str(design.get("preset", "Facebook Reels"))
    if preset == "Custom resolution":
        try:
            width, height = int(design.get("width", 1080)), int(design.get("height", 1920))
        except (TypeError, ValueError) as exc:
            raise ValueError("Custom thumbnail dimensions must be whole numbers.") from exc
        if not 64 <= width <= 4096 or not 64 <= height <= 4096:
            raise ValueError("Custom thumbnail width and height must be between 64 and 4096 pixels.")
        return width, height
    return PLATFORM_PRESETS.get(preset, PLATFORM_PRESETS["Facebook Reels"])


def _gradient(size: tuple[int, int], preset: str) -> Image.Image:
    top_hex, bottom_hex = GRADIENTS.get(preset, GRADIENTS["Dark"])
    top = ImageColor.getrgb(top_hex)
    bottom = ImageColor.getrgb(bottom_hex)
    width, height = size
    gradient = Image.new("RGB", size)
    draw = ImageDraw.Draw(gradient)
    denominator = max(1, height - 1)
    for y in range(height):
        fraction = y / denominator
        color = tuple(round(top[channel] * (1 - fraction) + bottom[channel] * fraction) for channel in range(3))
        draw.line((0, y, width, y), fill=color)
    return gradient


def _fit_background(source: Image.Image, size: tuple[int, int], fit: str, center: tuple[float, float]) -> Image.Image:
    width, height = size
    source = ImageOps.exif_transpose(source).convert("RGB")
    if fit == "contain":
        layer = Image.new("RGB", size, "black")
        contained = ImageOps.contain(source, size, Image.Resampling.LANCZOS)
        layer.paste(contained, ((width - contained.width) // 2, (height - contained.height) // 2))
        return layer
    if fit == "crop":
        source_aspect = source.width / source.height
        target_aspect = width / height
        if source_aspect > target_aspect:
            crop_width = max(1, round(source.height * target_aspect))
            center_x = min(1.0, max(0.0, center[0]))
            left = round((source.width - crop_width) * center_x)
            source = source.crop((left, 0, left + crop_width, source.height))
        else:
            crop_height = max(1, round(source.width / target_aspect))
            center_y = min(1.0, max(0.0, center[1]))
            top = round((source.height - crop_height) * center_y)
            source = source.crop((0, top, source.width, top + crop_height))
        return source.resize(size, Image.Resampling.LANCZOS)
    return ImageOps.fit(source, size, method=Image.Resampling.LANCZOS, centering=center)


def _font(family: str, size: int) -> ImageFont.FreeTypeFont:
    path = font_path(family)
    if path is None:
        raise ValueError(
            f"Khmer font '{family}' is not installed with complex-text shaping. Install Noto Sans Khmer or choose an available Khmer font."
        )
    try:
        return ImageFont.truetype(str(path), max(8, int(size)), layout_engine=ImageFont.Layout.RAQM)
    except (OSError, ValueError) as exc:
        raise ValueError(f"Could not load Khmer font '{family}'.") from exc


def _wrap_text(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.FreeTypeFont, max_width: int) -> list[str]:
    lines: list[str] = []
    for paragraph in text.splitlines():
        words = paragraph.split()
        if not words:
            lines.append("")
            continue
        current = words[0]
        for word in words[1:]:
            candidate = f"{current} {word}"
            if draw.textbbox((0, 0), candidate, font=font)[2] <= max_width:
                current = candidate
            else:
                lines.append(current)
                current = word
        lines.append(current)
    return lines


def _draw_text_block(image: Image.Image, design: dict[str, Any], size: tuple[int, int]) -> None:
    width, height = size
    font_family = str(design.get("font_family", "Noto Sans Khmer"))
    title_font = _font(font_family, int(design.get("title_size", 92)))
    episode_font = _font(font_family, int(design.get("episode_size", 54)))
    subtitle_font = _font(font_family, int(design.get("subtitle_size", 44)))
    max_width = int(width * 0.88)
    entries = (
        (str(design.get("episode", "")).strip(), episode_font, str(design.get("episode_color", "#FFFFFF"))),
        (str(design.get("title", "")).strip(), title_font, str(design.get("title_color", "#FFD166"))),
        (str(design.get("subtitle", "")).strip(), subtitle_font, str(design.get("subtitle_color", "#FFFFFF"))),
    )
    entries = tuple(item for item in entries if item[0])
    if not entries:
        return
    x = round(width * min(1.0, max(0.0, float(design.get("text_x", 0.5)))))
    y = round(height * min(0.96, max(0.04, float(design.get("text_y", 0.62)))))
    align = str(design.get("alignment", "center"))
    stroke_width = max(0, min(16, int(design.get("outline_width", 4))))
    stroke_fill = str(design.get("outline_color", "#050505"))
    shadow_enabled = bool(design.get("shadow", True))
    draw = ImageDraw.Draw(image)
    block_lines: list[tuple[str, ImageFont.FreeTypeFont, str]] = []
    for text, font, color in entries:
        block_lines.extend((line, font, color) for line in _wrap_text(draw, text, font, max_width))
        block_lines.append(("", font, color))
    if block_lines and block_lines[-1][0] == "":
        block_lines.pop()
    line_heights = []
    for line, font, _ in block_lines:
        box = draw.textbbox((0, 0), line or "Ag", font=font, stroke_width=stroke_width)
        line_heights.append(max(1, box[3] - box[1]))
    block_height = sum(line_heights) + max(0, len(block_lines) - 1) * max(6, round(height * 0.006))
    top = min(max(0, y - block_height // 2), max(0, height - block_height))
    shadow_layer = Image.new("RGBA", image.size, (0, 0, 0, 0)) if shadow_enabled else None
    shadow_draw = ImageDraw.Draw(shadow_layer) if shadow_layer is not None else None
    cursor_y = top
    for (line, font, color), line_height in zip(block_lines, line_heights):
        if line:
            box = draw.textbbox((0, 0), line, font=font, stroke_width=stroke_width)
            line_width = box[2] - box[0]
            if align == "left":
                line_x = max(round(width * 0.06), x - width // 3)
            elif align == "right":
                line_x = min(width - line_width - round(width * 0.06), x - line_width + width // 3)
            else:
                line_x = x - line_width // 2
            line_x = max(0, min(width - line_width, line_x))
            if shadow_draw is not None:
                shadow_draw.text(
                    (line_x + max(2, stroke_width), cursor_y + max(2, stroke_width)),
                    line,
                    font=font,
                    fill=(0, 0, 0, 170),
                    stroke_width=stroke_width,
                    stroke_fill=(0, 0, 0, 170),
                )
            draw.text(
                (line_x, cursor_y), line, font=font, fill=color,
                stroke_width=stroke_width, stroke_fill=stroke_fill,
            )
        cursor_y += line_height + max(6, round(height * 0.006))
    if shadow_layer is not None:
        # Draw the low-opacity shadow below the text; this keeps Khmer glyph shaping in Pillow/RAQM.
        blurred = shadow_layer.filter(ImageFilter.GaussianBlur(radius=max(1, round(height * 0.0015))))
        image.alpha_composite(blurred) if image.mode == "RGBA" else image.paste(blurred, (0, 0), blurred)
        draw = ImageDraw.Draw(image)
        cursor_y = top
        for (line, font, color), line_height in zip(block_lines, line_heights):
            if line:
                box = draw.textbbox((0, 0), line, font=font, stroke_width=stroke_width)
                line_width = box[2] - box[0]
                if align == "left":
                    line_x = max(round(width * 0.06), x - width // 3)
                elif align == "right":
                    line_x = min(width - line_width - round(width * 0.06), x - line_width + width // 3)
                else:
                    line_x = x - line_width // 2
                line_x = max(0, min(width - line_width, line_x))
                draw.text((line_x, cursor_y), line, font=font, fill=color, stroke_width=stroke_width, stroke_fill=stroke_fill)
            cursor_y += line_height + max(6, round(height * 0.006))


def _draw_logo(image: Image.Image, design: dict[str, Any], size: tuple[int, int]) -> None:
    path = Path(str(design.get("logo_path", "")))
    if not path.is_file():
        return
    try:
        with Image.open(path) as logo_image:
            logo = ImageOps.exif_transpose(logo_image).convert("RGBA")
    except (OSError, ValueError):
        return
    width, height = size
    target_width = max(16, round(width * min(0.5, max(0.04, float(design.get("logo_size", 18)) / 100))))
    target_height = max(16, round(target_width * logo.height / max(1, logo.width)))
    logo.thumbnail((target_width, min(height // 2, target_height)), Image.Resampling.LANCZOS)
    opacity = min(100, max(0, int(design.get("logo_opacity", 90)))) / 100.0
    alpha = logo.getchannel("A").point(lambda value: round(value * opacity))
    logo.putalpha(alpha)
    x = round(width * min(1.0, max(0.0, float(design.get("logo_x", 0.76)))))
    y = round(height * min(1.0, max(0.0, float(design.get("logo_y", 0.05)))))
    x = min(max(0, x), width - logo.width)
    y = min(max(0, y), height - logo.height)
    image.paste(logo, (x, y), logo)


def render_thumbnail(
    source_image: Path | None,
    design: dict[str, Any],
    target: Path | None = None,
) -> Image.Image:
    size = _canvas_size(design)
    background = ImageEnhance.Brightness(
        _gradient(size, str(design.get("background_gradient", "Dark")))
    ).enhance(min(1.5, max(0.1, float(design.get("brightness", 0.72))))).convert("RGBA")
    if source_image is not None and source_image.is_file():
        try:
            with Image.open(source_image) as opened:
                layer = _fit_background(
                    opened,
                    size,
                    str(design.get("fit", "cover")),
                    (float(design.get("image_x", 0.5)), float(design.get("image_y", 0.5))),
                )
        except (OSError, ValueError) as exc:
            raise ValueError("Could not open the selected thumbnail background image.") from exc
        layer = ImageEnhance.Brightness(layer).enhance(min(1.5, max(0.1, float(design.get("brightness", 0.72)))))
        background = layer.convert("RGBA")
        # A dark, transparent lower gradient maintains readable text while preserving the selected frame.
        shade = Image.new("RGBA", size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(shade)
        for y in range(size[1]):
            amount = max(0.0, (y / max(1, size[1] - 1) - 0.28) / 0.72)
            alpha = round(155 * amount)
            draw.line((0, y, size[0], y), fill=(0, 0, 0, alpha))
        background.alpha_composite(shade)
    _draw_text_block(background, design, size)
    _draw_page_name(background, design, size)
    _draw_logo(background, design, size)
    result = background.convert("RGB")
    if target is not None:
        target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        output_format = str(design.get("output_format", "JPG")).upper()
        if output_format not in ("JPG", "PNG"):
            raise ValueError("Thumbnail format must be JPG or PNG.")
        result.save(target, format="JPEG" if output_format == "JPG" else "PNG", quality=94, optimize=True)
    return result


def _draw_page_name(image: Image.Image, design: dict[str, Any], size: tuple[int, int]) -> None:
    page_name = str(design.get("page_name", "")).strip()
    if not page_name:
        return
    width, height = size
    font = _font(str(design.get("font_family", "Noto Sans Khmer")), max(16, round(height * 0.022)))
    draw = ImageDraw.Draw(image)
    box = draw.textbbox((0, 0), page_name, font=font, stroke_width=2)
    x = (width - (box[2] - box[0])) // 2
    y = min(height - (box[3] - box[1]) - round(height * 0.04), round(height * 0.92))
    draw.text((x, y), page_name, font=font, fill=str(design.get("title_color", "#FFD166")), stroke_width=2, stroke_fill="#050505")


def add_safe_area_guides(image: Image.Image) -> Image.Image:
    preview = image.convert("RGBA")
    width, height = preview.size
    draw = ImageDraw.Draw(preview, "RGBA")
    margin_x, margin_y = round(width * 0.08), round(height * 0.1)
    draw.rectangle((margin_x, margin_y, width - margin_x, height - margin_y), outline=(255, 255, 255, 180), width=max(2, width // 540))
    draw.line((width // 2, margin_y, width // 2, height - margin_y), fill=(255, 255, 255, 70), width=max(1, width // 1080))
    return preview


def make_shifted_srt(srt_text: str, intro_seconds: float) -> str:
    shift_ms = round(float(intro_seconds) * 1000)
    if shift_ms <= 0:
        return srt_text

    def shift_stamp(stamp: str) -> str:
        match = re.fullmatch(r"(\d{2,}):(\d{2}):(\d{2}),(\d{3})", stamp)
        if match is None:
            return stamp
        hours, minutes, seconds, milliseconds = map(int, match.groups())
        total = ((hours * 60 + minutes) * 60 + seconds) * 1000 + milliseconds + shift_ms
        hours, remainder = divmod(total, 3_600_000)
        minutes, remainder = divmod(remainder, 60_000)
        seconds, milliseconds = divmod(remainder, 1000)
        return f"{hours:02d}:{minutes:02d}:{seconds:02d},{milliseconds:03d}"

    return re.sub(
        r"(?m)^(\d{2,}:\d{2}:\d{2},\d{3}) --> (\d{2,}:\d{2}:\d{2},\d{3})$",
        lambda match: f"{shift_stamp(match.group(1))} --> {shift_stamp(match.group(2))}",
        srt_text,
    )


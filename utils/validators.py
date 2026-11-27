from pathlib import Path


VIDEO_FORMATS = {
    "mp4": "mov",
    "mov": "mov",
    "m4v": "mov",
    "mkv": "matroska",
    "webm": "matroska",
    "avi": "avi",
}


def validate_video(name: str, size: int | None, max_bytes: int | None = None) -> str:
    suffix = Path(name.replace("\\", "/")).suffix.lower().lstrip(".")
    if suffix not in VIDEO_FORMATS:
        raise ValueError("Choose an MP4, MOV, M4V, MKV, WebM, or AVI video.")
    validate_upload_size(size, max_bytes)
    return suffix


def validate_upload_size(size: int | None, max_bytes: int | None) -> None:
    if max_bytes is not None and max_bytes <= 0:
        raise ValueError("The upload size limit must be positive.")
    if size is not None and size <= 0:
        raise ValueError("The video file is empty.")
    if size is not None and max_bytes is not None and size > max_bytes:
        raise ValueError(f"The video exceeds the {max_bytes:,}-byte upload limit.")

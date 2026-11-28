import json
import os
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, replace
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from typing import BinaryIO
from uuid import UUID, uuid4

from config.settings import OUTPUT_DIR
from models.subtitle_model import Subtitle, SubtitleProject
from utils.validators import validate_upload_size


_UPLOAD_CHUNK_BYTES = 1024 * 1024


@contextmanager
def temporary_folder(root: Path, prefix: str) -> Iterator[Path]:
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root, prefix=prefix) as folder:
        yield Path(folder)


def stage_upload(upload: BinaryIO, target: Path, size: int | None, max_bytes: int | None) -> None:
    """Write a blocking binary stream to a temporary file in bounded chunks."""
    validate_upload_size(size, max_bytes)
    if upload.seekable():
        upload.seek(0)

    written = 0
    with open(target, "xb", opener=lambda path, flags: os.open(path, flags, 0o600)) as destination:
        while chunk := upload.read(_UPLOAD_CHUNK_BYTES):
            written += len(chunk)
            validate_upload_size(written, max_bytes)
            if size is not None and written > size:
                raise ValueError("The upload size differs from the declared size.")
            destination.write(chunk)

    if size is not None and written != size:
        raise ValueError("The upload ended before the declared size was reached.")
    validate_upload_size(written, max_bytes)


def new_project(
    name: str, subtitles: tuple[Subtitle, ...], source_language: str | None = None
) -> SubtitleProject:
    return SubtitleProject(uuid4().hex, display_filename(name), datetime.now(timezone.utc), subtitles, source_language)


def display_filename(name: str) -> str:
    return Path(name.replace("\\", "/")).name


def subtitle_filename(project: SubtitleProject) -> str:
    stem = Path(project.name).stem
    return f"{stem}.km.srt" if project.source_language else f"{stem}.srt"


def save_project(project: SubtitleProject, output_dir: Path = OUTPUT_DIR) -> SubtitleProject:
    path = _project_path(project.id, output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    data = asdict(project)
    data["created_at"] = project.created_at.isoformat()
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=output_dir, delete=False) as handle:
        temp = Path(handle.name)
        try:
            json.dump(data, handle, ensure_ascii=False, indent=2)
            handle.close()
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)
    return project


def update_project(project: SubtitleProject, subtitles: tuple[Subtitle, ...]) -> SubtitleProject:
    return save_project(replace(project, subtitles=subtitles))


def load_project(project_id: str, output_dir: Path = OUTPUT_DIR) -> SubtitleProject:
    path = _project_path(project_id, output_dir)
    stat = path.stat()
    return _read_project(path, stat.st_ino, stat.st_mtime_ns, stat.st_size)


@lru_cache(maxsize=64)
def _read_project(path: Path, inode: int, modified: int, size: int) -> SubtitleProject:
    data = json.loads(path.read_text(encoding="utf-8"))
    return SubtitleProject(
        id=path.stem,
        name=data["name"],
        created_at=datetime.fromisoformat(data["created_at"]),
        source_language=data.get("source_language"),
        subtitles=tuple(Subtitle(**cue) for cue in data["subtitles"]),
        sample_video=data.get("sample_video", False),
    )


def normalize_renamed_filename(current_name: str, new_name: str) -> str:
    cleaned = display_filename(new_name).strip()
    if not cleaned:
        raise ValueError("Enter a movie name.")
    original_suffix = Path(current_name).suffix
    if original_suffix and not Path(cleaned).suffix:
        cleaned = f"{cleaned}{original_suffix}"
    return cleaned


def rename_project(project_id: str, new_name: str, output_dir: Path = OUTPUT_DIR) -> SubtitleProject:
    project = load_project(project_id, output_dir)
    updated_name = normalize_renamed_filename(project.name, new_name)
    return save_project(replace(project, name=updated_name), output_dir)


def delete_project(project_id: str, output_dir: Path = OUTPUT_DIR) -> None:
    path = _project_path(project_id, output_dir)
    path.unlink(missing_ok=True)
    videos_dir = output_dir / "videos"
    if videos_dir.is_dir():
        for video in videos_dir.glob(f"{project_id}.*"):
            video.unlink(missing_ok=True)
    dubbed = output_dir / "dubbed" / f"{project_id}.km.mp4"
    dubbed.unlink(missing_ok=True)


def list_projects(output_dir: Path = OUTPUT_DIR) -> list[SubtitleProject]:
    projects = []
    for path in output_dir.glob("*.json"):
        try:
            projects.append(load_project(path.stem, output_dir))
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return sorted(projects, key=lambda project: project.created_at, reverse=True)


def _project_path(project_id: str, output_dir: Path) -> Path:
    if UUID(project_id).hex != project_id:
        raise ValueError("Invalid subtitle project ID.")
    return output_dir / f"{project_id}.json"

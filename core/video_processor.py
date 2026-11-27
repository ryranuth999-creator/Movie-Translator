from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

from config.settings import TEMP_DIR, TRANSLATION_PROMPT, UPLOAD_DIR, Settings
from core.audio_extractor import extract_audio, get_video_duration
from core.speech_recognition import recognize_speech
from core.translator import translate_subtitles
from models.subtitle_model import SubtitleProject
from services.gemini_service import GeminiService
from utils.file_manager import new_project, save_project, stage_upload, temporary_folder
from utils.validators import validate_video


@dataclass(frozen=True)
class PreparedVideo:
    video_path: Path
    audio_path: Path
    duration_seconds: float


@contextmanager
def prepare_video(
    source: Path | BinaryIO,
    *,
    name: str | None = None,
    size: int | None = None,
    ffmpeg_binary: str | None = None,
    max_upload_bytes: int | None = None,
    timeout: float | None = None,
    work_root: Path | None = None,
    report: Callable[[str, float, str], None] | None = None,
) -> Iterator[PreparedVideo]:
    """Validate a local movie or stage an upload and keep its WAV alive inside the context."""
    if timeout is not None and timeout <= 0:
        raise ValueError("The FFmpeg timeout must be positive.")

    with ExitStack() as stack:
        if isinstance(source, Path):
            video = source.resolve()
            if not video.is_file():
                raise ValueError("Choose an existing movie file.")
            suffix = validate_video(name or source.name, video.stat().st_size, max_upload_bytes)
        else:
            if not name:
                raise ValueError("Provide a filename for the uploaded video.")
            suffix = validate_video(name, size, max_upload_bytes)
            upload_dir = stack.enter_context(temporary_folder(UPLOAD_DIR, "movie-"))
            video = upload_dir / f"source.{suffix}"
            stage_upload(source, video, size, max_upload_bytes)

        if report:
            report("validate", 0.0, "Checking the movie format, tracks, and duration")
        duration = get_video_duration(video, suffix, ffmpeg_binary, timeout=timeout)
        if report:
            report("audio", 0.0, "FFmpeg is extracting the first audio track")
        audio_dir = stack.enter_context(temporary_folder(work_root or TEMP_DIR, "audio-"))
        audio = extract_audio(video, audio_dir, suffix, ffmpeg_binary, timeout=timeout)
        yield PreparedVideo(video, audio, duration)


def process_video(
    upload: BinaryIO,
    name: str,
    size: int,
    language: str | None,
    settings: Settings,
    report: Callable[[float, str], None],
) -> SubtitleProject:
    validate_video(name, size)
    if not settings.gemini_api_key and language != "km":
        raise ValueError("Add a Gemini API key in Settings or choose Khmer for transcription.")

    report(0.1, "Extracting audio with FFmpeg…")
    with prepare_video(upload, name=name, size=size, ffmpeg_binary=settings.ffmpeg_binary) as movie:
        report(0.25, "Transcribing dialogue with Whisper…")
        subtitles, detected_language = recognize_speech(movie.audio_path, settings, language)

    if detected_language != "km":
        report(0.55, "Translating dialogue into Khmer…")
        prompt = TRANSLATION_PROMPT.read_text(encoding="utf-8")
        service = GeminiService(settings.gemini_api_key, settings.gemini_model, prompt)
        try:
            subtitles = translate_subtitles(
                subtitles,
                detected_language,
                service.translate,
                lambda fraction: report(0.55 + 0.4 * fraction, "Translating dialogue into Khmer…"),
            )
        finally:
            service.close()

    project = save_project(new_project(name, subtitles, detected_language))
    report(1.0, "Khmer subtitles are ready.")
    return project

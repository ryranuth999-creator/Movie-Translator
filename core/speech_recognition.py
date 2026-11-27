from collections.abc import Callable
from pathlib import Path

from config.settings import Settings
from models.subtitle_model import ChineseSubtitleSegment, Subtitle
from services.whisper_service import DEFAULT_CHUNK_SECONDS, WhisperError, transcribe


def recognize_mandarin(
    audio: Path,
    *,
    model_name: str = "small",
    device: str = "cpu",
    chunk_seconds: int = DEFAULT_CHUNK_SECONDS,
) -> tuple[ChineseSubtitleSegment, ...]:
    """Recognize Mandarin dialogue and return numbered, timed segments."""
    segments, language = transcribe(audio, model_name, device, "zh", chunk_seconds=chunk_seconds)
    if language != "zh":
        raise WhisperError("Choose a multilingual Whisper model for Mandarin, such as small, medium, or large-v3.")
    if not segments:
        raise WhisperError("Whisper found no speech segments. Try audio with clear Mandarin dialogue.")
    return tuple(
        ChineseSubtitleSegment(number, segment.start, segment.end, segment.text)
        for number, segment in enumerate(segments, start=1)
    )


def recognize_speech(
    audio: Path, settings: Settings, language: str | None, *, report: Callable[[float], None] | None = None,
) -> tuple[tuple[Subtitle, ...], str]:
    segments, detected_language = transcribe(
        audio, settings.whisper_model, settings.whisper_device, language, report=report,
    )
    subtitles = []
    for segment in segments:
        line = segment.text.strip()
        if not line:
            continue
        start_ms = max(0, round(segment.start * 1000))
        end_ms = max(start_ms + 1, round(segment.end * 1000))
        subtitles.append(Subtitle(start_ms, end_ms, line, line))
    if not subtitles:
        raise ValueError("Whisper detected no speech. Try a video with clear dialogue.")
    return tuple(subtitles), detected_language

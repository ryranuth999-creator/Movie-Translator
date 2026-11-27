from pathlib import Path

from services.ffmpeg_service import extract_wav, probe_duration
from utils.validators import VIDEO_FORMATS


def get_video_duration(
    video: Path, suffix: str, binary: str | None = None, *, timeout: float | None = None
) -> float:
    return probe_duration(video, VIDEO_FORMATS[suffix], binary, timeout=timeout)


def extract_audio(
    video: Path, destination: Path, suffix: str, binary: str | None = None, *, timeout: float | None = None
) -> Path:
    audio = destination / "audio.wav"
    extract_wav(video, audio, VIDEO_FORMATS[suffix], binary, timeout=timeout)
    return audio

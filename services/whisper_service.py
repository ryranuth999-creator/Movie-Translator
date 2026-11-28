from __future__ import annotations

import ctypes
import sys
import wave
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from functools import lru_cache
from math import isfinite
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from faster_whisper import WhisperModel
    from faster_whisper.transcribe import Segment


_SAMPLE_RATE = 16_000
_CONTEXT_SECONDS = 3
DEFAULT_CHUNK_SECONDS = 120
_COMPUTE_TYPES = {"cpu": "int8", "cuda": "float16", "auto": "default"}


class WhisperError(RuntimeError):
    """The audio could not be transcribed with Faster-Whisper."""


@dataclass(frozen=True)
class SpeechSegment:
    start: float
    end: float
    text: str


@dataclass(frozen=True)
class _WindowSegment(SpeechSegment):
    continues_left: bool = False
    continues_right: bool = False


def _preload_venv_cuda_libs() -> None:
    """Load pip-installed NVIDIA cuBLAS/cuDNN shared libraries so CTranslate2 finds them without LD_LIBRARY_PATH."""
    nvidia_root = Path(sys.prefix) / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages" / "nvidia"
    if not nvidia_root.is_dir():
        return
    for pattern in ("cublas/lib/libcublasLt.so.12", "cublas/lib/libcublas.so.12", "cudnn/lib/libcudnn*.so.9"):
        for lib_path in sorted(nvidia_root.glob(pattern)):
            try:
                ctypes.CDLL(str(lib_path), mode=ctypes.RTLD_GLOBAL)
            except OSError:
                continue


@lru_cache(maxsize=1)
def load_model(model_name: str, device: str) -> WhisperModel:
    try:
        from ctranslate2 import get_cuda_device_count
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise WhisperError("Install faster-whisper and its dependencies before transcribing audio.") from exc

    if device in {"cuda", "auto"}:
        _preload_venv_cuda_libs()

    if device == "cuda":
        try:
            available = get_cuda_device_count()
        except RuntimeError as exc:
            raise WhisperError("Could not initialize CUDA. Check the NVIDIA driver and CUDA libraries.") from exc
        if not available:
            raise WhisperError("No NVIDIA CUDA device is available. Choose device='cpu' or configure CUDA.")

    try:
        return WhisperModel(model_name, device=device, compute_type=_COMPUTE_TYPES[device])
    except Exception as exc:
        # The loader can fail in the model cache, during download, or in CTranslate2 initialization.
        raise WhisperError(
            f"Could not load Whisper model {model_name!r} on {device}. Check the model name, "
            "network access for the first download, and the selected device's runtime."
        ) from exc


def transcribe(
    audio: Path,
    model_name: str,
    device: str,
    language: str | None,
    *,
    chunk_seconds: int = DEFAULT_CHUNK_SECONDS,
    report: Callable[[float], None] | None = None,
) -> tuple[list[SpeechSegment], str]:
    """Transcribe a PCM WAV in bounded windows, with timestamps relative to the full file."""
    if not model_name.strip():
        raise WhisperError("Choose a Whisper model such as small, medium, or large-v3.")
    if device not in _COMPUTE_TYPES:
        raise WhisperError("Choose 'cpu' or 'cuda' for Whisper, or 'auto' to let CTranslate2 select a device.")
    if type(chunk_seconds) is not int or chunk_seconds < 1:
        raise WhisperError("Whisper chunk length must be a positive whole number of seconds.")

    try:
        with wave.open(str(audio), "rb") as wav:
            if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (_SAMPLE_RATE, 1, 2):
                raise WhisperError("Whisper requires an uncompressed 16 kHz mono, 16-bit PCM WAV.")
            if not wav.getnframes():
                raise WhisperError("The WAV contains no audio samples.")
            model = load_model(model_name, device)
            return _transcribe_windows(wav, model, device, language, chunk_seconds, report)
    except (OSError, EOFError, wave.Error) as exc:
        raise WhisperError("Could not read the WAV file. Check that the file exists and is a valid PCM WAV.") from exc


def _detect_movie_language(wav: wave.Wave_read, model: WhisperModel) -> str | None:
    """Sample multiple offsets across the movie to detect the spoken language accurately before transcribing."""
    detect = getattr(model, "detect_language", None)
    if not callable(detect):
        return None
    import numpy as np

    total_frames = wav.getnframes()
    if total_frames < _SAMPLE_RATE:
        return None

    sample_frames = min(total_frames, 30 * _SAMPLE_RATE)
    if total_frames <= sample_frames:
        offsets = (0,)
    else:
        max_start = total_frames - sample_frames
        offsets = tuple(sorted({int(max_start * frac) for frac in (0.15, 0.45, 0.75)}))

    scores: dict[str, float] = {}
    for offset in offsets:
        wav.setpos(offset)
        pcm = wav.readframes(sample_frames)
        if len(pcm) != 2 * sample_frames:
            continue
        samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
        try:
            result = detect(
                samples,
                vad_filter=True,
                vad_parameters={"threshold": 0.45, "min_silence_duration_ms": 300},
                language_detection_segments=2,
            )
            if not isinstance(result, tuple) or len(result) < 2:
                continue
            lang, prob = result[0], result[1]
            if not isinstance(lang, str) or not isinstance(prob, (int, float)):
                continue
            if lang != "km" and prob >= 0.45:
                scores[lang] = scores.get(lang, 0.0) + float(prob)
        except Exception:
            continue

    if not scores:
        return None
    best_lang, best_score = max(scores.items(), key=lambda item: item[1])
    return best_lang if best_score >= 0.55 else None


def _transcribe_windows(
    wav: wave.Wave_read, model: WhisperModel, device: str, language: str | None, chunk_seconds: int,
    report: Callable[[float], None] | None,
) -> tuple[list[SpeechSegment], str]:
    import numpy as np

    total_frames = wav.getnframes()
    chunk_frames = chunk_seconds * _SAMPLE_RATE
    context_frames = min(_CONTEXT_SECONDS * _SAMPLE_RATE, chunk_frames // 4)
    duration = total_frames / _SAMPLE_RATE
    result: list[_WindowSegment] = []
    detected_language = language or _detect_movie_language(wav, model)

    for start in range(0, total_frames, chunk_frames):
        end = min(start + chunk_frames, total_frames)
        read_start = max(0, start - context_frames)
        read_end = min(total_frames, end + context_frames)
        wav.setpos(read_start)
        pcm = wav.readframes(read_end - read_start)
        if len(pcm) != 2 * (read_end - read_start):
            raise WhisperError("The WAV ended before all declared audio samples could be read.")
        samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32)
        samples /= 32768.0
        try:
            segments, info = model.transcribe(
                samples,
                language=detected_language,
                task="transcribe",
                beam_size=2 if device == "cpu" else 5,
                condition_on_previous_text=False,
                no_speech_threshold=0.75,
                log_prob_threshold=-1.2,
                compression_ratio_threshold=2.2,
                hallucination_silence_threshold=1.0,
                vad_filter=True,
                vad_parameters={"threshold": 0.35, "min_silence_duration_ms": 300, "speech_pad_ms": 250},
                word_timestamps=True,
            )
            window = list(
                _owned_segments(segments, read_start / _SAMPLE_RATE, start / _SAMPLE_RATE, end / _SAMPLE_RATE, duration)
            )
        except Exception as exc:
            # Faster-Whisper may report an inference failure while its segment iterator is consumed.
            location = start / _SAMPLE_RATE
            raise WhisperError(
                f"Whisper transcription failed near {location:g} seconds on {device}. "
                "Check available memory and the device runtime, or try a smaller model."
            ) from exc
        if window:
            prob = getattr(info, "language_probability", 1.0)
            total_chars = sum(len(item.text.strip()) for item in window)
            # Only lock auto-detected language once Whisper has a confident, non-trivial speech window.
            if detected_language is None:
                if prob >= 0.65 and total_chars >= 8 and info.language != "km":
                    detected_language = info.language
            _append_window(result, window)
        if report:
            report(end / total_frames)

    if detected_language is None and language is None:
        detected_language = "auto"

    result.sort(key=lambda segment: segment.start)
    segments = [SpeechSegment(cue.start, cue.end, cue.text.strip()) for cue in result]
    return _remove_overlapping_duplicates(segments), detected_language or ""


def _owned_segments(
    segments: Iterable[Segment], offset: float, start: float, end: float, duration: float
) -> Iterator[_WindowSegment]:
    for segment in segments:
        first = offset + segment.start
        last = offset + segment.end
        if not (isfinite(first) and isfinite(last)) or last <= start or first >= end:
            continue
        text = segment.text
        continues_left = continues_right = False
        if first < start or last > end:
            if segment.words:
                # Both windows hear the boundary. Each word belongs to the window containing its midpoint.
                words = [
                    (index, word) for index, word in enumerate(segment.words)
                    if start <= offset + (word.start + word.end) / 2 < end
                ]
                if not words:
                    continue
                first = offset + words[0][1].start
                last = offset + words[-1][1].end
                continues_left = words[0][0] > 0
                continues_right = words[-1][0] < len(segment.words) - 1
                if continues_left or continues_right:
                    text = "".join(word.word for _, word in words)
            elif not start <= (first + last) / 2 < end:
                continue
        first, last = max(0.0, first), min(duration, last)
        if text.strip() and first < last:
            yield _WindowSegment(float(first), float(last), text, continues_left, continues_right)


def _append_window(result: list[_WindowSegment], window: list[_WindowSegment]) -> None:
    first = window[0]
    if result and result[-1].continues_right and first.continues_left:
        previous = result[-1]
        gap = first.start - previous.end
        # Both recognitions must have crossed the boundary and their retained words must be adjacent.
        if -0.15 <= gap <= 0.5:
            result[-1] = _WindowSegment(
                previous.start, max(previous.end, first.end), previous.text.rstrip() + first.text,
                previous.continues_left, first.continues_right,
            )
            result.extend(window[1:])
            return
    result.extend(window)


def _remove_overlapping_duplicates(segments: list[SpeechSegment]) -> list[SpeechSegment]:
    result: list[SpeechSegment] = []
    repeat_run = 0
    for segment in segments:
        # Drop sub-80 ms micro-glitches and undecodable mojibake replacement artifacts.
        if (segment.end - segment.start) < 0.08 or "\ufffd" in segment.text:
            continue
        if result and result[-1].text == segment.text:
            previous = result[-1]
            overlap = min(previous.end, segment.end) - max(previous.start, segment.start)
            if overlap >= 0.5 * min(previous.end - previous.start, segment.end - segment.start):
                continue
            # Suppress Whisper hallucination loops (same phrase repeated 3+ times consecutively).
            repeat_run += 1
            if repeat_run >= 2:
                continue
        else:
            repeat_run = 0
        result.append(segment)
    return result

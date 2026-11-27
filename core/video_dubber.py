from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, replace
from hashlib import sha256
import io
from math import ceil
from pathlib import Path
from threading import Lock
from typing import BinaryIO
import wave

import av
import numpy as np

from config.settings import TEMP_DIR, Settings
from core.audio_extractor import get_video_duration
from models.subtitle_model import Subtitle
from services.ffmpeg_service import FFmpegError, mux_dubbed_video, normalize_audio_wav
from services.tts_service import EdgeTTSService, GeminiTTSService, TTSError, is_edge_voice
from utils.file_manager import stage_upload, temporary_folder
from utils.validators import validate_video


_DUB_SAMPLE_RATE = 24_000
_ANALYSIS_SAMPLE_RATE = 16_000
_FEMALE_PITCH_HZ = 168.0
_FEMALE_VOICE = "km-KH-SreymomNeural"
_MALE_VOICE = "km-KH-PisethNeural"
_FEMALE_CHARACTER_PROFILES = (
    "km-KH-SreymomNeural",
    "km-KH-SreymomNeural|+12Hz|+3%",
    "km-KH-SreymomNeural|-10Hz|-3%",
)
_MALE_CHARACTER_PROFILES = (
    "km-KH-PisethNeural",
    "km-KH-PisethNeural|-12Hz|-3%",
    "km-KH-PisethNeural|+10Hz|+3%",
)
_MIN_CLUSTER_PITCH_GAP_HZ = 22.0
_MAX_TEMPO = 1.30
_DEFAULT_TTS_WORKERS = 4
_EDGE_TTS_CONCURRENCY = 4
_TARGET_CUE_RMS = 0.22
_MAX_CUE_PEAK = 0.88
_MERGE_GAP_MS = 50
_MAX_GROUP_MS = 4_000
_MAX_GROUP_CHARS = 120
_SPILLOVER_MS = 220
_CUE_GUARD_GAP_MS = 35
_MAX_NUDGE_MS = 220


def _decode_video_audio(video_path: Path, sample_rate: int = _ANALYSIS_SAMPLE_RATE) -> np.ndarray:
    """Decode the movie's first audio track to mono float32 for character pitch tracking."""
    resampler = av.AudioResampler(format="flt", layout="mono", rate=sample_rate)
    chunks: list[np.ndarray] = []
    try:
        with av.open(str(video_path)) as container:
            if not container.streams.audio:
                return np.zeros(0, dtype=np.float32)
            for frame in container.decode(audio=0):
                for resampled in resampler.resample(frame):
                    chunks.append(resampled.to_ndarray().reshape(-1))
        for resampled in resampler.resample(None):
            chunks.append(resampled.to_ndarray().reshape(-1))
    except Exception:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)


def estimate_pitch_hz(samples: np.ndarray, sample_rate: int = _ANALYSIS_SAMPLE_RATE) -> float | None:
    """Estimate median fundamental vocal pitch (Hz) for a speech slice using autocorrelation."""
    frame_len = int(sample_rate * 0.04)  # 40 ms
    hop = int(sample_rate * 0.02)  # 20 ms
    if len(samples) < frame_len:
        return None
    min_lag = max(1, int(sample_rate / 320.0))  # 320 Hz
    max_lag = min(frame_len - 1, int(sample_rate / 75.0))  # 75 Hz
    if min_lag >= max_lag:
        return None

    window = np.hanning(frame_len).astype(np.float32)
    fft_size = 1 << (2 * frame_len - 1).bit_length()
    pitches: list[float] = []

    for start in range(0, len(samples) - frame_len + 1, hop):
        frame = samples[start : start + frame_len]
        rms = float(np.sqrt(np.mean(frame * frame)))
        if rms < 0.015:
            continue
        windowed = (frame - float(np.mean(frame))) * window
        spec = np.fft.rfft(windowed, n=fft_size)
        acf = np.fft.irfft(spec * np.conj(spec), n=fft_size)[:frame_len]
        zero = float(acf[0])
        if zero <= 1e-8:
            continue
        band = acf[min_lag : max_lag + 1] / zero
        peak_idx = int(np.argmax(band))
        if float(band[peak_idx]) >= 0.35:
            pitches.append(sample_rate / (min_lag + peak_idx))

    if not pitches:
        return None
    return float(np.median(pitches))


def extract_voice_signature(samples: np.ndarray, sample_rate: int = _ANALYSIS_SAMPLE_RATE) -> tuple[float, float] | None:
    """Return (median_pitch_hz, spectral_centroid_hz) for a speech slice, or None if unvoiced."""
    pitch = estimate_pitch_hz(samples, sample_rate)
    if pitch is None:
        return None
    if len(samples) < 512:
        return (pitch, 1200.0)
    window = np.hanning(len(samples)).astype(np.float32)
    mag = np.abs(np.fft.rfft(samples * window))
    freqs = np.fft.rfftfreq(len(samples), d=1.0 / sample_rate)
    mask = (freqs >= 120.0) & (freqs <= 4000.0)
    band_mag = mag[mask]
    total = float(np.sum(band_mag))
    centroid = float(np.sum(freqs[mask] * band_mag) / total) if total > 1e-8 else 1200.0
    return (pitch, centroid)


def _cluster_gender_speakers(
    entries: list[tuple[int, float, float]],
    profiles: tuple[str, ...],
) -> dict[int, str]:
    """Cluster same-gender cues into up to len(profiles) distinct consistent character voices."""
    if not entries:
        return {}
    if len(entries) == 1:
        return {entries[0][0]: profiles[0]}

    pitches = np.array([item[1] for item in entries], dtype=np.float32)
    centroids = np.array([item[2] for item in entries], dtype=np.float32)
    pitch_span = float(np.max(pitches) - np.min(pitches))

    if pitch_span < _MIN_CLUSTER_PITCH_GAP_HZ:
        return {item[0]: profiles[0] for item in entries}

    # Choose 2 or 3 clusters based on vocal pitch spread across the movie.
    k = min(len(profiles), 3 if (pitch_span >= _MIN_CLUSTER_PITCH_GAP_HZ * 2.2 and len(entries) >= 3) else 2)
    # Normalize features: pitch is primary speaker separator, centroid refines timbre.
    p_std = max(float(np.std(pitches)), 1.0)
    c_std = max(float(np.std(centroids)), 1.0)
    feats = np.stack([(pitches - float(np.mean(pitches))) / p_std, 0.35 * (centroids - float(np.mean(centroids))) / c_std], axis=1)

    # Deterministic quantile initialization along pitch so character assignment is repeatable.
    quantiles = np.linspace(0.15, 0.85, k)
    order = np.argsort(pitches)
    centers = np.array([feats[order[min(len(order) - 1, int(q * (len(order) - 1)))]] for q in quantiles], dtype=np.float32)

    labels = np.zeros(len(entries), dtype=np.int32)
    for _ in range(12):
        dists = np.linalg.norm(feats[:, None, :] - centers[None, :, :], axis=2)
        new_labels = np.argmin(dists, axis=1).astype(np.int32)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for cid in range(k):
            members = feats[labels == cid]
            if len(members):
                centers[cid] = np.mean(members, axis=0)

    # Merge clusters whose mean pitch is within _MIN_CLUSTER_PITCH_GAP_HZ so one character isn't split.
    while True:
        unique_cids = sorted({int(c) for c in labels})
        if len(unique_cids) <= 1:
            break
        means = {cid: float(np.mean(pitches[labels == cid])) for cid in unique_cids}
        ordered_cids = sorted(unique_cids, key=means.__getitem__)
        merged = False
        for first, second in zip(ordered_cids, ordered_cids[1:]):
            if abs(means[second] - means[first]) < _MIN_CLUSTER_PITCH_GAP_HZ:
                labels[labels == second] = first
                merged = True
                break
        if not merged:
            break

    # Order clusters by frequency (most spoken character gets the primary natural profile[0]).
    unique_cids = sorted({int(c) for c in labels})
    cluster_counts = sorted(
        ((int(np.sum(labels == cid)), float(np.mean(pitches[labels == cid])), cid) for cid in unique_cids),
        key=lambda item: (-item[0], item[1]),
    )
    active_cids = [cid for count, _, cid in cluster_counts if count > 0]
    cid_to_profile = {cid: profiles[rank] for rank, cid in enumerate(active_cids)}
    return {entries[i][0]: cid_to_profile[int(labels[i])] for i in range(len(entries))}


def _assign_character_voices(
    subtitles: Sequence[Subtitle], video_path: Path, requested_voice: str
) -> list[tuple[Subtitle, str]]:
    """Track every speaking character across the movie and assign each a unique, consistent Khmer voice."""
    ordered = sorted(subtitles, key=lambda cue: cue.start_ms)
    if requested_voice != "auto":
        return [(cue, requested_voice) for cue in ordered]

    audio = _decode_video_audio(video_path)
    if not len(audio):
        return [(cue, _FEMALE_VOICE) for cue in ordered]

    female_entries: list[tuple[int, float, float]] = []
    male_entries: list[tuple[int, float, float]] = []
    pitches_by_idx: dict[int, float] = {}

    for idx, cue in enumerate(ordered):
        start_idx = max(0, int((cue.start_ms / 1000.0) * _ANALYSIS_SAMPLE_RATE))
        end_idx = min(len(audio), int((cue.end_ms / 1000.0) * _ANALYSIS_SAMPLE_RATE))
        sig = extract_voice_signature(audio[start_idx:end_idx]) if end_idx > start_idx else None
        if sig is None:
            continue
        pitch, centroid = sig
        pitches_by_idx[idx] = pitch
        if pitch >= _FEMALE_PITCH_HZ:
            female_entries.append((idx, pitch, centroid))
        else:
            male_entries.append((idx, pitch, centroid))

    voice_map: dict[int, str] = {}
    voice_map.update(_cluster_gender_speakers(female_entries, _FEMALE_CHARACTER_PROFILES))
    voice_map.update(_cluster_gender_speakers(male_entries, _MALE_CHARACTER_PROFILES))

    assigned: list[tuple[Subtitle, str, float | None]] = []
    last_voice = _FEMALE_VOICE
    for idx, cue in enumerate(ordered):
        chosen = voice_map.get(idx, last_voice)
        last_voice = chosen
        assigned.append((cue, chosen, pitches_by_idx.get(idx)))

    # Smooth isolated borderline pitch flips inside rapid same-speaker dialogue.
    smoothed: list[tuple[Subtitle, str]] = []
    for idx, (cue, chosen, pitch) in enumerate(assigned):
        if 0 < idx < len(assigned) - 1 and pitch is not None and 155.0 <= pitch <= 182.0:
            prev_cue, prev_voice, _ = assigned[idx - 1]
            next_cue, next_voice, _ = assigned[idx + 1]
            if prev_voice == next_voice and prev_voice != chosen:
                if (cue.start_ms - prev_cue.end_ms) <= 1500 and (next_cue.start_ms - cue.end_ms) <= 1500:
                    chosen = prev_voice
        smoothed.append((cue, chosen))
    return smoothed


def _group_cues_for_dubbing(voiced_cues: Sequence[tuple[Subtitle, str]]) -> list[tuple[Subtitle, str]]:
    """Merge back-to-back cues with tiny gaps from the SAME character voice into natural segments."""
    groups: list[tuple[Subtitle, str]] = []
    for cue, cue_voice in voiced_cues:
        text = " ".join(cue.text.split())
        if not text:
            continue
        if groups:
            prev, prev_voice = groups[-1]
            gap_ms = cue.start_ms - prev.end_ms
            combined_ms = max(prev.end_ms, cue.end_ms) - prev.start_ms
            combined_text = f"{prev.text} {text}"
            if (
                prev_voice == cue_voice
                and gap_ms <= _MERGE_GAP_MS
                and combined_ms <= _MAX_GROUP_MS
                and len(combined_text) <= _MAX_GROUP_CHARS
            ):
                groups[-1] = (Subtitle(prev.start_ms, max(prev.end_ms, cue.end_ms), combined_text), prev_voice)
                continue
        groups.append((Subtitle(cue.start_ms, cue.end_ms, text), cue_voice))
    return groups


@dataclass(frozen=True)
class DubJob:
    status: str
    progress: float = 0.0
    detail: str = ""
    error: str = ""
    output_path: Path | None = None


class DubbingWorker:
    """Runs Khmer video dubbing in a background thread so the UI stays responsive."""

    def __init__(self) -> None:
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="khmer-dubber")
        self._lock = Lock()
        self._jobs: dict[str, DubJob] = {}
        self._active_key: str | None = None

    def get(self, key: str) -> DubJob | None:
        with self._lock:
            return self._jobs.get(key)

    def is_busy(self) -> bool:
        with self._lock:
            return self._active_key is not None

    def start(
        self,
        key: str,
        source: Path | BinaryIO,
        name: str,
        subtitles: Sequence[Subtitle],
        output_path: Path,
        settings: Settings,
        *,
        voice: str = "auto",
        keep_background_audio: bool = True,
        crop: tuple[float, float, float, float] | None = None,
    ) -> None:
        with self._lock:
            if self._active_key is not None:
                raise ValueError("Another Khmer-dubbed video is already generating. Wait for it to finish.")
            self._active_key = key
            self._jobs[key] = DubJob(status="In progress", progress=0.02, detail="Preparing video for Khmer dubbing…")

        staged_dir: Path | None = None
        try:
            if isinstance(source, Path):
                video_input = source.resolve()
            else:
                suffix = validate_video(name, None, None)
                staged_dir = TEMP_DIR / "dub-stage" / key
                staged_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
                staged_file = staged_dir / f"source.{suffix}"
                if staged_file.exists():
                    staged_file.unlink()
                stage_upload(source, staged_file, None, None)
                video_input = staged_file
        except Exception as exc:
            self._finish(key, DubJob(status="Failed", error=str(exc)))
            self._cleanup_dir(staged_dir)
            raise

        self._executor.submit(
            self._run,
            key,
            video_input,
            name,
            tuple(subtitles),
            output_path,
            settings,
            voice,
            keep_background_audio,
            crop,
            staged_dir,
        )

    def _run(
        self,
        key: str,
        video_input: Path,
        name: str,
        subtitles: tuple[Subtitle, ...],
        output_path: Path,
        settings: Settings,
        voice: str,
        keep_background_audio: bool,
        crop: tuple[float, float, float, float] | None,
        staged_dir: Path | None,
    ) -> None:
        def report(fraction: float, detail: str) -> None:
            with self._lock:
                current = self._jobs.get(key)
                if current is not None:
                    self._jobs[key] = replace(current, progress=min(1.0, max(0.0, fraction)), detail=detail)

        try:
            result = dub_video(
                video_input,
                name,
                subtitles,
                output_path,
                settings,
                voice=voice,
                keep_background_audio=keep_background_audio,
                crop=crop,
                report=report,
            )
            self._finish(key, DubJob(status="Completed", progress=1.0, detail="Khmer-dubbed video is ready.", output_path=result))
        except (TTSError, FFmpegError, ValueError) as exc:
            self._finish(key, DubJob(status="Failed", error=str(exc)))
        except OSError:
            self._finish(
                key,
                DubJob(status="Failed", error="Could not write the dubbed video. Check disk space and folder permissions."),
            )
        except Exception:
            self._finish(key, DubJob(status="Failed", error="Could not finish generating the Khmer-dubbed video."))
        finally:
            self._cleanup_dir(staged_dir)

    def _finish(self, key: str, job: DubJob) -> None:
        with self._lock:
            self._jobs[key] = job
            if self._active_key == key:
                self._active_key = None

    @staticmethod
    def _cleanup_dir(directory: Path | None) -> None:
        if directory is None:
            return
        import shutil

        shutil.rmtree(directory, ignore_errors=True)


def dub_video(
    source: Path | BinaryIO,
    name: str,
    subtitles: Sequence[Subtitle],
    output_path: Path,
    settings: Settings,
    *,
    voice: str = "auto",
    keep_background_audio: bool = True,
    background_volume: float = 0.18,
    crop: tuple[float, float, float, float] | None = None,
    max_workers: int = _DEFAULT_TTS_WORKERS,
    cache_dir: Path | None = None,
    synthesize: Callable[[str, str], bytes] | None = None,
    report: Callable[[float, str], None] | None = None,
) -> Path:
    """Synthesize Khmer speech for timed subtitles concurrently and export a Khmer-dubbed MP4."""
    if not subtitles:
        raise ValueError("There are no Khmer subtitles to dub.")
    use_edge = is_edge_voice(voice)
    if synthesize is None and not use_edge and not settings.gemini_api_key:
        raise ValueError("Set GEMINI_API_KEY in the server environment or .env to use Gemini TTS voices.")

    tts_service: EdgeTTSService | GeminiTTSService | None = None
    cache_namespace = "edge-tts" if use_edge else settings.gemini_tts_model
    if synthesize is None:
        tts_service = EdgeTTSService() if use_edge else GeminiTTSService(settings.gemini_api_key, settings.gemini_tts_model)
        synthesize = tts_service.synthesize
        if cache_dir is None:
            cache_dir = TEMP_DIR / "tts-cache"

    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True, mode=0o700)

    try:
        with temporary_folder(TEMP_DIR, "dub-") as work_dir:
            if report:
                report(0.02, "Preparing video and tracking character voices…")
            if isinstance(source, Path):
                video_path = source.resolve()
                if not video_path.is_file():
                    raise ValueError("Choose an existing movie file.")
                suffix = validate_video(name or video_path.name, video_path.stat().st_size, None)
            else:
                suffix = validate_video(name, None, None)
                video_path = work_dir / f"source.{suffix}"
                stage_upload(source, video_path, None, None)

            duration_seconds = get_video_duration(video_path, suffix, settings.ffmpeg_binary)
            voiced_groups = _group_cues_for_dubbing(_assign_character_voices(subtitles, video_path, voice))
            if not voiced_groups:
                raise ValueError("There are no Khmer subtitles to dub.")
            ordered = [cue for cue, _ in voiced_groups]
            cue_voices = [cue_voice for _, cue_voice in voiced_groups]

            last_end_seconds = max((cue.end_ms / 1000.0 for cue in ordered), default=0.0)
            total_samples = max(1, ceil(max(duration_seconds, last_end_seconds) * _DUB_SAMPLE_RATE))
            timeline = np.zeros(total_samples, dtype=np.float32)

            total_cues = len(ordered)
            cue_wavs: dict[int, bytes] = {}
            completed_count = 0

            def cache_path_for(text: str, item_voice: str) -> Path | None:
                if cache_dir is None:
                    return None
                digest = sha256(f"{cache_namespace}\0{item_voice}\0{text.strip()}".encode("utf-8")).hexdigest()
                return cache_dir / f"{digest}.audio"

            def save_to_cache(index: int, text: str, item_voice: str, audio: bytes) -> None:
                if not audio:
                    return
                cached = cache_path_for(text, item_voice)
                if cached is None:
                    return
                temp_cache = cached.with_suffix(f".{index}.tmp")
                try:
                    temp_cache.write_bytes(audio)
                    temp_cache.replace(cached)
                finally:
                    temp_cache.unlink(missing_ok=True)

            pending: list[tuple[int, str, str]] = []
            for index, (cue, item_voice) in enumerate(voiced_groups):
                cached = cache_path_for(cue.text, item_voice)
                if cached is not None and cached.is_file():
                    cue_wavs[index] = cached.read_bytes()
                    completed_count += 1
                else:
                    pending.append((index, cue.text, item_voice))

            if report:
                report(
                    0.05 + 0.78 * (completed_count / total_cues),
                    f"Synthesizing Khmer voice ({completed_count:,} of {total_cues:,} segments)…",
                )

            if pending:
                if isinstance(tts_service, EdgeTTSService):
                    def on_edge_item(index: int, audio: bytes) -> None:
                        nonlocal completed_count
                        cue_wavs[index] = audio
                        save_to_cache(index, ordered[index].text, cue_voices[index], audio)
                        completed_count += 1
                        if report:
                            report(
                                0.05 + 0.78 * (completed_count / total_cues),
                                f"Synthesizing Khmer voice ({completed_count:,} of {total_cues:,} segments)…",
                            )

                    try:
                        tts_service.synthesize_many(
                            pending,
                            concurrency=min(_EDGE_TTS_CONCURRENCY, len(pending)),
                            on_item=on_edge_item,
                        )
                    except ExceptionGroup as group:
                        raise group.exceptions[0] from group
                else:
                    worker_count = max(1, min(max_workers, len(pending)))

                    def fetch_one(index: int, text: str, item_voice: str) -> tuple[int, bytes]:
                        audio = synthesize(text, item_voice)
                        save_to_cache(index, text, item_voice, audio)
                        return index, audio

                    if worker_count == 1:
                        for index, text, item_voice in pending:
                            _, audio = fetch_one(index, text, item_voice)
                            cue_wavs[index] = audio
                            completed_count += 1
                            if report:
                                report(
                                    0.05 + 0.78 * (completed_count / total_cues),
                                    f"Synthesizing Khmer voice ({completed_count:,} of {total_cues:,} segments)…",
                                )
                    else:
                        with ThreadPoolExecutor(max_workers=worker_count, thread_name_prefix="khmer-tts") as pool:
                            futures = [pool.submit(fetch_one, index, text, item_voice) for index, text, item_voice in pending]
                            for future in as_completed(futures):
                                index, audio = future.result()
                                cue_wavs[index] = audio
                                completed_count += 1
                                if report:
                                    report(
                                        0.05 + 0.78 * (completed_count / total_cues),
                                        f"Synthesizing Khmer voice ({completed_count:,} of {total_cues:,} segments)…",
                                    )

            if report:
                report(0.85, "Aligning Khmer voiceover timing…")

            synthesized_any = False
            cursor_end_sample = 0
            guard_samples = round((_CUE_GUARD_GAP_MS / 1000.0) * _DUB_SAMPLE_RATE)
            max_nudge_samples = round((_MAX_NUDGE_MS / 1000.0) * _DUB_SAMPLE_RATE)
            for index, cue in enumerate(ordered):
                audio_bytes = cue_wavs.get(index, b"")
                if not audio_bytes:
                    continue
                synthesized_any = True
                next_start_ms = ordered[index + 1].start_ms if index + 1 < total_cues else int(duration_seconds * 1000)
                cue_duration_ms = max(250, cue.end_ms - cue.start_ms)
                max_until_next_ms = max(250, next_start_ms - cue.start_ms - _CUE_GUARD_GAP_MS)
                target_ms = min(max_until_next_ms, cue_duration_ms + _SPILLOVER_MS)
                samples = _load_cue_samples(
                    audio_bytes,
                    work_dir / f"cue_{index}",
                    available_ms=max(250, target_ms),
                    ffmpeg_binary=settings.ffmpeg_binary,
                )
                if not len(samples):
                    continue

                samples = _apply_edge_fades(_normalize_cue_loudness(samples), _DUB_SAMPLE_RATE)

                desired_start = max(0, round((cue.start_ms / 1000.0) * _DUB_SAMPLE_RATE))
                if cursor_end_sample > desired_start:
                    overlap = cursor_end_sample - desired_start
                    if overlap <= max_nudge_samples:
                        start_sample = cursor_end_sample + guard_samples
                    else:
                        # Gently fade down the tail of the previous cue so voices never clash or double in volume.
                        fade_len = min(int(_DUB_SAMPLE_RATE * 0.04), cursor_end_sample - desired_start)
                        if fade_len > 1 and desired_start + fade_len <= len(timeline):
                            timeline[desired_start : desired_start + fade_len] *= np.linspace(
                                1.0, 0.0, fade_len, dtype=np.float32
                            )
                        if desired_start + fade_len < cursor_end_sample:
                            timeline[desired_start + fade_len : cursor_end_sample] = 0.0
                        start_sample = desired_start
                else:
                    start_sample = desired_start

                end_sample = start_sample + len(samples)
                if end_sample > len(timeline):
                    timeline = np.pad(timeline, (0, end_sample - len(timeline)))
                timeline[start_sample:end_sample] += samples
                cursor_end_sample = max(cursor_end_sample, end_sample)

            if not synthesized_any:
                raise TTSError("No Khmer speech could be synthesized. Check that the subtitles contain Khmer text.")

            if report:
                report(0.90, "Mixing Khmer voiceover track with video…")
            # Soft-limit only peaks above 0.95 instead of globally attenuating the whole movie track.
            timeline = np.where(np.abs(timeline) > 0.95, np.tanh(timeline), timeline)
            pcm = np.clip(timeline * 32767.0, -32768, 32767).astype("<i2")

            dub_wav = work_dir / "khmer_dub.wav"
            with wave.open(str(dub_wav), "wb") as wav:
                wav.setnchannels(1)
                wav.setsampwidth(2)
                wav.setframerate(_DUB_SAMPLE_RATE)
                wav.writeframes(pcm.tobytes())

            mux_dubbed_video(
                video_path,
                dub_wav,
                output_path,
                original_volume=background_volume if keep_background_audio else 0.0,
                crop=crop,
                binary=settings.ffmpeg_binary,
            )
            if report:
                report(1.0, "Khmer-dubbed video is ready.")
            return output_path
    finally:
        if tts_service is not None:
            tts_service.close()


def _decode_in_memory(audio_bytes: bytes) -> np.ndarray:
    resampler = av.AudioResampler(format="flt", layout="mono", rate=_DUB_SAMPLE_RATE)
    chunks: list[np.ndarray] = []
    with av.open(io.BytesIO(audio_bytes)) as container:
        for frame in container.decode(audio=0):
            for resampled in resampler.resample(frame):
                chunks.append(resampled.to_ndarray().reshape(-1))
    for resampled in resampler.resample(None):
        chunks.append(resampled.to_ndarray().reshape(-1))
    return np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)


def _trim_silence(samples: np.ndarray, sample_rate: int = _DUB_SAMPLE_RATE, threshold: float = 0.008) -> np.ndarray:
    """Trim leading and trailing TTS silence so voice starts right on the subtitle timestamp."""
    if not len(samples):
        return samples
    active = np.flatnonzero(np.abs(samples) >= threshold)
    if not len(active):
        return samples
    pad = int(sample_rate * 0.02)  # 20 ms natural breathing pad
    start = max(0, int(active[0]) - pad)
    end = min(len(samples), int(active[-1]) + 1 + pad)
    return samples[start:end]


def _normalize_cue_loudness(
    samples: np.ndarray,
    *,
    target_rms: float = _TARGET_CUE_RMS,
    max_peak: float = _MAX_CUE_PEAK,
) -> np.ndarray:
    """Match every Khmer voice cue to a consistent perceived loudness (RMS) with safe peak limiting."""
    if not len(samples):
        return samples
    active = samples[np.abs(samples) >= 0.01]
    if not len(active):
        return samples
    rms = float(np.sqrt(np.mean(active * active)))
    if rms <= 1e-6:
        return samples
    gain = min(4.0, max(0.25, target_rms / rms))
    leveled = samples * gain
    peak = float(np.max(np.abs(leveled)))
    if peak > max_peak:
        leveled = leveled * (max_peak / peak)
    return leveled.astype(np.float32)


def _apply_edge_fades(samples: np.ndarray, sample_rate: int = _DUB_SAMPLE_RATE) -> np.ndarray:
    """Apply short fade-in/fade-out ramps to avoid clicks or abrupt cuts."""
    if len(samples) < 64:
        return samples
    fade = min(int(sample_rate * 0.015), len(samples) // 4)
    if fade <= 1:
        return samples
    out = samples.copy()
    ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
    out[:fade] *= ramp
    out[-fade:] *= ramp[::-1]
    return out


def _load_cue_samples(
    audio_bytes: bytes,
    scratch_prefix: Path,
    *,
    available_ms: int,
    ffmpeg_binary: str | None,
) -> np.ndarray:
    samples = _trim_silence(_decode_in_memory(audio_bytes), _DUB_SAMPLE_RATE)
    duration_ms = (len(samples) / _DUB_SAMPLE_RATE) * 1000.0
    if duration_ms <= available_ms * 1.05 or not len(samples):
        return samples

    tempo = min(_MAX_TEMPO, duration_ms / available_ms)
    trimmed_wav = scratch_prefix.with_suffix(".trim.wav")
    normalized_path = scratch_prefix.with_suffix(".norm.wav")
    pcm = np.clip(samples * 32767.0, -32768, 32767).astype("<i2")
    with wave.open(str(trimmed_wav), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(_DUB_SAMPLE_RATE)
        wav.writeframes(pcm.tobytes())

    normalize_audio_wav(
        trimmed_wav,
        normalized_path,
        sample_rate=_DUB_SAMPLE_RATE,
        tempo=tempo,
        binary=ffmpeg_binary,
    )
    with wave.open(str(normalized_path), "rb") as wav:
        out_pcm = wav.readframes(wav.getnframes())
    return _trim_silence(np.frombuffer(out_pcm, dtype="<i2").astype(np.float32) / 32768.0, _DUB_SAMPLE_RATE)

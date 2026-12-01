from collections.abc import Callable, Sequence
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from hashlib import sha256
import io
from math import ceil
from pathlib import Path
from threading import Event
from time import monotonic
from typing import BinaryIO
import wave

import av
import numpy as np

from config.settings import KHMER_VOICES, OUTPUT_DIR, TEMP_DIR, Settings
from core.audio_cache import AudioCache
from core.dub_store import DubStore
from core.audio_extractor import get_video_duration
from models.subtitle_model import Subtitle
from services.ffmpeg_service import FFmpegError, mux_dubbed_video, normalize_audio_wav
from services.gemini_rate import request_pacer
from services.tts_service import EdgeTTSService, GeminiTTSService, TTSError, TTSProviderError, TTS_STYLE, is_edge_voice
from utils.file_manager import stage_upload, temporary_folder
from utils.validators import validate_video


_DUB_SAMPLE_RATE = 24_000
_ANALYSIS_SAMPLE_RATE = 16_000
_FEMALE_PITCH_HZ = 168.0
_FEMALE_VOICE = "km-KH-SreymomNeural"
_MALE_VOICE = "km-KH-PisethNeural"
_AUTO_VOICE_MODES = ("auto", "piseth-sreymom", "gemini-auto")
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
_MAX_TEMPO = 2.5
# Keep time fitting gentle. Aggressive atempo makes Khmer dialogue difficult to
# follow, especially when a translated line is longer than its source subtitle.
_MAX_HARD_TEMPO = 1.30
_GEMINI_AUTO_VOICES = dict(zip(
    (*_FEMALE_CHARACTER_PROFILES, *_MALE_CHARACTER_PROFILES),
    ("Kore", "Aoede", "Leda", "Charon", "Puck", "Orus"),
))
_TARGET_CUE_RMS = 0.22
_MAX_CUE_PEAK = 0.88
_MERGE_GAP_MS = 50
_MAX_GROUP_MS = 4_000
_MAX_GROUP_CHARS = 120
_CHARACTER_GAP_MS = 15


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
    subtitles: Sequence[Subtitle], video_path: Path, requested_voice: str,
    overrides: dict[int, str] | None = None,
    swap_auto_gender: bool = False,
) -> list[tuple[Subtitle, str]]:
    """Match recurring pitch profiles and prioritize explicit cue voice assignments."""
    overrides = overrides or {}
    if any(number < 1 or number > len(subtitles) or voice not in KHMER_VOICES
           or voice in _AUTO_VOICE_MODES for number, voice in overrides.items()):
        raise ValueError('Voice overrides require an existing cue number and a named voice.')
    indexed = sorted(enumerate(subtitles, 1), key=lambda item: (item[1].start_ms, item[1].end_ms, item[0]))
    if requested_voice not in _AUTO_VOICE_MODES or len(overrides) == len(subtitles):
        return [(cue, overrides.get(number, requested_voice)) for number, cue in indexed]
    ordered = [cue for _, cue in indexed]
    audio = _decode_video_audio(video_path)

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
    female_profiles = (_FEMALE_VOICE,) if requested_voice == "piseth-sreymom" else _FEMALE_CHARACTER_PROFILES
    male_profiles = (_MALE_VOICE,) if requested_voice == "piseth-sreymom" else _MALE_CHARACTER_PROFILES
    voice_map.update(_cluster_gender_speakers(female_entries, female_profiles))
    voice_map.update(_cluster_gender_speakers(male_entries, male_profiles))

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
    default_voices = _GEMINI_AUTO_VOICES if requested_voice == 'gemini-auto' else {}
    gender_swaps = {
        **dict(zip(_FEMALE_CHARACTER_PROFILES, _MALE_CHARACTER_PROFILES)),
        **dict(zip(_MALE_CHARACTER_PROFILES, _FEMALE_CHARACTER_PROFILES)),
        **dict(zip(("Kore", "Aoede", "Leda"), ("Charon", "Puck", "Orus"))),
        **dict(zip(("Charon", "Puck", "Orus"), ("Kore", "Aoede", "Leda"))),
    }
    result: list[tuple[Subtitle, str]] = []
    for (number, _), (cue, detected_voice) in zip(indexed, smoothed):
        if number in overrides:
            result.append((cue, overrides[number]))
            continue
        voice = default_voices.get(detected_voice, detected_voice)
        if swap_auto_gender and requested_voice in _AUTO_VOICE_MODES:
            voice = gender_swaps.get(voice, voice)
        result.append((cue, voice))
    return result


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
                and 0 <= gap_ms <= _MERGE_GAP_MS
                and combined_ms <= _MAX_GROUP_MS
                and len(combined_text) <= _MAX_GROUP_CHARS
            ):
                groups[-1] = (Subtitle(prev.start_ms, max(prev.end_ms, cue.end_ms), combined_text), prev_voice)
                continue
        groups.append((Subtitle(cue.start_ms, cue.end_ms, text), cue_voice))
    return groups


class DubbingStopped(RuntimeError):
    pass


def _check_stop(stop: Event) -> None:
    if stop.is_set():
        raise DubbingStopped


def dub_video(
    source: Path | BinaryIO,
    name: str,
    subtitles: Sequence[Subtitle],
    output_path: Path,
    settings: Settings,
    *,
    voice: str = 'auto',
    keep_background_audio: bool = True,
    background_volume: float = 0.18,
    voice_volume: float = 1.0,
    crop: tuple[float, float, float, float] | None = None,
    voice_overrides: dict[int, str] | None = None,
    swap_auto_gender: bool = False,
    max_workers: int | None = None,
    cache_dir: Path | None = None,
    synthesize: Callable[[str, str], bytes] | None = None,
    report: Callable[[float, str], None] | None = None,
    legacy_cache: Path | None = None,
    state: tuple[DubStore, str] | None = None,
    stop: Event | None = None,
    publish: Callable[[Path, Path], None] | None = None,
    work_root: Path = TEMP_DIR,
) -> Path:
    """Cache and assemble timed speech without retaining every audio segment in memory."""
    if not subtitles:
        raise ValueError('There are no Khmer subtitles to dub.')
    stop = stop or Event()
    store, job_key = state or (None, '')

    def stage(detail: str, fraction: float, eta: float | None = None) -> None:
        if store:
            store.stage(job_key, detail, eta)
        if report:
            report(fraction, detail)

    if synthesize is None and cache_dir is None:
        cache_dir = OUTPUT_DIR / '.cache' / 'tts'
        legacy_cache = legacy_cache or TEMP_DIR / 'tts-cache'
    cache = AudioCache(cache_dir) if cache_dir is not None else None
    with temporary_folder(work_root, 'dub-') as work_dir:
        stage('Preparing source and assigning voices', 0.0)
        if isinstance(source, Path):
            video_path = source.resolve()
            if not video_path.is_file():
                raise ValueError('Choose an existing movie file.')
            suffix = validate_video(name or video_path.name, video_path.stat().st_size, None)
        else:
            suffix = validate_video(name, None, None)
            video_path = work_dir / f'source.{suffix}'
            stage_upload(source, video_path, None, None)
        duration = get_video_duration(video_path, suffix, settings.ffmpeg_binary)
        voiced = _group_cues_for_dubbing(
            _assign_character_voices(subtitles, video_path, voice, voice_overrides, swap_auto_gender)
        )
        _check_stop(stop)
        edge = EdgeTTSService()
        gemini = None
        if synthesize is None and any(not is_edge_voice(item_voice) for _, item_voice in voiced):
            if not settings.gemini_api_key:
                raise ValueError('Set GEMINI_API_KEY to use Gemini TTS voices.')
            gemini = GeminiTTSService(
                settings.gemini_api_key, settings.gemini_tts_model,
                pacer=request_pacer(settings.gemini_api_key, settings.gemini_tts_model, settings.gemini_tts_rpm),
            )

        def generate(text: str, item_voice: str) -> bytes:
            _check_stop(stop)
            if synthesize is not None:
                return synthesize(text, item_voice)
            if is_edge_voice(item_voice):
                return edge.synthesize(text, item_voice)
            assert gemini is not None
            return gemini.synthesize(text, item_voice, stop=stop)

        try:
            keys, audio = _generate_segments(
                voiced, settings, max_workers if max_workers is not None else settings.tts_workers,
                cache, legacy_cache, generate, stage, store, job_key, stop,
            )
        finally:
            if gemini is not None:
                gemini.close()

        stage('Aligning Khmer speech', 1.0)
        dub_wav = work_dir / 'khmer_dub.wav'
        warnings = _render_voice_track(
            voiced, lambda index: cache.read(keys[index]) if cache else audio[keys[index]],
            duration, dub_wav, settings.ffmpeg_binary, stop,
        )
        if store:
            store.warn(job_key, warnings)
        if report and warnings:
            report(1.0, '\n'.join(warnings))
        _check_stop(stop)
        stage('Exporting MP4', 1.0)
        mux_dubbed_video(
            video_path, dub_wav, output_path, original_volume=background_volume if keep_background_audio else 0.0,
            voice_volume=voice_volume, crop=crop, binary=settings.ffmpeg_binary, publish=publish,
        )
        if report:
            report(1.0, 'Khmer-dubbed MP4 is ready')
        return output_path


def _generate_segments(
    voiced: Sequence[tuple[Subtitle, str]],
    settings: Settings,
    worker_count: int,
    cache: AudioCache | None,
    legacy_cache: Path | None,
    generate: Callable[[str, str], bytes],
    stage: Callable[..., None],
    store: DubStore | None,
    key: str,
    stop: Event,
) -> tuple[list[str], dict[str, bytes]]:
    groups: dict[str, list[int]] = {}
    keys = []
    for index, (cue, voice) in enumerate(voiced):
        # v3 avoids reusing older Edge entries that could contain the opposite
        # Khmer voice from the former cross-gender fallback behavior.
        provider = 'edge-tts:v3' if is_edge_voice(voice) else f'gemini:{settings.gemini_tts_model}:{TTS_STYLE}:wav24k:v1'
        digest = sha256(f'{provider}\0{voice}\0{cue.text}'.encode()).hexdigest()
        keys.append(digest)
        groups.setdefault(digest, []).append(index)
    if store:
        store.prepare(key, keys)

    def mark(indexes: list[int], status: str, error: str = '') -> None:
        if store:
            store.mark(key, indexes, status, error)

    def fetch(digest: str, cue: Subtitle, voice: str) -> tuple[bytes, bool]:
        def validated_generate() -> bytes:
            audio = generate(cue.text, voice)
            if audio:
                _validate_audio(audio)
            return audio

        def legacy() -> bytes | None:
            # Old Edge entries could have been voiced by the fallback voice.
            if legacy_cache is None or is_edge_voice(voice):
                return None
            old_digest = sha256(f'{settings.gemini_tts_model}\0{voice}\0{cue.text}'.encode()).hexdigest()
            try:
                audio = (legacy_cache / f'{old_digest}.audio').read_bytes()
                _validate_audio(audio)
                return audio
            except (FileNotFoundError, TTSError):
                return None

        if cache:
            return cache.load_or_create(digest, validated_generate, legacy)
        return validated_generate(), False

    memory_audio = {}
    pending = []
    completed = 0
    for digest, indexes in groups.items():
        _check_stop(stop)
        cached = cache.read(digest) if cache else None
        if cached is None:
            pending.append((digest, indexes))
            mark(indexes, 'Pending')
        else:
            completed += len(indexes)
            mark(indexes, 'Cached' if cached else 'Skipped')
    total = len(keys)
    stage('Generating Khmer speech', completed / total)
    errors = []
    provider_blocked = False
    successes = 0
    started = monotonic()
    worker_count = max(1, min(worker_count, len(pending), 8))
    next_group = iter(pending)
    running = {}

    with ThreadPoolExecutor(max_workers=worker_count, thread_name_prefix='khmer-tts') as pool:
        def refill() -> None:
            while len(running) < worker_count and not (stop.is_set() or provider_blocked):
                item = next(next_group, None)
                if item is None:
                    return
                digest, indexes = item
                cue, voice = voiced[indexes[0]]
                mark(indexes, 'Processing')
                running[pool.submit(fetch, digest, cue, voice)] = item

        refill()
        while running:
            finished, _ = wait(running, return_when=FIRST_COMPLETED)
            for future in finished:
                digest, indexes = running.pop(future)
                try:
                    data, cached = future.result()
                except (DubbingStopped, InterruptedError):
                    mark(indexes, 'Pending')
                except TTSError as exc:
                    mark(indexes, 'Failed', str(exc))
                    errors.append((indexes[0] + 1, str(exc)))
                    provider_blocked = provider_blocked or isinstance(exc, TTSProviderError)
                else:
                    if cache is None:
                        memory_audio[digest] = data
                    if not data:
                        mark(indexes, 'Skipped')
                    elif cached:
                        mark(indexes, 'Cached')
                    else:
                        mark(indexes[:1], 'Completed')
                        if len(indexes) > 1:
                            mark(indexes[1:], 'Cached')
                    completed += len(indexes)
                    successes += 1
                remaining = len(pending) - successes - len(errors)
                eta = (monotonic() - started) / successes * remaining if successes >= 2 and not provider_blocked else None
                stage('Generating Khmer speech', completed / total, eta)
            refill()
    _check_stop(stop)
    if errors:
        number, error = min(errors)
        raise TTSError(f'Segment {number} failed. {error}')
    return keys, memory_audio


def _validate_audio(audio: bytes) -> None:
    try:
        samples = _decode_in_memory(audio)
        if not len(samples) or not np.isfinite(samples).all() or not np.any(np.abs(samples) >= 0.008):
            raise ValueError('Empty or silent audio')
    except (av.error.FFmpegError, EOFError, ValueError, wave.Error) as exc:
        raise TTSError('The speech provider returned invalid or silent audio.') from exc


def _render_voice_track(
    voiced: Sequence[tuple[Subtitle, str]],
    read_audio: Callable[[int], bytes | None],
    duration: float,
    target: Path,
    ffmpeg_binary: str | None,
    stop: Event,
) -> list[str]:
    """Place every Khmer cue strictly within its original [start_ms, end_ms] slot with zero overlap."""
    timeline = np.zeros(max(1, ceil(duration * _DUB_SAMPLE_RATE)), dtype=np.float32)
    warnings: list[str] = []
    samples_per_ms = _DUB_SAMPLE_RATE / 1000.0
    char_gap = round(_CHARACTER_GAP_MS * samples_per_ms)
    cursor_end = 0
    rendered = 0

    for index, (cue, _) in enumerate(voiced):
        _check_stop(stop)
        description = f'Segment {index + 1} at {cue.start_ms / 1000:.2f}s'
        audio = read_audio(index)
        if audio is None:
            raise TTSError(f'{description} is missing or damaged. Retry to regenerate it.')
        if not audio:
            warnings.append(f'{description} had no speakable text.')
            continue

        natural_start = max(0, min(len(timeline), round(cue.start_ms * samples_per_ms)))
        natural_end = max(natural_start, min(len(timeline), round(cue.end_ms * samples_per_ms)))

        # Never speak before the original character starts, and never overlap the previous cue.
        start = max(natural_start, cursor_end)

        # Use the subtitle interval, plus any quiet gap before the next cue. This
        # gives the Khmer line room to finish naturally without speaking over the
        # next character.
        slot_end = natural_end
        has_next = index + 1 < len(voiced)
        if has_next:
            next_start = max(0, min(len(timeline), round(voiced[index + 1][0].start_ms * samples_per_ms)))
            if next_start > start:
                slot_end = min(max(slot_end, next_start), len(timeline))
            elif next_start == start and natural_end > start:
                slot_end = max(start + 1, start + (natural_end - start) // 2)
        slot_end = min(slot_end, len(timeline))

        # Leave a brief clean separation before the next character starts when space allows.
        if has_next and slot_end - start > round(0.08 * _DUB_SAMPLE_RATE):
            next_start = max(0, min(len(timeline), round(voiced[index + 1][0].start_ms * samples_per_ms)))
            if slot_end == next_start:
                slot_end = max(start + 1, slot_end - min(char_gap, (slot_end - start) // 8))

        slot_samples = slot_end - start
        if slot_samples <= 0:
            warnings.append(f'{description} had zero remaining duration inside its original timestamp window.')
            continue

        samples, tempo_used = _load_cue_samples(
            audio,
            target.parent / f'cue_{index}',
            slot_samples=slot_samples,
            ffmpeg_binary=ffmpeg_binary,
        )
        if not len(samples):
            continue

        if tempo_used > 1.02:
            warnings.append(
                f'{description} was sped up only as needed, with a maximum of {_MAX_HARD_TEMPO:.2f}×, '
                'to keep the Khmer voice understandable.'
            )

        end = start + len(samples)
        timeline[start:end] = _apply_edge_fades(_normalize_cue_loudness(samples), _DUB_SAMPLE_RATE)
        cursor_end = end
        rendered += 1

    if not rendered:
        raise TTSError('No Khmer speech fits the movie. ' + (warnings[0] if warnings else 'Check the subtitle text and timing.'))
    with wave.open(str(target), 'wb') as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(_DUB_SAMPLE_RATE)
        for offset in range(0, len(timeline), 10 * _DUB_SAMPLE_RATE):
            block = timeline[offset:offset + 10 * _DUB_SAMPLE_RATE]
            peaks = np.abs(block) > 0.88
            excess = block[peaks]
            block[peaks] = np.sign(excess) * (0.88 + 0.12 * np.tanh((np.abs(excess) - 0.88) / 0.12))
            wav.writeframesraw((block * 32767).astype('<i2').tobytes())
    return warnings


def _decode_in_memory(audio_bytes: bytes) -> np.ndarray:
    is_wav = audio_bytes.startswith(b'RIFF') and audio_bytes[8:12] == b'WAVE'
    if is_wav:
        try:
            with wave.open(io.BytesIO(audio_bytes), 'rb') as wav:
                frames = wav.getnframes()
                if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) == (1, 2, _DUB_SAMPLE_RATE):
                    pcm = wav.readframes(frames)
                    if len(pcm) != 2 * frames:
                        raise ValueError('Incomplete WAV')
                    return np.frombuffer(pcm, dtype='<i2').astype(np.float32) / 32768.0
        except wave.Error:
            pass  # FFmpeg can decode WAV codecs the standard library does not handle.
    resampler = av.AudioResampler(format="flt", layout="mono", rate=_DUB_SAMPLE_RATE)
    chunks: list[np.ndarray] = []
    with av.open(io.BytesIO(audio_bytes), format='wav' if is_wav else None) as container:
        for frame in container.decode(audio=0):
            for resampled in resampler.resample(frame):
                chunks.append(resampled.to_ndarray().reshape(-1))
    for resampled in resampler.resample(None):
        chunks.append(resampled.to_ndarray().reshape(-1))
    return np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)


def _trim_silence(samples: np.ndarray, sample_rate: int = _DUB_SAMPLE_RATE, threshold: float = 0.008) -> np.ndarray:
    """Trim leading and trailing TTS silence so voice starts immediately on the subtitle timestamp."""
    if not len(samples):
        return samples
    active = np.flatnonzero(np.abs(samples) >= threshold)
    if not len(active):
        return samples
    lead_pad = int(sample_rate * 0.005)  # 5 ms crisp onset pad
    tail_pad = int(sample_rate * 0.010)  # 10 ms natural release pad
    start = max(0, int(active[0]) - lead_pad)
    end = min(len(samples), int(active[-1]) + 1 + tail_pad)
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


def _fit_exact_length(samples: np.ndarray, max_samples: int) -> np.ndarray:
    """Guarantee samples fit strictly within max_samples without dropping the final syllable."""
    if len(samples) <= max_samples or max_samples <= 0:
        return samples[: max(0, max_samples)]
    if max_samples == 1:
        return samples[:1]
    src_positions = np.linspace(0.0, len(samples) - 1, num=max_samples, dtype=np.float64)
    return np.interp(src_positions, np.arange(len(samples), dtype=np.float64), samples).astype(np.float32)


def _load_cue_samples(
    audio_bytes: bytes,
    scratch_prefix: Path,
    *,
    slot_samples: int,
    ffmpeg_binary: str | None,
) -> tuple[np.ndarray, float]:
    """Decode, trim, and pitch-preserving time-fit TTS audio strictly inside slot_samples."""
    samples = _trim_silence(_decode_in_memory(audio_bytes), _DUB_SAMPLE_RATE)
    if not len(samples) or slot_samples <= 0:
        return samples[:0], 1.0
    if len(samples) <= slot_samples:
        return samples, 1.0

    # Slight 2% safety factor compensates for WSOLA frame rounding. The cap
    # avoids the harsh, unintelligible acceleration previously used for long cues.
    raw_tempo = len(samples) / slot_samples
    tempo = min(_MAX_HARD_TEMPO, raw_tempo * 1.02)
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
    fitted = _trim_silence(np.frombuffer(out_pcm, dtype="<i2").astype(np.float32) / 32768.0, _DUB_SAMPLE_RATE)
    if len(fitted) > slot_samples:
        # FFmpeg may return a few extra samples from resampling. Hard sample-rate
        # interpolation here used to accelerate speech without preserving pitch.
        # Trim only the tiny remainder; the caller adds a fade at the cut.
        fitted = fitted[:slot_samples]
    return fitted, raw_tempo

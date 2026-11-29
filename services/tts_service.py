import asyncio
import base64
from collections.abc import Callable, Sequence
import io
import logging
import wave
from random import uniform
from threading import Event
from time import sleep

from services.gemini_rate import QuotaExhausted, RequestPacer, daily_quota, retry_after


logger = logging.getLogger(__name__)


class TTSError(RuntimeError):
    """Khmer speech synthesis failed."""


class TTSProviderError(TTSError):
    """An account or provider error that also blocks pending synthesis."""


class TTSQuotaError(TTSProviderError):
    pass


TTS_STYLE = "natural, clear Khmer movie dubbing"
_RETRYABLE_ERRORS = {429, 500, 502, 503, 504}
_MAX_ATTEMPTS = 3
_PCM_SAMPLE_RATE = 24_000
_API_ERROR_MESSAGES = {
    400: "Gemini TTS rejected the request. Check GEMINI_API_KEY and GEMINI_TTS_MODEL in .env.",
    401: "Gemini TTS could not authenticate the API key. Check GEMINI_API_KEY in .env.",
    402: "Gemini TTS requires payment for this request. Check billing in Google AI Studio.",
    403: "Gemini TTS denied access. Check the API key and model permissions.",
    404: "Gemini could not find the selected TTS model. Check GEMINI_TTS_MODEL in .env.",
    429: "Gemini TTS rate or daily quota limit reached. Switch Khmer voice to Sreymom or Piseth (Fast, Free), or retry later.",
    500: "Gemini TTS had an internal server error. Try exporting again.",
    502: "The Gemini TTS gateway could not complete the request. Try again in a moment.",
    503: "Gemini TTS is temporarily unavailable. Try again in a moment.",
    504: "Gemini TTS timed out. Try exporting again.",
}


def is_edge_voice(voice: str) -> bool:
    return voice in ("auto", "piseth-sreymom") or voice.startswith("km-KH-")


def _has_khmer_or_latin(text: str) -> bool:
    for ch in text:
        code = ord(ch)
        if 0x1780 <= code <= 0x17FF or 0x19E0 <= code <= 0x19FF or ch.isdigit():
            return True
    return False


def _sanitize_for_edge_tts(text: str) -> str:
    """Keep only Khmer script, digits, and safe punctuation so voiceover speaks pure Khmer."""
    cleaned = text.replace("/", " ").replace("\\", " ").replace("|", " ")
    kept = []
    for ch in cleaned:
        code = ord(ch)
        if (
            0x1780 <= code <= 0x17FF
            or 0x19E0 <= code <= 0x19FF
            or ch.isdigit()
            or ch in " \t\n.,!?;:-()។៕៖ៗ"
        ):
            kept.append(ch)
    return " ".join("".join(kept).split())


def parse_edge_voice_spec(voice_spec: str) -> tuple[str, str, str]:
    """Parse 'voice|pitch|rate' into (voice, pitch, rate) for Edge TTS character profiles."""
    parts = voice_spec.split("|")
    base = parts[0].strip() or "km-KH-SreymomNeural"
    pitch = parts[1].strip() if len(parts) > 1 and parts[1].strip() else "+0Hz"
    rate = parts[2].strip() if len(parts) > 2 and parts[2].strip() else "+0%"
    return base, pitch, rate


_EDGE_FETCH_TIMEOUT = 20.0
_EDGE_PRIMARY_ATTEMPTS = 4
_EDGE_FALLBACK_ATTEMPTS = 2
_EDGE_ALT_VOICE = {
    "km-KH-SreymomNeural": "km-KH-PisethNeural",
    "km-KH-PisethNeural": "km-KH-SreymomNeural",
}


def _edge_voice_candidates(voice_spec: str) -> list[str]:
    """Build ordered Edge TTS voice specs: requested -> neutral base -> alternate Khmer voice."""
    base, pitch, rate = parse_edge_voice_spec(voice_spec)
    candidates = [voice_spec]
    if pitch != "+0Hz" or rate != "+0%":
        candidates.append(base)
    alt = _EDGE_ALT_VOICE.get(base)
    if alt and alt not in candidates:
        candidates.append(alt)
    return candidates


def _edge_text_variants(cleaned: str) -> list[str]:
    """Return ordered Khmer text variants for Edge TTS when punctuation or short phrases stall."""
    variants = [cleaned]
    plain = "".join(
        ch for ch in cleaned if ch.isalnum() or ch.isspace() or 0x1780 <= ord(ch) <= 0x17FF
    ).strip()
    if plain and plain not in variants:
        variants.append(plain)
    if plain and not plain.endswith(("។", "?", "!")):
        terminated = f"{plain}។"
        if terminated not in variants:
            variants.append(terminated)
    return variants


class EdgeTTSService:
    """Fast, free native Khmer neural TTS via Microsoft Edge Neural Voices."""

    def close(self) -> None:
        return None

    def synthesize(self, text: str, voice: str = "km-KH-SreymomNeural") -> bytes:
        try:
            results = self.synthesize_many([(0, text)], voice, concurrency=1)
        except ExceptionGroup as group:
            raise group.exceptions[0] from group
        return results[0]

    def synthesize_many(
        self,
        items: Sequence[tuple[int, str] | tuple[int, str, str]],
        voice: str = "km-KH-SreymomNeural",
        *,
        concurrency: int = 10,
        on_item: Callable[[int, bytes], None] | None = None,
    ) -> dict[int, bytes]:
        try:
            import edge_tts
        except ImportError as exc:
            raise TTSError("Install edge-tts to use Sreymom or Piseth Khmer voices.") from exc

        if not items:
            return {}
        normalized = [
            (item[0], item[1], item[2] if len(item) == 3 else voice)
            for item in items
        ]
        return asyncio.run(self._fetch_all(edge_tts, normalized, max(1, concurrency), on_item))

    async def _fetch_all(
        self,
        edge_tts_module,
        items: Sequence[tuple[int, str, str]],
        concurrency: int,
        on_item: Callable[[int, bytes], None] | None,
    ) -> dict[int, bytes]:
        from edge_tts.exceptions import NoAudioReceived

        semaphore = asyncio.Semaphore(concurrency)
        results: dict[int, bytes] = {}

        async def worker(index: int, text: str, item_voice: str) -> None:
            cleaned = _sanitize_for_edge_tts(text)
            if not cleaned or not _has_khmer_or_latin(cleaned):
                results[index] = b""
                if on_item is not None:
                    on_item(index, b"")
                return

            text_variants = _edge_text_variants(cleaned)
            voice_candidates = _edge_voice_candidates(item_voice)

            async with semaphore:
                last_error: Exception | None = None
                for v_idx, candidate_voice in enumerate(voice_candidates):
                    attempts = _EDGE_PRIMARY_ATTEMPTS if v_idx == 0 else _EDGE_FALLBACK_ATTEMPTS
                    variants_for_voice = text_variants if v_idx == 0 else text_variants[:2]
                    for candidate_text in variants_for_voice:
                        for attempt in range(attempts):
                            try:
                                audio = await asyncio.wait_for(
                                    self._fetch(edge_tts_module, candidate_text, candidate_voice),
                                    timeout=_EDGE_FETCH_TIMEOUT,
                                )
                                if not audio:
                                    raise NoAudioReceived("Empty audio")
                            except Exception as exc:
                                last_error = exc
                                if attempt < attempts - 1:
                                    await asyncio.sleep(0.6 * (2**attempt) + uniform(0.05, 0.35))
                                continue
                            results[index] = audio
                            if on_item is not None:
                                on_item(index, audio)
                            return
                logger.warning(
                    "Edge TTS failed for segment %s (%s): %s",
                    index + 1,
                    item_voice,
                    type(last_error).__name__ if last_error else "unknown",
                )
                raise TTSError(
                    "Edge TTS could not synthesize this segment after retries. "
                    "Click 'Retry failed segments' or check your internet connection."
                ) from last_error

        async with asyncio.TaskGroup() as group:
            for index, text, item_voice in items:
                group.create_task(worker(index, text, item_voice))
        return results

    @staticmethod
    async def _fetch(edge_tts_module, text: str, voice_spec: str) -> bytes:
        base_voice, pitch, rate = parse_edge_voice_spec(voice_spec)
        communicator = edge_tts_module.Communicate(text, voice=base_voice, pitch=pitch, rate=rate)
        chunks = [chunk["data"] async for chunk in communicator.stream() if chunk["type"] == "audio"]
        return b"".join(chunks)


class GeminiTTSService:
    def __init__(self, api_key: str, model: str, *, pacer: RequestPacer | None = None) -> None:
        try:
            from google import genai

            self.client = genai.Client(
                api_key=api_key,
                vertexai=False,
                http_options={"api_version": "v1beta", "timeout": 45_000},
            )
            self.interactions = self.client.interactions
            # Interactions retries even with HttpRetryOptions(attempts=1).
            # Let our shared pacer decide when a retry is safe.
            self.interactions.sdk_configuration.retry_config = None
        except ImportError as exc:
            raise TTSError("Install the backend dependencies to use Gemini TTS.") from exc
        except (ValueError, OSError) as exc:
            raise TTSError("Gemini TTS could not initialize. Check the server API key and configuration.") from exc
        self.model = model
        self.pacer = pacer

    def close(self) -> None:
        self.client.close()

    def synthesize(
        self,
        text: str,
        voice: str = "Kore",
        *,
        style: str = TTS_STYLE,
        stop: Event | None = None,
    ) -> bytes:
        from google.genai import errors
        from httpx import RequestError

        cleaned = text.strip()
        if not cleaned:
            raise TTSError("Cannot synthesize empty subtitle text.")

        for attempt in range(_MAX_ATTEMPTS):
            try:
                if self.pacer:
                    self.pacer.wait(stop)
                if stop is not None and stop.is_set():
                    raise InterruptedError
                interaction = self.interactions.create(
                    model=self.model,
                    input=[{
                        "type": "user_input",
                        "content": [{
                            "type": "text",
                            "text": cleaned,
                            "annotations": [{
                                "type": "speech_metadata",
                                "style": style,
                            }],
                        }],
                    }],
                    response_format={"type": "audio"},
                    generation_config={
                        "speech_config": [{"voice": voice}],
                    },
                    store=False,
                    automatic_continuation=False,
                    timeout=45.0,
                )
                audio = getattr(interaction, "output_audio", None)
                raw = getattr(audio, "data", None)
                if not raw:
                    raise TTSError("Gemini TTS returned no audio data. Try again.")
                payload = base64.b64decode(raw, validate=True) if isinstance(raw, str) else bytes(raw)
                if not payload:
                    raise TTSError("Gemini TTS returned empty audio. Try again.")
                return _ensure_wav(payload)
            except (TTSError, InterruptedError):
                raise
            except QuotaExhausted as exc:
                raise TTSQuotaError(_API_ERROR_MESSAGES[429]) from exc
            except (ValueError, TypeError) as exc:
                raise TTSError("Gemini TTS returned unusable audio data. Try again.") from exc
            except Exception as exc:
                code = _extract_status_code(exc, errors.APIError)
                network_error = (
                    isinstance(exc, (RequestError, TimeoutError))
                    or isinstance(exc.__cause__, (RequestError, TimeoutError))
                    or type(exc).__name__ in {"APIConnectionError", "APITimeoutError"}
                )
                delay = max((4 if code == 429 else 1) * 2**attempt + uniform(0, 0.5), retry_after(exc))
                if code == 429:
                    if daily_quota(exc) or delay > 60:
                        if self.pacer:
                            self.pacer.defer(max(delay, 60) if not daily_quota(exc) else max(delay, 3600))
                        raise TTSQuotaError(f"{_API_ERROR_MESSAGES[429]} (HTTP 429)") from exc
                    if self.pacer:
                        self.pacer.defer(delay)
                if (code in _RETRYABLE_ERRORS or network_error) and attempt < _MAX_ATTEMPTS - 1 and delay <= 60:
                    if code != 429 or not self.pacer:
                        if stop is not None:
                            stop.wait(delay)
                        else:
                            sleep(delay)
                    continue
                if code == 429:
                    raise TTSQuotaError(f"{_API_ERROR_MESSAGES[429]} (HTTP 429)") from exc
                if code is not None:
                    message = _API_ERROR_MESSAGES.get(code, "Gemini TTS could not generate speech.")
                    if code in (401, 402, 403, 404):
                        raise TTSProviderError(f"{message} (HTTP {code})") from exc
                    raise TTSError(f"{message} (HTTP {code})") from exc
                if network_error:
                    raise TTSError("Could not connect to Gemini TTS. Check your internet connection.") from exc
                raise TTSError("Gemini TTS could not generate speech. Try Sreymom or Piseth (Fast, Free) instead.") from exc


def _extract_status_code(exc: Exception, api_error_type: type) -> int | None:
    if isinstance(exc, api_error_type) and isinstance(exc.code, int):
        return exc.code
    for attr in ("status_code", "code"):
        value = getattr(exc, attr, None)
        if isinstance(value, int):
            return value
    raw = getattr(exc, "raw_response", None)
    status = getattr(raw, "status_code", None)
    return status if isinstance(status, int) else None


def _ensure_wav(payload: bytes) -> bytes:
    if payload[:4] == b"RIFF" and payload[8:12] == b"WAVE":
        return payload
    if len(payload) % 2:
        raise ValueError("Incomplete PCM sample.")
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(_PCM_SAMPLE_RATE)
        wav.writeframes(payload)
    return buffer.getvalue()

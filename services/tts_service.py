import asyncio
import base64
from collections.abc import Callable, Sequence
import io
import wave
from random import uniform
from time import sleep


class TTSError(RuntimeError):
    """Khmer speech synthesis failed."""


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
    return voice == "auto" or voice.startswith("km-KH-")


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


def _alternate_edge_voice(voice_spec: str) -> str | None:
    base, pitch, rate = parse_edge_voice_spec(voice_spec)
    if base == "km-KH-PisethNeural":
        return f"km-KH-SreymomNeural|{pitch}|{rate}" if (pitch != "+0Hz" or rate != "+0%") else "km-KH-SreymomNeural"
    if base == "km-KH-SreymomNeural":
        return f"km-KH-PisethNeural|{pitch}|{rate}" if (pitch != "+0Hz" or rate != "+0%") else "km-KH-PisethNeural"
    return None


class EdgeTTSService:
    """Fast, free native Khmer neural TTS via Microsoft Edge Neural Voices."""

    def close(self) -> None:
        return None

    def synthesize(self, text: str, voice: str = "km-KH-SreymomNeural") -> bytes:
        results = self.synthesize_many([(0, text)], voice, concurrency=1)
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
            voices_to_try = [item_voice]
            if alt := _alternate_edge_voice(item_voice):
                voices_to_try.append(alt)
            plain = "".join(ch for ch in cleaned if ch.isalnum() or ch.isspace() or 0x1780 <= ord(ch) <= 0x17FF).strip()
            text_variants = [cleaned] if (not plain or plain == cleaned) else [cleaned, plain]

            async with semaphore:
                last_error: Exception | None = None
                for candidate_text in text_variants:
                    for current_voice in voices_to_try:
                        for attempt in range(_MAX_ATTEMPTS):
                            try:
                                audio = await self._fetch(edge_tts_module, candidate_text, current_voice)
                                if audio:
                                    results[index] = audio
                                    if on_item is not None:
                                        on_item(index, audio)
                                    return
                                last_error = NoAudioReceived("Empty audio")
                            except NoAudioReceived as exc:
                                last_error = exc
                                if attempt < _MAX_ATTEMPTS - 1:
                                    await asyncio.sleep(0.35 * (attempt + 1) + uniform(0, 0.2))
                                    continue
                                break
                            except Exception as exc:
                                last_error = exc
                                if attempt < _MAX_ATTEMPTS - 1:
                                    await asyncio.sleep(0.5 * (attempt + 1) + uniform(0, 0.25))
                                    continue
                                raise TTSError(
                                    "Could not reach Edge TTS to synthesize Khmer voice. Check your network or try again."
                                ) from last_error

                # Only skip if every voice and text variant returned NoAudioReceived for this cue.
                results[index] = b""
                if on_item is not None:
                    on_item(index, b"")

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
    def __init__(self, api_key: str, model: str) -> None:
        try:
            from google import genai

            self.client = genai.Client(
                api_key=api_key,
                vertexai=False,
                http_options={"api_version": "v1beta", "timeout": 30_000},
            )
        except ImportError as exc:
            raise TTSError("Install the backend dependencies to use Gemini TTS.") from exc
        except (ValueError, OSError) as exc:
            raise TTSError("Gemini TTS could not initialize. Check the server API key and configuration.") from exc
        self.model = model

    def close(self) -> None:
        self.client.close()

    def synthesize(
        self,
        text: str,
        voice: str = "Kore",
        *,
        style: str = "natural, clear Khmer movie dubbing",
    ) -> bytes:
        from google.genai import errors
        from httpx import RequestError

        cleaned = text.strip()
        if not cleaned:
            raise TTSError("Cannot synthesize empty subtitle text.")

        for attempt in range(_MAX_ATTEMPTS):
            try:
                interaction = self.client.interactions.create(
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
                    timeout=30.0,
                )
                audio = getattr(interaction, "output_audio", None)
                raw = getattr(audio, "data", None)
                if not raw:
                    raise TTSError("Gemini TTS returned no audio data. Try again.")
                payload = base64.b64decode(raw) if isinstance(raw, str) else bytes(raw)
                if not payload:
                    raise TTSError("Gemini TTS returned empty audio. Try again.")
                return _ensure_wav(payload)
            except TTSError:
                raise
            except RequestError as exc:
                raise TTSError("Could not connect to Gemini TTS. Check your internet connection.") from exc
            except (ValueError, TypeError) as exc:
                raise TTSError("Gemini TTS returned unusable audio data. Try again.") from exc
            except Exception as exc:
                code = _extract_status_code(exc, errors.APIError)
                if code == 429 and "per day" in str(exc).lower():
                    raise TTSError(f"{_API_ERROR_MESSAGES[429]} (HTTP 429)") from exc
                if code in _RETRYABLE_ERRORS and attempt < _MAX_ATTEMPTS - 1:
                    sleep(2**attempt + uniform(0, 0.5))
                    continue
                if code is not None:
                    message = _API_ERROR_MESSAGES.get(code, "Gemini TTS could not generate speech.")
                    raise TTSError(f"{message} (HTTP {code})") from exc
                if "connection" in type(exc).__name__.lower():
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
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(_PCM_SAMPLE_RATE)
        wav.writeframes(payload)
    return buffer.getvalue()

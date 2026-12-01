import json
from random import uniform
from time import sleep

from services.gemini_rate import QuotaExhausted, daily_quota, request_pacer, retry_after


class GeminiError(RuntimeError):
    pass


class GeminiResponseError(GeminiError):
    pass


_RESPONSE_SCHEMA = {
    "type": "array",
    "items": {
        "type": "object",
        "properties": {"id": {"type": "integer"}, "text": {"type": "string"}},
        "required": ["id", "text"],
    },
}

_KHMER_REPAIR_INSTRUCTION = (
    "Repair the rejected translations for the requested cue IDs. "
    "Translate from the original dialogue for each cue. The previous_translations field contains "
    "rejected model output and is provided only to show what needs correction. Replace foreign-script "
    "words or fragments with natural Khmer. Render names, initials and acronyms phonetically in Khmer "
    "when they should be spoken. Use scene context to preserve who did what, relationships, honorifics, "
    "negation, and idiomatic meaning. Correct a likely speech-recognition homophone only when the context "
    "strongly supports it; do not invent details. Preserve every amount, decimal, currency, and magnitude exactly; "
    "interpret Chinese 元/块, 角/毛, 分, 万, and 亿 correctly, and never convert or round money. "
    "Write amounts clearly for spoken Khmer. Keep at least one Khmer letter for each spoken line, "
    "including short or incomplete utterances. Preserve the meaning, and keep the same cue IDs."
)

_TEMPORARY_SERVER_ERRORS = {500, 502, 503, 504}
_MAX_ATTEMPTS = 3
_FALLBACK_MODELS: dict[str, tuple[str, ...]] = {
    "gemini-3.5-flash-lite": ("gemini-3.1-flash-lite", "gemini-4-hydrogen"),
    "gemini-3.1-flash-lite": ("gemini-3.5-flash-lite", "gemini-4-hydrogen"),
    "gemini-4-hydrogen": ("gemini-3.5-flash-lite", "gemini-3.1-flash-lite"),
}
_API_ERROR_MESSAGES = {
    400: "Gemini rejected the request. Check the API key and model in .env.",
    401: "Gemini could not authenticate the API key. Check GEMINI_API_KEY in .env.",
    402: "Gemini requires payment for this request. Check the project's billing or credits in Google AI Studio.",
    403: "Gemini denied access. Check the API key and model permissions.",
    404: "Gemini could not find the selected model. Check GEMINI_MODEL in .env.",
    429: "Gemini rate or quota limit reached. Try again later.",
    500: "Gemini had an internal server error. Retry translation to resume from the saved batch.",
    502: "The Gemini gateway could not complete the request. Retry translation in a moment.",
    503: "Gemini is temporarily unavailable. Retry translation in a moment.",
    504: "Gemini timed out. Retry translation to resume from the saved batch.",
}


class GeminiService:
    def __init__(self, api_key: str, model: str, prompt: str, *, rpm: int | None = None) -> None:
        try:
            from google import genai

            self.client = genai.Client(
                api_key=api_key, vertexai=False,
                http_options={"timeout": 90_000, "retry_options": {"attempts": 1}},
            )
        except ImportError as exc:
            raise GeminiError("Install the backend dependencies to use Gemini.") from exc
        except (ValueError, OSError) as exc:
            raise GeminiError("Gemini could not initialize. Check the server API key and configuration.") from exc
        self.model = model
        self.prompt = prompt
        self._pacers = {
            name: request_pacer(api_key, name, rpm) for name in [model, *_FALLBACK_MODELS.get(model, ())]
        } if rpm is not None else {}

    def close(self) -> None:
        self.client.close()

    def translate(
        self, cues: list[dict], language: str, *, context: list[dict] | None = None,
        rejected: dict[int, str] | None = None, isolated: bool = False,
    ) -> object:
        from google.genai import errors
        from httpx import RequestError

        payload = {"source_language": language, "cues": cues}
        if context:
            payload["scene_context"] = context
        instruction = self.prompt
        if rejected:
            payload["previous_translations"] = [{"id": cue_id, "text": text} for cue_id, text in rejected.items()]
            instruction = f"{instruction}\n\n{_KHMER_REPAIR_INSTRUCTION}"
        contents = json.dumps(payload, ensure_ascii=False)
        fallbacks = _FALLBACK_MODELS.get(self.model, ())
        models_to_try = [*fallbacks[:1], self.model, *fallbacks[1:]] if isolated else [self.model, *fallbacks]

        for model_index, model_name in enumerate(models_to_try):
            has_fallback = model_index < len(models_to_try) - 1
            pacer = self._pacers.get(model_name)
            for attempt in range(_MAX_ATTEMPTS):
                try:
                    if pacer:
                        pacer.wait()
                    response = self.client.models.generate_content(
                        model=model_name,
                        contents=contents,
                        config={
                            "system_instruction": instruction,
                            "temperature": 0.1,
                            "response_mime_type": "application/json",
                            "response_json_schema": _RESPONSE_SCHEMA,
                        },
                    )
                    return json.loads(response.text or "")
                except errors.APIError as exc:
                    code = exc.code
                    if isolated and code == 404 and has_fallback:
                        break
                    if code == 429:
                        delay = max(4 * 2**attempt + uniform(0, 0.5), retry_after(exc))
                        daily = daily_quota(exc)
                        if pacer and (not daily or delay > 60):
                            pacer.defer(delay)
                        if not daily and delay <= 60 and attempt < _MAX_ATTEMPTS - 1:
                            if not pacer:
                                sleep(delay)
                            continue
                        if has_fallback and (daily or delay <= 60):
                            break
                    if code in _TEMPORARY_SERVER_ERRORS:
                        delay = max(2**attempt + uniform(0, 0.5), retry_after(exc))
                        if attempt < _MAX_ATTEMPTS - 1 and delay <= 60:
                            sleep(delay)
                            continue
                        if has_fallback:
                            break
                    message = _API_ERROR_MESSAGES.get(code, "Gemini could not complete the request.")
                    if isinstance(code, int):
                        message = f"{message} (HTTP {code})"
                    raise GeminiError(message) from exc
                except QuotaExhausted as exc:
                    raise GeminiError(_API_ERROR_MESSAGES[429]) from exc
                except (RequestError, TimeoutError) as exc:
                    if attempt < _MAX_ATTEMPTS - 1:
                        sleep(2**attempt + uniform(0, 0.5))
                        continue
                    raise GeminiError("Could not connect to Gemini. Check your internet connection.") from exc
                except (ValueError, TypeError) as exc:
                    raise GeminiResponseError("Gemini did not return usable subtitles. Try translating again.") from exc

import json
from random import uniform
from time import sleep


class GeminiError(RuntimeError):
    pass


_RESPONSE_SCHEMA = {
    "type": "array",
    "items": {
        "type": "object",
        "properties": {"id": {"type": "integer"}, "text": {"type": "string"}},
        "required": ["id", "text"],
    },
}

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
    def __init__(self, api_key: str, model: str, prompt: str) -> None:
        try:
            from google import genai

            self.client = genai.Client(api_key=api_key, vertexai=False, http_options={"timeout": 90000})
        except ImportError as exc:
            raise GeminiError("Install the backend dependencies to use Gemini.") from exc
        except (ValueError, OSError) as exc:
            raise GeminiError("Gemini could not initialize. Check the server API key and configuration.") from exc
        self.model = model
        self.prompt = prompt

    def close(self) -> None:
        self.client.close()

    def translate(self, cues: list[dict], language: str) -> object:
        from google.genai import errors
        from httpx import RequestError

        contents = json.dumps({"source_language": language, "cues": cues}, ensure_ascii=False)
        models_to_try = [self.model, *_FALLBACK_MODELS.get(self.model, ())]

        for model_index, model_name in enumerate(models_to_try):
            has_fallback = model_index < len(models_to_try) - 1
            for attempt in range(_MAX_ATTEMPTS):
                try:
                    response = self.client.models.generate_content(
                        model=model_name,
                        contents=contents,
                        config={
                            "system_instruction": self.prompt,
                            "temperature": 0.2,
                            "response_mime_type": "application/json",
                            "response_json_schema": _RESPONSE_SCHEMA,
                        },
                    )
                    return json.loads(response.text or "")
                except errors.APIError as exc:
                    code = exc.code
                    if code == 429:
                        if has_fallback:
                            break
                        if "per day" not in str(exc).lower() and attempt < _MAX_ATTEMPTS - 1:
                            sleep(3.0 * (attempt + 1) + uniform(0, 0.5))
                            continue
                    if code in _TEMPORARY_SERVER_ERRORS:
                        if attempt < _MAX_ATTEMPTS - 1:
                            sleep(2**attempt + uniform(0, 0.5))
                            continue
                        if has_fallback:
                            break
                    message = _API_ERROR_MESSAGES.get(code, "Gemini could not complete the request.")
                    if isinstance(code, int):
                        message = f"{message} (HTTP {code})"
                    raise GeminiError(message) from exc
                except RequestError as exc:
                    raise GeminiError("Could not connect to Gemini. Check your internet connection.") from exc
                except (ValueError, TypeError) as exc:
                    raise GeminiError("Gemini did not return usable subtitles. Try translating again.") from exc

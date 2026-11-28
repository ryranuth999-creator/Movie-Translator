import os
from dataclasses import dataclass, field, replace
from pathlib import Path
from functools import lru_cache


ROOT = Path(__file__).resolve().parents[1]
UPLOAD_DIR = ROOT / "uploads"
TEMP_DIR = ROOT / "temp"
OUTPUT_DIR = ROOT / "output"
TRANSLATION_PROMPT = ROOT / "prompts" / "khmer_translation.txt"
WHISPER_MODELS = ("tiny", "base", "small", "medium", "turbo", "large-v3")
KHMER_VOICES: dict[str, str] = {
    "piseth-sreymom": "Piseth & Sreymom · Male & Female Voices (Fast, Free)",
    "auto": "Auto voices · Piseth & Sreymom multi-character (Free)",
    "gemini-auto": "Auto Gemini voices · Khmer pitch matching",
    "km-KH-SreymomNeural": "Sreymom · Single Female Voice (Fast, Free)",
    "km-KH-PisethNeural": "Piseth · Single Male Voice (Fast, Free)",
    "Kore": "Kore · Gemini Female",
    "Puck": "Puck · Gemini Male",
    "Aoede": "Aoede · Gemini Warm Female",
    "Charon": "Charon · Gemini Male",
    "Leda": "Leda · Gemini Youthful Female",
    "Orus": "Orus · Gemini Deep Male",
    "Zephyr": "Zephyr · Gemini Bright Female",
    "Fenrir": "Fenrir · Gemini Energetic Male",
}
SOURCE_LANGUAGES: dict[str, tuple[str, str]] = {
    "auto": ("Auto-detect", "Any language"),
    "zh": ("Chinese (Mandarin)", "中文"),
    "en": ("English", "English"),
    "ko": ("Korean", "한국어"),
    "ja": ("Japanese", "日本語"),
    "th": ("Thai", "ไทย"),
    "vi": ("Vietnamese", "Tiếng Việt"),
    "fr": ("French", "Français"),
    "es": ("Spanish", "Español"),
    "de": ("German", "Deutsch"),
    "hi": ("Hindi", "हिन्दी"),
    "id": ("Indonesian", "Bahasa Indonesia"),
    "ms": ("Malay", "Bahasa Melayu"),
    "ru": ("Russian", "Русский"),
    "ar": ("Arabic", "العربية"),
    "pt": ("Portuguese", "Português"),
    "it": ("Italian", "Italiano"),
    "tl": ("Tagalog", "Tagalog"),
    "my": ("Burmese", "မြန်မာ"),
    "lo": ("Lao", "ລາວ"),
}


def normalize_source_language(code: str | None) -> str | None:
    if code is None:
        return None
    cleaned = code.strip().lower()
    if not cleaned or cleaned == "auto":
        return None
    return cleaned


def language_label(code: str | None) -> str:
    normalized = normalize_source_language(code)
    if normalized is None:
        return SOURCE_LANGUAGES["auto"][0]
    if normalized in SOURCE_LANGUAGES:
        return SOURCE_LANGUAGES[normalized][0]
    return normalized.upper()


def language_native(code: str | None) -> str:
    normalized = normalize_source_language(code)
    if normalized is None:
        return SOURCE_LANGUAGES["auto"][1]
    if normalized in SOURCE_LANGUAGES:
        return SOURCE_LANGUAGES[normalized][1]
    return normalized.upper()


@dataclass(frozen=True)
class Settings:
    gemini_api_key: str = field(default="", repr=False)
    gemini_model: str = "gemini-3.5-flash-lite"
    gemini_tts_model: str = "gemini-3.8-flash-lite-tts"
    whisper_model: str = "small"
    whisper_device: str = "cpu"
    ffmpeg_binary: str | None = None
    tts_workers: int = 2
    translation_workers: int = 2
    gemini_tts_rpm: int = 12
    gemini_translation_rpm: int = 30
    telegram_bot_token: str = field(default="", repr=False)
    telegram_chat_id: str = ""


@lru_cache(maxsize=2)
def _dotenv(path: Path, modified: int | None) -> dict:
    from dotenv import dotenv_values

    return dotenv_values(path)


def _integer(values: dict, name: str, default: int, maximum: int) -> int:
    try:
        return min(maximum, max(1, int(values.get(name) or default)))
    except (TypeError, ValueError):
        return default


def _streamlit_secrets() -> dict[str, str]:
    """Read settings from Streamlit Community Cloud secrets (top-level or nested sections)."""
    try:
        from collections.abc import Mapping
        import streamlit as st

        result: dict[str, str] = {}
        for key, value in st.secrets.items():
            if isinstance(value, (str, int, float)):
                result[str(key).strip().upper()] = str(value)
            elif isinstance(value, Mapping):
                for sub_key, sub_val in value.items():
                    if isinstance(sub_val, (str, int, float)):
                        result.setdefault(str(sub_key).strip().upper(), str(sub_val))
        return result
    except Exception:
        return {}


def load_settings() -> Settings:
    path = ROOT / ".env"
    values = {
        **_dotenv(path, path.stat().st_mtime_ns if path.is_file() else None),
        **_streamlit_secrets(),
        **os.environ,
    }
    defaults = Settings()
    return Settings(
        gemini_api_key=(values.get("GEMINI_API_KEY") or "").strip(),
        gemini_model=(values.get("GEMINI_MODEL") or "").strip() or defaults.gemini_model,
        gemini_tts_model=(values.get("GEMINI_TTS_MODEL") or "").strip() or defaults.gemini_tts_model,
        whisper_model=(values.get("WHISPER_MODEL") or "").strip() or defaults.whisper_model,
        whisper_device=(values.get("WHISPER_DEVICE") or "").strip() or defaults.whisper_device,
        ffmpeg_binary=(values.get("FFMPEG_BINARY") or "").strip() or None,
        tts_workers=_integer(values, "GEMINI_TTS_WORKERS", defaults.tts_workers, 8),
        translation_workers=_integer(values, "GEMINI_TRANSLATION_WORKERS", defaults.translation_workers, 8),
        gemini_tts_rpm=_integer(values, "GEMINI_TTS_RPM", defaults.gemini_tts_rpm, 60_000),
        gemini_translation_rpm=_integer(values, "GEMINI_TRANSLATION_RPM", defaults.gemini_translation_rpm, 60_000),
        telegram_bot_token=(values.get("TELEGRAM_BOT_TOKEN") or "").strip(),
        telegram_chat_id=str(values.get("TELEGRAM_CHAT_ID") or "").strip(),
    )


def session_settings(state) -> Settings:
    return replace(load_settings(), **state.get("settings_overrides", {}))

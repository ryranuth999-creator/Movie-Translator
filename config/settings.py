import os
from dataclasses import dataclass, field, replace
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
UPLOAD_DIR = ROOT / "uploads"
TEMP_DIR = ROOT / "temp"
OUTPUT_DIR = ROOT / "output"
TRANSLATION_PROMPT = ROOT / "prompts" / "khmer_translation.txt"
WHISPER_MODELS = ("tiny", "base", "small", "medium", "turbo", "large-v3")
KHMER_VOICES: dict[str, str] = {
    "auto": "Auto track all characters · Multi-voice Khmer (Free)",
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


def load_settings() -> Settings:
    from dotenv import dotenv_values

    values = {**dotenv_values(ROOT / ".env"), **os.environ}
    defaults = Settings()
    return Settings(
        gemini_api_key=(values.get("GEMINI_API_KEY") or "").strip(),
        gemini_model=(values.get("GEMINI_MODEL") or "").strip() or defaults.gemini_model,
        gemini_tts_model=(values.get("GEMINI_TTS_MODEL") or "").strip() or defaults.gemini_tts_model,
        whisper_model=(values.get("WHISPER_MODEL") or "").strip() or defaults.whisper_model,
        whisper_device=(values.get("WHISPER_DEVICE") or "").strip() or defaults.whisper_device,
        ffmpeg_binary=(values.get("FFMPEG_BINARY") or "").strip() or None,
    )


def session_settings(state) -> Settings:
    return replace(load_settings(), **state.get("settings_overrides", {}))

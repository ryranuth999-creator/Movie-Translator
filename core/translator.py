from collections.abc import Callable, Sequence
from dataclasses import replace

from models.subtitle_model import Subtitle
from services.gemini_service import GeminiError


_MAX_SCRIPT_RETRIES = 3


def translate_subtitles(
    subtitles: Sequence[Subtitle],
    language: str,
    translate_batch: Callable[[list[dict], str], object],
    progress: Callable[[float], None] = lambda fraction: None,
    *,
    batch_size: int = 24,
    completed: Sequence[Subtitle] = (),
    checkpoint: Callable[[tuple[Subtitle, ...]], None] | None = None,
) -> tuple[Subtitle, ...]:
    if batch_size < 1:
        raise ValueError("Translation batch size must be positive.")

    if len(completed) > len(subtitles):
        raise ValueError("The saved translation checkpoint exceeds the transcript length.")
    translated = list(completed)
    for start in range(len(translated), len(subtitles), batch_size):
        batch = subtitles[start : start + batch_size]
        cues = [
            {"id": number, "text": cue.source_text or cue.text}
            for number, cue in enumerate(batch, start=start + 1)
        ]
        result = _validate_translations(translate_batch(cues, language), {cue["id"] for cue in cues})
        for attempt in range(_MAX_SCRIPT_RETRIES):
            bad_cues = [cue for cue in cues if not is_khmer_only(result[cue["id"]])]
            if not bad_cues:
                break
            if attempt == _MAX_SCRIPT_RETRIES - 1 and len(bad_cues) > 1:
                for single in bad_cues:
                    retried = _validate_translations(translate_batch([single], language), {single["id"]})
                    result.update(retried)
            else:
                retried = _validate_translations(translate_batch(bad_cues, language), {cue["id"] for cue in bad_cues})
                result.update(retried)
        translated.extend(
            replace(cue, text=result[number], source_text=cue.source_text or cue.text)
            for number, cue in enumerate(batch, start=start + 1)
        )
        if checkpoint:
            checkpoint(tuple(translated))
        progress(len(translated) / len(subtitles))
    return tuple(translated)


def is_khmer_only(text: str) -> bool:
    """Return True only if text uses Khmer script (and digits/punctuation) with zero foreign letters."""
    has_khmer = False
    has_other_letter = False
    for ch in text:
        code = ord(ch)
        if 0x1780 <= code <= 0x17FF or 0x19E0 <= code <= 0x19FF:
            has_khmer = True
        elif ch.isalpha():
            has_other_letter = True
    if has_other_letter:
        return False
    return has_khmer or not any(ch.isalpha() for ch in text)


def _validate_translations(response: object, expected_ids: set[int]) -> dict[int, str]:
    message = "Gemini returned incomplete or invalid subtitles. Try translating again."
    if not isinstance(response, list):
        raise GeminiError(message)

    translations = {}
    for item in response:
        if not isinstance(item, dict):
            raise GeminiError(message)
        cue_id, translation = item.get("id"), item.get("text")
        if type(cue_id) is not int or cue_id not in expected_ids or cue_id in translations:
            raise GeminiError(message)
        if not isinstance(translation, str) or not translation.strip():
            raise GeminiError(message)
        translations[cue_id] = translation.strip()

    if translations.keys() != expected_ids:
        raise GeminiError(message)
    return translations

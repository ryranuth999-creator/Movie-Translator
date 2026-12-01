import json
from collections import deque
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from hashlib import sha256
from itertools import chain, islice
from pathlib import Path

from filelock import FileLock

from config.settings import TRANSLATION_PROMPT, Settings
from models.subtitle_model import Subtitle
from services.gemini_service import GeminiError, GeminiResponseError, GeminiService
from utils.atomic_file import write_atomic


_BATCH_SIZE = 16
_CONTEXT_CUES = 12
_MAX_INCOMPLETE_RETRIES = 2


class TranslationCache:
    def __init__(self, directory: Path, model: str, prompt: str) -> None:
        self.directory = directory
        self.namespace = ['scene-context-v1', model, prompt]
        self.directory.mkdir(parents=True, exist_ok=True, mode=0o700)

    def translate(self, cues, language, context, generate) -> dict[int, str]:
        identity = json.dumps([self.namespace, language, cues, context], ensure_ascii=False, sort_keys=True)
        digest = sha256(identity.encode()).hexdigest()
        path = self.directory / f'{digest}.json'
        with FileLock(path.with_suffix('.lock')):
            try:
                response = json.loads(path.read_text(encoding='utf-8'))
                translations = _validate_translations(response, {cue['id'] for cue in cues})
                if all(_is_valid_line(translations[cue['id']], cue['text']) for cue in cues):
                    return translations
            except (FileNotFoundError, ValueError, GeminiError):
                pass
            translations = generate()
            payload = [{'id': cue_id, 'text': text} for cue_id, text in translations.items()]
            write_atomic(path, json.dumps(payload, ensure_ascii=False).encode())
            return translations


def translate_with_gemini(
    subtitles: Sequence[Subtitle], language: str, settings: Settings, cache_dir: Path,
    progress: Callable[[float], None], *, completed: Sequence[Subtitle] = (),
    checkpoint: Callable[[tuple[Subtitle, ...]], None] | None = None,
) -> tuple[Subtitle, ...]:
    prompt = TRANSLATION_PROMPT.read_text(encoding='utf-8')
    cache = TranslationCache(cache_dir, settings.gemini_model, prompt)
    service = GeminiService(settings.gemini_api_key, settings.gemini_model, prompt, rpm=settings.gemini_translation_rpm)
    try:
        return translate_subtitles(
            subtitles, language, service.translate, progress, completed=completed, checkpoint=checkpoint,
            max_workers=settings.translation_workers, cache=cache, contextual=True, repair_batch=service.translate,
        )
    finally:
        service.close()


def translate_subtitles(
    subtitles: Sequence[Subtitle],
    language: str,
    translate_batch: Callable[..., object],
    progress: Callable[[float], None] = lambda fraction: None,
    *,
    batch_size: int = _BATCH_SIZE,
    completed: Sequence[Subtitle] = (),
    checkpoint: Callable[[tuple[Subtitle, ...]], None] | None = None,
    max_workers: int = 1,
    cache: TranslationCache | None = None,
    contextual: bool = False,
    repair_batch: Callable[..., object] | None = None,
) -> tuple[Subtitle, ...]:
    if batch_size < 1:
        raise ValueError('Translation batch size must be positive.')
    if len(completed) > len(subtitles):
        raise ValueError('The saved translation checkpoint exceeds the transcript length.')
    translated = list(completed)
    starts = iter(range(len(translated), len(subtitles), batch_size))

    def request_cue(index: int) -> dict:
        cue = subtitles[index]
        data = {'id': index + 1, 'text': cue.source_text or cue.text}
        if contextual:
            data.update(start_ms=cue.start_ms, end_ms=cue.end_ms)
        return data

    def translate_one(start: int) -> tuple[Subtitle, ...]:
        stop = min(start + batch_size, len(subtitles))
        cues = [request_cue(index) for index in range(start, stop)]
        context = []
        if contextual:
            context = [request_cue(index) for index in chain(
                range(max(0, start - _CONTEXT_CUES), start),
                range(stop, min(len(subtitles), stop + _CONTEXT_CUES)),
            )]

        def scene_for(pending: list[dict]) -> list[dict]:
            requested = {cue['id'] for cue in pending}
            return sorted([*context, *(cue for cue in cues if cue['id'] not in requested)], key=lambda cue: cue['id'])

        def request(pending, source_language):
            if not contextual:
                return translate_batch(pending, source_language)
            return translate_batch(pending, source_language, context=scene_for(pending))

        def generate() -> dict[int, str]:
            results = _translate_cues_reliably(cues, language, request)

            def invalid_cues() -> list[dict]:
                return [cue for cue in cues if not _is_valid_line(results[cue['id']], cue['text'])]

            bad = invalid_cues()
            if not bad:
                return results
            if repair_batch is None:
                results.update(_translate_cues_reliably(bad, language, request))
            else:
                repair_request = repair_batch

                def repair(pending: list[dict], source_language: str, *, isolated: bool = False) -> object:
                    return repair_request(
                        pending, source_language, context=scene_for(pending), isolated=isolated,
                        rejected={cue['id']: results[cue['id']] for cue in pending},
                    )

                try:
                    results.update(_translate_cues_reliably(bad, language, repair))
                except GeminiResponseError:
                    pass  # A malformed repair batch can still be recovered cue by cue.
                for cue in invalid_cues():
                    try:
                        results.update(_translate_cues_reliably(
                            [cue], language, lambda pending, source_language: repair(pending, source_language, isolated=True),
                        ))
                    except GeminiResponseError:
                        continue
            if remaining := invalid_cues():
                numbers = ', '.join(str(cue['id']) for cue in remaining)
                raise GeminiError(f'Gemini returned dialogue outside the Khmer script for cue numbers {numbers}. Retry to resume from saved progress.')
            return results

        results = cache.translate(cues, language, context, generate) if cache else generate()
        return tuple(
            replace(cue, text=results[index + 1], source_text=cue.source_text or cue.text)
            for index, cue in enumerate(subtitles[start:stop], start)
        )

    workers = max(1, min(max_workers, 8))
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix='khmer-translation') as pool:
        futures = deque(pool.submit(translate_one, start) for start in islice(starts, workers))
        while futures:
            translated.extend(futures.popleft().result())
            if checkpoint:
                checkpoint(tuple(translated))
            progress(len(translated) / len(subtitles))
            if (start := next(starts, None)) is not None:
                futures.append(pool.submit(translate_one, start))
    return tuple(translated)


def _translate_cues_reliably(
    cues: list[dict], language: str, translate_batch: Callable[[list[dict], str], object],
) -> dict[int, str]:
    collected: dict[int, str] = {}
    pending = cues
    for attempt in range(_MAX_INCOMPLETE_RETRIES + 1):
        expected = {cue['id'] for cue in pending}
        try:
            response = translate_batch(pending, language)
        except GeminiResponseError:
            if attempt == _MAX_INCOMPLETE_RETRIES:
                raise
            continue
        try:
            collected.update(_validate_translations(response, expected))
        except GeminiResponseError:
            if attempt == _MAX_INCOMPLETE_RETRIES:
                raise
            collected.update(_extract_partial_translations(response, expected))
            pending = [cue for cue in pending if cue['id'] not in collected]
        if len(collected) == len(cues):
            return collected
    raise GeminiResponseError('Gemini returned incomplete or invalid subtitles. Retry the translation.')


def _extract_partial_translations(response: object, expected_ids: set[int]) -> dict[int, str]:
    if not isinstance(response, list):
        return {}
    found: dict[int, str] = {}
    seen: set[int] = set()
    for item in response:
        if not isinstance(item, dict):
            return {}
        cue_id, translation = item.get("id"), item.get("text")
        if type(cue_id) is not int or cue_id not in expected_ids or cue_id in seen:
            return {}
        seen.add(cue_id)
        if isinstance(translation, str) and translation.strip():
            found[cue_id] = translation.strip()
    return found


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


def _is_valid_line(text: str, source: str) -> bool:
    return is_khmer_only(text) and (any(ch.isalpha() for ch in text) or not any(ch.isalpha() for ch in source))


def _validate_translations(response: object, expected_ids: set[int]) -> dict[int, str]:
    message = "Gemini returned incomplete or invalid subtitles. Try translating again."
    if not isinstance(response, list):
        raise GeminiResponseError(message)

    translations = {}
    for item in response:
        if not isinstance(item, dict):
            raise GeminiResponseError(message)
        cue_id, translation = item.get("id"), item.get("text")
        if type(cue_id) is not int or cue_id not in expected_ids or cue_id in translations:
            raise GeminiResponseError(message)
        if not isinstance(translation, str) or not translation.strip():
            raise GeminiResponseError(message)
        translations[cue_id] = translation.strip()

    if translations.keys() != expected_ids:
        raise GeminiResponseError(message)
    return translations

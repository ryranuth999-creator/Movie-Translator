import re
from collections.abc import Iterable, Mapping
from unicodedata import normalize

from models.subtitle_model import Subtitle
from utils.time_formatter import parse_timestamp


def import_srt(data: bytes) -> tuple[Subtitle, ...]:
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError("Save your SRT file as UTF-8, then upload it again.") from exc
    text = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not text:
        raise ValueError("The SRT file has no subtitle cues.")

    subtitles = []
    for number, block in enumerate(re.split(r"\n(?:[ \t]*\n)+", text), start=1):
        lines = block.split("\n")
        if len(lines) < 3 or not lines[0].strip().isdigit() or "-->" not in lines[1]:
            raise ValueError(f"Cue {number} must have a number, a time range, and subtitle text.")
        start, end = lines[1].split("-->", maxsplit=1)
        subtitles.append(_make_cue(number, start, end, "\n".join(lines[2:])))
    return tuple(subtitles)


def read_edits(rows: Iterable[Mapping[str, str | None]]) -> tuple[Subtitle, ...]:
    subtitles = []
    for number, row in enumerate(rows, start=1):
        start, end, text = (row.get(column) or "" for column in ("Start", "End", "Subtitle"))
        if any(value.strip() for value in (start, end, text)):
            subtitles.append(_make_cue(number, start, end, text, row.get("Original") or ""))
    if not subtitles:
        raise ValueError("Keep at least one subtitle cue.")
    return tuple(sorted(subtitles, key=lambda cue: cue.start_ms))


def _make_cue(number: int, start: str, end: str, text: str, source: str = "") -> Subtitle:
    try:
        return build_cue(start, end, text, source)
    except ValueError as exc:
        raise ValueError(f"Cue {number}. {exc}") from exc


def build_cue(start: str, end: str, khmer: str, chinese: str = "") -> Subtitle:
    return Subtitle(parse_timestamp(start), parse_timestamp(end), khmer.strip(), chinese)


def matching_indexes(subtitles: tuple[Subtitle, ...], query: str) -> list[int]:
    needle = normalize("NFC", query.strip()).casefold()
    return [
        index for index, cue in enumerate(subtitles)
        if not needle or any(needle in normalize("NFC", text).casefold() for text in (cue.source_text, cue.text))
    ]


def merge_cues(first: Subtitle, second: Subtitle) -> Subtitle:
    return Subtitle(
        min(first.start_ms, second.start_ms),
        max(first.end_ms, second.end_ms),
        f"{first.text}\n{second.text}",
        "\n".join(text for text in (first.source_text, second.source_text) if text),
    )

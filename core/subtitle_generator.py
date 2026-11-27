import re
from collections.abc import Iterable
from html import escape

from models.subtitle_model import Subtitle
from utils.time_formatter import format_timestamp


_ASS_HEADER = """[Script Info]
ScriptType: v4.00+
PlayResX: 1280
PlayResY: 720
ScaledBorderAndShadow: yes
YCbCr Matrix: None

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,Noto Sans Khmer,38,&H00FFFFFF,&H00FFFFFF,&H00000000,&H80000000,0,0,0,0,100,100,0,0,1,2,1,2,40,40,42,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""


def generate_srt(subtitles: Iterable[Subtitle]) -> str:
    blocks = []
    for index, cue in enumerate(subtitles, start=1):
        start = format_timestamp(cue.start_ms)
        end = format_timestamp(cue.end_ms)
        lines = "\n".join(line.strip() for line in cue.text.splitlines() if line.strip())
        blocks.append(f"{index}\n{start} --> {end}\n{lines}\n")
    return "\n".join(blocks)


def generate_webvtt(subtitles: Iterable[Subtitle], *, original: bool = False) -> str:
    blocks = ["WEBVTT\n"]
    for cue in subtitles:
        text = cue.source_text if original else cue.text
        lines = [escape(line.strip(), quote=False) for line in text.splitlines() if line.strip()]
        if lines:
            start = format_timestamp(cue.start_ms, ".")
            end = format_timestamp(cue.end_ms, ".")
            blocks.append("\n".join([f"{start} --> {end}", *lines, ""]))
    return "\n".join(blocks)


def generate_ass(subtitles: Iterable[Subtitle]) -> str:
    lines = [_ASS_HEADER]
    for cue in subtitles:
        start = _ass_time(cue.start_ms // 10)
        end = _ass_time((cue.end_ms + 9) // 10)
        # Keep literal text separate from ASS override tags and escape sequences.
        plain_text = re.sub(r"\\(?=[Nnh])", lambda match: match[0] + "\u2060", cue.text)
        plain_text = plain_text.replace("{", r"\{").replace("}", r"\}").replace("\x00", "")
        text = r"\N".join(plain_text.splitlines())
        lines.append(f"Dialogue: 0,{start},{end},Default,,0,0,0,,{text}\n")
    return "".join(lines)


def _ass_time(centiseconds: int) -> str:
    seconds, fraction = divmod(centiseconds, 100)
    minutes, seconds = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}:{minutes:02d}:{seconds:02d}.{fraction:02d}"

import re


_TIMESTAMP = re.compile(r"([0-9]{2,}):([0-5][0-9]):([0-5][0-9])[,.]([0-9]{3})")


def format_timestamp(milliseconds: int, separator: str = ",") -> str:
    seconds, fraction = divmod(milliseconds, 1000)
    minutes, seconds = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}{separator}{fraction:03d}"


def parse_timestamp(value: str) -> int:
    match = _TIMESTAMP.fullmatch(value.strip())
    if not match:
        raise ValueError("Use HH:MM:SS,mmm for cue times.")
    hours, minutes, seconds, fraction = map(int, match.groups())
    return ((hours * 60 + minutes) * 60 + seconds) * 1000 + fraction

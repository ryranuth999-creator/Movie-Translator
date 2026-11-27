from dataclasses import dataclass
from datetime import datetime
from math import isfinite


@dataclass(frozen=True)
class ChineseSubtitleSegment:
    """Recognized Mandarin dialogue with times in seconds from the start of the audio."""

    segment_id: int
    start_time: float
    end_time: float
    chinese_text: str

    def __post_init__(self) -> None:
        if type(self.segment_id) is not int or self.segment_id < 1:
            raise ValueError("A speech segment ID must be a positive integer.")
        if not (isfinite(self.start_time) and isfinite(self.end_time) and 0 <= self.start_time < self.end_time):
            raise ValueError("A speech segment needs a nonnegative start and a later, finite end.")
        if not isinstance(self.chinese_text, str) or not self.chinese_text.strip():
            raise ValueError("A speech segment must contain recognized dialogue.")


@dataclass(frozen=True)
class Subtitle:
    start_ms: int
    end_ms: int
    text: str
    source_text: str = ""

    def __post_init__(self) -> None:
        if type(self.start_ms) is not int or type(self.end_ms) is not int:
            raise ValueError("Cue times must be whole milliseconds.")
        if self.start_ms < 0 or self.end_ms <= self.start_ms:
            raise ValueError("End time must be later than the start time.")
        if not isinstance(self.text, str) or not self.text.strip():
            raise ValueError("Enter subtitle text.")
        if not isinstance(self.source_text, str):
            raise ValueError("Original dialogue must be text.")


@dataclass(frozen=True)
class SubtitleProject:
    id: str
    name: str
    created_at: datetime
    subtitles: tuple[Subtitle, ...]
    source_language: str | None = None
    sample_video: bool = False

import json
import sqlite3
from contextlib import closing, contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

from models.subtitle_model import Subtitle, SubtitleProject


STAGES = (
    ("validate", "Validate movie"),
    ("audio", "Extract audio"),
    ("speech", "Recognize speech"),
    ("translate", "Translate to Khmer"),
    ("subtitles", "Generate subtitles"),
)
ACTIVE = ("Queued", "In progress")
JOB_COLUMNS = (
    "id, name, created_at, status, stage, progress, detail, error, source_language, "
    "transcript IS NOT NULL AS has_transcript"
)


@dataclass(frozen=True)
class TranslationJob:
    project: SubtitleProject
    status: str
    stage: str
    progress: float
    detail: str
    error: str
    has_transcript: bool

    @property
    def can_retry(self) -> bool:
        return self.status == "Failed" and self.has_transcript

    @property
    def sample_video(self) -> bool:
        return False


class JobStore:
    def __init__(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.path = directory / "translations.sqlite3"
        self.path.touch(mode=0o600, exist_ok=True)
        with self._connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("PRAGMA synchronous=NORMAL")
            db.execute("""CREATE TABLE IF NOT EXISTS jobs (
                id TEXT PRIMARY KEY, name TEXT NOT NULL, created_at TEXT NOT NULL,
                status TEXT NOT NULL, stage TEXT NOT NULL, progress REAL NOT NULL,
                detail TEXT NOT NULL, error TEXT NOT NULL,
                transcript TEXT, translated TEXT, source_language TEXT
            )""")
            columns = {row["name"] for row in db.execute("PRAGMA table_info(jobs)").fetchall()}
            if "source_language" not in columns:
                db.execute("ALTER TABLE jobs ADD COLUMN source_language TEXT")

    @contextmanager
    def _connect(self):
        with closing(sqlite3.connect(self.path, timeout=10)) as db, db:
            db.row_factory = sqlite3.Row
            yield db

    def create(self, project: SubtitleProject) -> None:
        with self._connect() as db:
            db.execute(
                """INSERT INTO jobs
                   (id, name, created_at, status, stage, progress, detail, error, transcript, translated, source_language)
                   VALUES (?, ?, ?, 'Queued', 'validate', 0, ?, '', NULL, NULL, ?)""",
                (
                    project.id,
                    project.name,
                    project.created_at.isoformat(),
                    "Staging the movie on this device",
                    project.source_language,
                ),
            )

    def get(self, identifier: str) -> TranslationJob | None:
        with self._connect() as db:
            row = db.execute(f"SELECT {JOB_COLUMNS} FROM jobs WHERE id = ?", (identifier,)).fetchone()
        return self._snapshot(row) if row is not None else None

    def unfinished(self) -> list[TranslationJob]:
        with self._connect() as db:
            rows = db.execute(f"SELECT {JOB_COLUMNS} FROM jobs WHERE status != 'Completed'").fetchall()
        return [self._snapshot(row) for row in rows]

    def update(
        self, identifier: str, status: str, stage: str, fraction: float, detail: str = "", error: str = "",
    ) -> None:
        with self._connect() as db:
            db.execute(
                "UPDATE jobs SET status=?, stage=?, progress=?, detail=?, error=? WHERE id=?",
                (status, stage, fraction, detail, error, identifier),
            )

    def checkpoint(
        self, identifier: str, *, transcript: tuple[Subtitle, ...] | None = None,
        translated: tuple[Subtitle, ...] | None = None,
        source_language: str | None = None,
    ) -> None:
        with self._connect() as db:
            if transcript is not None:
                db.execute("UPDATE jobs SET transcript=? WHERE id=?", (self._encode(transcript), identifier))
            if translated is not None:
                db.execute("UPDATE jobs SET translated=? WHERE id=?", (self._encode(translated), identifier))
            if source_language is not None:
                db.execute("UPDATE jobs SET source_language=? WHERE id=?", (source_language, identifier))

    def read_checkpoint(self, identifier: str) -> tuple[tuple[Subtitle, ...], tuple[Subtitle, ...]]:
        with self._connect() as db:
            row = db.execute("SELECT transcript, translated FROM jobs WHERE id=?", (identifier,)).fetchone()
        return self._decode(row["transcript"]), self._decode(row["translated"])

    def complete(self, identifier: str) -> None:
        with self._connect() as db:
            db.execute("""UPDATE jobs SET status='Completed', stage='subtitles', progress=1,
                       detail='Khmer subtitles are ready', error='', transcript=NULL, translated=NULL WHERE id=?""",
                       (identifier,))

    def rename(self, identifier: str, name: str) -> None:
        with self._connect() as db:
            db.execute("UPDATE jobs SET name = ? WHERE id = ?", (name, identifier))

    def delete(self, identifier: str) -> None:
        with self._connect() as db:
            db.execute("DELETE FROM jobs WHERE id = ?", (identifier,))

    @staticmethod
    def _snapshot(row: sqlite3.Row) -> TranslationJob:
        source_language = row["source_language"] or "zh"
        project = SubtitleProject(row["id"], row["name"], datetime.fromisoformat(row["created_at"]), (), source_language)
        return TranslationJob(
            project, row["status"], row["stage"], row["progress"], row["detail"], row["error"], bool(row["has_transcript"]),
        )

    @staticmethod
    def _encode(items: tuple[Subtitle, ...]) -> str:
        return json.dumps([asdict(item) for item in items], ensure_ascii=False)

    @staticmethod
    def _decode(data: str | None) -> tuple[Subtitle, ...]:
        return tuple(Subtitle(**item) for item in json.loads(data)) if data else ()

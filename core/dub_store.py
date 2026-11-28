import sqlite3
from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path


DUB_ACTIVE = ('In progress', 'Pausing', 'Cancelling')
DUB_RESUMABLE = ('Paused', 'Interrupted', 'Failed')


@dataclass(frozen=True)
class DubJob:
    status: str
    detail: str
    error: str
    output_path: Path
    total: int
    completed: int
    cached: int
    failed: int
    processing: tuple[int, ...]
    current: int | None
    eta_seconds: float | None
    timing_warnings: tuple[str, ...]

    @property
    def progress(self) -> float:
        return self.completed / self.total if self.total else 0.0


class DubStore:
    def __init__(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.path = directory / 'dubbing.sqlite3'
        self.path.touch(mode=0o600, exist_ok=True)
        with self.connect() as db:
            db.execute('PRAGMA journal_mode=WAL')
            db.execute('''CREATE TABLE IF NOT EXISTS dub_jobs (
                id TEXT PRIMARY KEY, status TEXT NOT NULL, detail TEXT NOT NULL,
                error TEXT NOT NULL DEFAULT '', options TEXT NOT NULL, target TEXT NOT NULL,
                eta REAL, timing_warnings TEXT NOT NULL DEFAULT ''
            )''')
            db.execute('''CREATE TABLE IF NOT EXISTS dub_segments (
                job_id TEXT NOT NULL REFERENCES dub_jobs(id) ON DELETE CASCADE,
                ordinal INTEGER NOT NULL, digest TEXT NOT NULL, status TEXT NOT NULL,
                error TEXT NOT NULL DEFAULT '', PRIMARY KEY(job_id, ordinal)
            )''')

    @contextmanager
    def connect(self):
        with closing(sqlite3.connect(self.path, timeout=10)) as db, db:
            db.row_factory = sqlite3.Row
            db.execute('PRAGMA foreign_keys=ON')
            yield db

    def get(self, key: str) -> DubJob | None:
        with self.connect() as db:
            db.execute('BEGIN')
            job = db.execute('SELECT status, detail, error, target, eta, timing_warnings FROM dub_jobs WHERE id=?', (key,)).fetchone()
            if job is None:
                return None
            segments = db.execute('SELECT ordinal, status FROM dub_segments WHERE job_id=? ORDER BY ordinal', (key,)).fetchall()
        processing = tuple(row['ordinal'] for row in segments if row['status'] == 'Processing')
        pending = next((row['ordinal'] for row in segments if row['status'] == 'Pending'), None)
        cached = sum(row['status'] == 'Cached' for row in segments)
        completed = sum(row['status'] in ('Completed', 'Cached', 'Skipped') for row in segments)
        return DubJob(
            job['status'], job['detail'], job['error'], Path(job['target']), len(segments),
            completed, cached, sum(row['status'] == 'Failed' for row in segments), processing,
            processing[0] if processing else pending, job['eta'], tuple(job['timing_warnings'].splitlines()),
        )

    def create(self, key: str, options: str, target: Path) -> None:
        with self.connect() as db:
            db.execute('DELETE FROM dub_jobs WHERE id=?', (key,))
            db.execute('INSERT INTO dub_jobs (id, status, detail, options, target) VALUES (?, ?, ?, ?, ?)',
                       (key, 'In progress', 'Preparing source and voices', options, str(target)))

    def options(self, key: str) -> str:
        with self.connect() as db:
            row = db.execute('SELECT options FROM dub_jobs WHERE id=?', (key,)).fetchone()
        if row is None:
            raise ValueError('The saved dubbing job could not be found.')
        return row['options']

    def recover(self) -> None:
        """Called only with the process lock held."""
        with self.connect() as db:
            db.execute("UPDATE dub_segments SET status='Pending' WHERE status='Processing'")
            db.execute("UPDATE dub_jobs SET status='Interrupted', detail='Ready to resume', eta=NULL WHERE status IN ('In progress', 'Pausing')")
            db.execute("UPDATE dub_jobs SET status='Cancelled', detail='Cancelled', eta=NULL WHERE status='Cancelling'")

    def finish(self, key: str, status: str, detail: str, error: str = '') -> None:
        with self.connect() as db:
            db.execute("UPDATE dub_segments SET status='Pending' WHERE job_id=? AND status='Processing'", (key,))
            db.execute('UPDATE dub_jobs SET status=?, detail=?, error=?, eta=NULL WHERE id=?', (status, detail, error, key))

    def stage(self, key: str, detail: str, eta: float | None = None) -> None:
        with self.connect() as db:
            db.execute('UPDATE dub_jobs SET detail=?, eta=? WHERE id=?', (detail, eta, key))

    def stopping(self, key: str, status: str) -> None:
        with self.connect() as db:
            db.execute('UPDATE dub_jobs SET status=?, eta=NULL WHERE id=?', (status, key))

    def prepare(self, key: str, digests: list[str]) -> None:
        with self.connect() as db:
            existing = db.execute('SELECT digest FROM dub_segments WHERE job_id=? ORDER BY ordinal', (key,))
            if [row['digest'] for row in existing] == digests:
                return
            db.execute('DELETE FROM dub_segments WHERE job_id=?', (key,))
            db.executemany('INSERT INTO dub_segments VALUES (?, ?, ?, ?, ?)',
                           ((key, number, digest, 'Pending', '') for number, digest in enumerate(digests, 1)))

    def mark(self, key: str, indexes: list[int], status: str, error: str = '') -> None:
        with self.connect() as db:
            db.executemany('UPDATE dub_segments SET status=?, error=? WHERE job_id=? AND ordinal=?',
                           ((status, error, key, index + 1) for index in indexes))

    def warn(self, key: str, warnings: list[str]) -> None:
        with self.connect() as db:
            db.execute('UPDATE dub_jobs SET timing_warnings=? WHERE id=?', ('\n'.join(warnings), key))

    def delete(self, key: str) -> None:
        with self.connect() as db:
            db.execute('DELETE FROM dub_jobs WHERE id=?', (key,))

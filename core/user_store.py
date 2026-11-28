from __future__ import annotations

from contextlib import closing, contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import hmac
from pathlib import Path
import re
import secrets
import sqlite3
from uuid import uuid4


_USERNAME_RE = re.compile(r"^[a-z0-9._-]{3,32}$")
_VALID_STATUSES = ("pending", "approved", "rejected")


@dataclass(frozen=True)
class UserRecord:
    id: str
    username: str
    full_name: str
    status: str
    created_at: datetime
    decided_at: datetime | None = None
    decided_by: str = ""
    telegram_message_id: int | None = None


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    derived = hashlib.scrypt(password.encode("utf-8"), salt=salt, n=2**14, r=8, p=1, dklen=32)
    return f"scrypt${salt.hex()}${derived.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    parts = stored_hash.split("$")
    if len(parts) != 3 or parts[0] != "scrypt":
        return False
    try:
        salt = bytes.fromhex(parts[1])
        expected = bytes.fromhex(parts[2])
    except ValueError:
        return False
    derived = hashlib.scrypt(password.encode("utf-8"), salt=salt, n=2**14, r=8, p=1, dklen=len(expected))
    return hmac.compare_digest(derived, expected)


def normalize_username(username: str) -> str:
    return username.strip().lstrip("@").lower()


class UserStore:
    """SQLite-backed user accounts with Telegram approval workflow state."""

    def __init__(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.path = directory / "users.sqlite3"
        self.path.touch(mode=0o600, exist_ok=True)
        with self._connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("PRAGMA synchronous=NORMAL")
            db.execute(
                """CREATE TABLE IF NOT EXISTS users (
                    id TEXT PRIMARY KEY,
                    username TEXT UNIQUE NOT NULL,
                    full_name TEXT NOT NULL,
                    password_hash TEXT NOT NULL,
                    status TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    decided_at TEXT,
                    decided_by TEXT NOT NULL DEFAULT '',
                    telegram_message_id INTEGER
                )"""
            )
            db.execute(
                """CREATE TABLE IF NOT EXISTS auth_meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                )"""
            )

    @contextmanager
    def _connect(self):
        with closing(sqlite3.connect(self.path, timeout=10)) as db, db:
            db.row_factory = sqlite3.Row
            yield db

    def register(self, username: str, full_name: str, password: str, *, status: str = "pending") -> UserRecord:
        cleaned_user = normalize_username(username)
        cleaned_name = " ".join(full_name.split())
        if not cleaned_name or len(cleaned_name) < 2:
            raise ValueError("Enter your full name (at least 2 characters).")
        if not _USERNAME_RE.fullmatch(cleaned_user):
            raise ValueError("Username must be 3–32 characters using letters, numbers, '.', '_', or '-'.")
        if len(password) < 6:
            raise ValueError("Password must be at least 6 characters long.")
        if status not in _VALID_STATUSES:
            raise ValueError("Invalid account status.")

        user_id = uuid4().hex[:16]
        created = datetime.now(timezone.utc)
        pw_hash = hash_password(password)
        try:
            with self._connect() as db:
                db.execute(
                    """INSERT INTO users
                       (id, username, full_name, password_hash, status, created_at, decided_at, decided_by, telegram_message_id)
                       VALUES (?, ?, ?, ?, ?, ?, NULL, '', NULL)""",
                    (user_id, cleaned_user, cleaned_name, pw_hash, status, created.isoformat()),
                )
        except sqlite3.IntegrityError as exc:
            raise ValueError(f"Username '{cleaned_user}' is already registered.") from exc
        return UserRecord(user_id, cleaned_user, cleaned_name, status, created)

    def authenticate(self, username: str, password: str) -> UserRecord | None:
        cleaned_user = normalize_username(username)
        if not cleaned_user or not password:
            return None
        with self._connect() as db:
            row = db.execute("SELECT * FROM users WHERE username = ?", (cleaned_user,)).fetchone()
        if row is None or not verify_password(password, row["password_hash"]):
            return None
        return self._row_to_record(row)

    def get_by_id(self, user_id: str) -> UserRecord | None:
        with self._connect() as db:
            row = db.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
        return self._row_to_record(row) if row is not None else None

    def get_by_username(self, username: str) -> UserRecord | None:
        cleaned = normalize_username(username)
        if not cleaned:
            return None
        with self._connect() as db:
            row = db.execute("SELECT * FROM users WHERE username = ?", (cleaned,)).fetchone()
        return self._row_to_record(row) if row is not None else None

    def set_status(self, user_id: str, status: str, *, decided_by: str = "") -> UserRecord | None:
        if status not in _VALID_STATUSES:
            raise ValueError("Invalid account status.")
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as db:
            db.execute(
                "UPDATE users SET status = ?, decided_at = ?, decided_by = ? WHERE id = ?",
                (status, now, decided_by.strip(), user_id),
            )
            row = db.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
        return self._row_to_record(row) if row is not None else None

    def set_telegram_message_id(self, user_id: str, message_id: int) -> None:
        with self._connect() as db:
            db.execute("UPDATE users SET telegram_message_id = ? WHERE id = ?", (int(message_id), user_id))

    def delete_user(self, user_id: str) -> None:
        with self._connect() as db:
            db.execute("DELETE FROM users WHERE id = ?", (user_id,))

    def get_telegram_offset(self) -> int:
        with self._connect() as db:
            row = db.execute("SELECT value FROM auth_meta WHERE key = 'telegram_update_offset'").fetchone()
        if row is None:
            return 0
        try:
            return int(row["value"])
        except (TypeError, ValueError):
            return 0

    def set_telegram_offset(self, offset: int) -> None:
        with self._connect() as db:
            db.execute(
                """INSERT INTO auth_meta (key, value) VALUES ('telegram_update_offset', ?)
                   ON CONFLICT(key) DO UPDATE SET value = excluded.value""",
                (str(int(offset)),),
            )

    @staticmethod
    def _row_to_record(row: sqlite3.Row) -> UserRecord:
        return UserRecord(
            id=row["id"],
            username=row["username"],
            full_name=row["full_name"],
            status=row["status"],
            created_at=datetime.fromisoformat(row["created_at"]),
            decided_at=datetime.fromisoformat(row["decided_at"]) if row["decided_at"] else None,
            decided_by=row["decided_by"] or "",
            telegram_message_id=row["telegram_message_id"],
        )

from collections.abc import Callable
from hashlib import sha256
from pathlib import Path

from filelock import FileLock

from utils.atomic_file import write_atomic


class AudioCache:
    """Store verified audio and serialize generation for the same content key."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory
        directory.mkdir(parents=True, exist_ok=True, mode=0o700)

    def read(self, key: str) -> bytes | None:
        path = self.directory / f'{key}.audio'
        try:
            data = path.read_bytes()
        except FileNotFoundError:
            return None
        checksum, audio = data[:32], data[32:]
        return audio if checksum == sha256(audio).digest() else None

    def load_or_create(self, key: str, generate: Callable[[], bytes], legacy: Callable[[], bytes | None]) -> tuple[bytes, bool]:
        path = self.directory / f'{key}.audio'
        with FileLock(path.with_suffix('.lock')):
            if (audio := self.read(key)) is not None:
                return audio, True
            audio = legacy()
            cached = audio is not None
            if audio is None:
                audio = generate()
            write_atomic(path, sha256(audio).digest() + audio)
            return audio, cached

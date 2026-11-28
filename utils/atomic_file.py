from pathlib import Path
from tempfile import NamedTemporaryFile


def write_atomic(path: Path, payload: bytes) -> None:
    with NamedTemporaryFile(dir=path.parent, prefix='.writing-', delete=False) as handle:
        scratch = Path(handle.name)
        try:
            handle.write(payload)
            handle.close()
            scratch.replace(path)
        finally:
            scratch.unlink(missing_ok=True)

"""Атомарная запись с ограниченным ожиданием блокировок файлов Windows."""
from __future__ import annotations

from contextlib import contextmanager
import os
from pathlib import Path
import tempfile
import time


def replace_with_retry(source: Path, target: Path, *, timeout: float = 5.) -> None:
    """Сохранить старый target до успешной замены; ошибки доступа не обходить."""
    deadline = time.monotonic() + timeout
    delay = .01
    while True:
        try:
            source.replace(target)
            return
        except OSError as exc:
            remaining = deadline - time.monotonic()
            # Access denied, sharing violation, lock violation. Other I/O errors
            # (including a full disk) must reach the caller immediately.
            if getattr(exc, 'winerror', None) not in (5, 32, 33) or remaining <= 0:
                raise
            time.sleep(min(delay, remaining))
            delay = min(delay * 2, .25)


@contextmanager
def atomic_output(target: Path):
    """Уникальный .tmp в том же каталоге; читатели не видят его как часть."""
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f'.{target.stem}.', suffix=f'{target.suffix}.tmp', dir=target.parent)
    os.close(fd)
    temporary = Path(name)
    try:
        yield temporary
        replace_with_retry(temporary, target)
    finally:
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            # Do not replace a checkpoint/serialization error with cleanup failure.
            pass


def atomic_text(target: Path, text: str) -> None:
    with atomic_output(target) as temporary:
        with temporary.open('w', encoding='utf-8', newline='') as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())

"""Journal custody: identity storage, rollback watermark and consistent backups."""
from __future__ import annotations

import os
from pathlib import Path
import sqlite3

from ..contracts import Hold, require
from ..journal import Journal


def save_identity(path, identity: str) -> None:
    """Write the journal identity to a new 0600 file. Keep it apart from the journal.

    Prefer a secrets manager in production. Never place this file next to the
    journal or in the same backup set.
    """
    require(type(identity) is str and 16 <= len(identity) <= 128, "invalid_request")
    fd = os.open(Path(path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(identity)
        f.flush()
        os.fsync(f.fileno())


def load_identity(path) -> str:
    p = Path(path)
    require(p.is_file() and not p.is_symlink(), "journal_identity")
    require((p.stat().st_mode & 0o077) == 0, "journal_identity")
    return p.read_text().strip()


class Watermark:
    """Durable high-water mark of the journal ``sequence``, kept outside the journal.

    Store it on separate media or a separate service from the journal and its
    backups. Opening a journal below the mark fails, which detects a restored or
    substituted older copy that would otherwise undercount exposure.
    """
    def __init__(self, path):
        self.path = Path(path).absolute()

    def read(self) -> int:
        try:
            return int(self.path.read_text())
        except FileNotFoundError:
            return 0
        except ValueError:
            raise Hold("Disclosure withheld", "journal_identity") from None

    def update(self, journal: Journal) -> int:
        value = journal.sequence()
        require(value >= self.read(), "journal_identity")
        tmp = self.path.with_name(self.path.name + ".tmp")
        with open(tmp, "w") as f:
            f.write(str(value))
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, self.path)
        return value


def open_journal(path, identity: str, watermark: Watermark) -> Journal:
    """Open a journal and refuse any copy older than the recorded watermark."""
    journal = Journal(path, identity, min_sequence=watermark.read())
    watermark.update(journal)
    return journal


def backup(journal: Journal, destination) -> int:
    """Consistent online copy using SQLite's backup API. Returns the copied sequence.

    The copy contains no identity, so it is useless without the separately held
    identity. Restoring it is only safe if its sequence is not below the watermark;
    otherwise :func:`open_journal` refuses it. Never restore a backup to regain service.
    """
    dest = Path(destination).absolute()
    require(not dest.exists(), "invalid_request")
    src = sqlite3.connect(journal.path.as_uri() + "?mode=ro", uri=True)
    try:
        out = sqlite3.connect(dest)
        try:
            src.backup(out)
        finally:
            out.close()
    finally:
        src.close()
    os.chmod(dest, 0o600)
    return Journal(dest, journal.identity).sequence()

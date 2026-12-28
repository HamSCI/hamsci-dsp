"""Share IRI point results between processes on one machine.

Every hf-timestd metrology process asks IRI-2020 for the same ~15 points at
the same second, and each answer is a ~0.1 s Fortran run.  With
``HAMSCI_IRI_SHARE_DIR`` set (a directory in tmpfs all of them can write),
the first process to need a point runs the model and the others read its
numbers.  The key is the exact model input, to the second and to the last
digit of the position, so a hit is the value the model would have returned.

Unset, or on any trouble at all, the caller just runs the model.
"""

import fcntl
import hashlib
import json
import logging
import os
import time
from typing import Callable, Dict

logger = logging.getLogger(__name__)

ENV_DIR = "HAMSCI_IRI_SHARE_DIR"
WAIT_S = 2.0  # longest wait for another process's run of the same point
KEEP_S = 1800.0  # files older than this are removed


def shared(key: str, compute: Callable[[], Dict[str, float]]) -> Dict[str, float]:
    """``compute()``, or the result another process stored for ``key``."""
    folder = os.environ.get(ENV_DIR)
    if not folder:
        return compute()
    lock = None
    path = ""
    try:
        os.makedirs(folder, exist_ok=True)
        path = os.path.join(folder, hashlib.sha1(key.encode()).hexdigest())
        got = _read(path, key)
        if got is not None:
            return got
        lock = open(path + ".lock", "w")
        give_up = time.monotonic() + WAIT_S
        while True:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() > give_up:
                    break
                time.sleep(0.01)
        got = _read(path, key)
        if got is not None:
            lock.close()
            return got
    except Exception as exc:
        logger.debug("IRI share unavailable: %s", exc)
        path = ""
    try:
        values = compute()
        if path:
            _write(folder, path, key, values)
        return values
    finally:
        if lock is not None:
            lock.close()


def _read(path: str, key: str):
    try:
        with open(path) as f:
            doc = json.load(f)
        return doc["values"] if doc["key"] == key else None
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _write(folder: str, path: str, key: str, values: Dict[str, float]) -> None:
    try:
        tmp = f"{path}.{os.getpid()}.tmp"
        with open(tmp, "w") as f:
            json.dump({"key": key, "values": values}, f)  # repr floats: exact
        os.replace(tmp, path)
        old = time.time() - KEEP_S
        for entry in os.scandir(folder):
            if entry.stat().st_mtime < old:
                os.unlink(entry.path)
    except Exception as exc:
        logger.debug("IRI share write failed: %s", exc)

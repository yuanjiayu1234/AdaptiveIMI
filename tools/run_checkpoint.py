"""Durable, exclusive checkpoints for offline jobs; no GPU dependencies."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    fd, name = tempfile.mkstemp(prefix='.checkpoint-', dir=path.parent)
    try:
        with os.fdopen(fd, 'w') as f:
            json.dump(value, f, sort_keys=True, allow_nan=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(name, path)
        directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        if os.path.exists(name):
            os.unlink(name)


class CheckpointRun:
    def __init__(self, directory, identity):
        self.directory = Path(directory)
        self.identity = identity

    def __enter__(self):
        self.directory.mkdir(parents=True, exist_ok=True)
        self.lock = (self.directory/'.run.lock').open('a')
        try:
            fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            self.lock.close()
            raise RuntimeError('output directory locked by another run') from exc
        try:
            path = self.directory/'identity.json'
            if path.exists():
                if json.loads(path.read_text()) != self.identity:
                    raise ValueError('checkpoint identity mismatch')
            else:
                atomic_json(path, self.identity)
            (self.directory/'units').mkdir(exist_ok=True)
        except BaseException:
            self.lock.close()
            raise
        return self

    def __exit__(self, *args):
        self.lock.close()

    def path(self, key):
        return self.directory/'units'/(digest(key)+'.json')

    def read(self, key):
        path = self.path(key)
        if not path.exists():
            return None
        payload = json.loads(path.read_text())
        if payload['key'] != key or digest(payload['rows']) != payload['sha256']:
            raise ValueError('checkpoint checksum mismatch')
        return payload['rows']

    def commit(self, key, rows):
        if self.path(key).exists():
            raise ValueError('checkpoint already committed')
        atomic_json(self.path(key), dict(key=key, rows=rows, sha256=digest(rows)))


def read_jsonl(path):
    """Recover only an unterminated damaged tail; never skip interior corruption."""
    path = Path(path)
    if not path.exists():
        return []
    data = path.read_bytes()
    lines = data.splitlines(keepends=True)
    rows = []
    offset = 0
    for i, line in enumerate(lines):
        try:
            row = json.loads(line)
        except (ValueError, UnicodeDecodeError):
            if i != len(lines)-1 or line.endswith(b'\n'):
                raise ValueError(f'corrupt JSONL record in {path} at byte {offset}')
            backup = path.with_name(path.name+f'.incomplete-{time.time_ns()}')
            with backup.open('xb') as f:
                f.write(line); f.flush(); os.fsync(f.fileno())
            with path.open('r+b') as f:
                f.truncate(offset); f.flush(); os.fsync(f.fileno())
            return rows
        rows.append(row)
        offset += len(line)
    if data and not data.endswith(b'\n'):
        with path.open('ab') as f:
            f.write(b'\n'); f.flush(); os.fsync(f.fileno())
    return rows

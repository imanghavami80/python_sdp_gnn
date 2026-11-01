"""Archive dependencies use the same checksum enforcement as release bytecode."""
import hashlib
import io
import sys
import tarfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import extract_promise_cfg as cfg


def archive_spec():
    payload = b'fixed dependency bytes'
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode='w:gz') as tar:
        info = tarfile.TarInfo('release/lib/dependency.jar')
        info.size = len(payload)
        tar.addfile(info, io.BytesIO(payload))
    archive = buffer.getvalue()
    spec = dict(url='https://example.invalid/release.tar.gz',
                archive_sha256=hashlib.sha256(archive).hexdigest(),
                members=[dict(path='release/lib/dependency.jar', sha256=hashlib.sha256(payload).hexdigest())])
    return archive, spec


def test_pinned_dependency_download_and_cache_repair(tmp_path, monkeypatch):
    archive, spec = archive_spec()
    calls = []
    def fetch(*args, **kwargs):
        calls.append(1)
        return io.BytesIO(archive)
    monkeypatch.setattr(cfg, 'open_url', fetch)
    paths, status = cfg.ensure_official_release_bytecode('dependency', tmp_path, specification=spec)
    assert status == 'download' and len(calls) == 1
    _, status = cfg.ensure_official_release_bytecode('dependency', tmp_path, specification=spec)
    assert status == 'cache' and len(calls) == 1
    paths[0].write_bytes(b'tampered')
    _, status = cfg.ensure_official_release_bytecode('dependency', tmp_path, specification=spec)
    assert status == 'download' and len(calls) == 2
    assert hashlib.sha256(paths[0].read_bytes()).hexdigest() == spec['members'][0]['sha256']


@pytest.mark.parametrize('tamper', ['archive', 'member'])
def test_dependency_checksum_failure_is_not_accepted(tmp_path, monkeypatch, tamper):
    archive, spec = archive_spec()
    if tamper == 'archive':
        spec['archive_sha256'] = '0'*64
    else:
        spec['members'][0]['sha256'] = '0'*64
    monkeypatch.setattr(cfg, 'open_url', lambda *args, **kwargs: io.BytesIO(archive))
    with pytest.raises(RuntimeError, match='checksum mismatch'):
        cfg.ensure_official_release_bytecode('dependency', tmp_path, specification=spec)

"""Integrity checks shared by the short refinement calculations."""
import hashlib
import json
from pathlib import Path


def verify_complete(directory):
    directory=Path(directory); path=directory/'complete.json'
    if not path.exists(): return False
    record=json.loads(path.read_text())
    files=record.get('files',record.get('sha256'))
    if not isinstance(files,dict): raise RuntimeError('Unknown completion manifest')
    for name,digest in files.items():
        candidate=directory/name
        if candidate.parent!=directory or not candidate.is_file():
            raise RuntimeError('Invalid completion-manifest path')
        if hashlib.sha256(candidate.read_bytes()).hexdigest()!=digest:
            raise RuntimeError(f'Completed checkpoint checksum failed: {candidate}')
    return True


def seal_record(record):
    out=dict(record)
    raw=json.dumps(record,sort_keys=True,allow_nan=False).encode()
    out['_record_sha256']=hashlib.sha256(raw).hexdigest()
    return out


def read_record(path):
    out=json.loads(Path(path).read_text()); digest=out.pop('_record_sha256',None)
    if digest is None: raise RuntimeError('Incomplete-run checkpoint has no integrity digest')
    raw=json.dumps(out,sort_keys=True,allow_nan=False).encode()
    if hashlib.sha256(raw).hexdigest()!=digest: raise RuntimeError('Pair checkpoint checksum failed')
    return out

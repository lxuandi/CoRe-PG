"""Portable JSON, provenance and exact quote validation (Python 3.10+)."""
import hashlib
import json
import os
import tempfile
from pathlib import Path


class ValidationError(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise ValidationError(message)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                    separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def write(path, value):
    """Atomic replace: interruption cannot leave a half-written accepted result."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(prefix=path.name+'.', suffix='.tmp', dir=path.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8', newline='\n') as f:
            json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
            f.write('\n')
            f.flush()
            os.fsync(f.fileno())
        os.replace(temp, path)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)


def quotes(value, text, required=True):
    require(isinstance(value, list), 'quotes must be an array')
    if required:
        require(bool(value), 'at least one verbatim evidence quote required')
    spans = []
    for quote in value:
        require(isinstance(quote, str) and quote.strip(), 'blank evidence quote')
        require(quote in text, 'evidence quote is not verbatim in the supplied text')
        starts, pos = [], 0
        while (pos := text.find(quote, pos)) >= 0:
            starts.append(pos)
            pos += max(1, len(quote))
        spans.append({'quote': quote, 'occurrences': [{'start': s, 'end': s+len(quote)} for s in starts]})
    return spans


def index_by_id(items, what):
    require(isinstance(items, list), what+' must be an array')
    out = {}
    for item in items:
        require(isinstance(item, dict), what+' contains a non-object')
        key = item.get('id')
        require(isinstance(key, str) and key.strip(), what+' missing string id')
        require(key not in out, what+' duplicate id: '+key)
        out[key] = item
    return out


def harmonic(p, r):
    return 2*p*r/(p+r) if p+r else 0.0

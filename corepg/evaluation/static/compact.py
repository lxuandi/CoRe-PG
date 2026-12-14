"""Lossless JSON key compression. Text, evidence, IDs, decisions and all fields are preserved."""
import json
import re
from .common import require

FORMAT = 'semantic-keys/1'
KEYS = {'id':'i', 'kind':'k', 'statement':'s', 'actor':'a', 'condition':'c',
        'polarity':'p', 'modality':'m', 'occurrence':'o', 'quotes':'q', 'reason':'r',
        'prediction_id':'pi', 'reference_id':'ri', 'decision':'d', 'covers':'cv', 'label':'l'}
REVERSE = {v:k for k,v in KEYS.items()}


def _translate(value, mapping):
    if isinstance(value, list):
        return [_translate(x, mapping) for x in value]
    if isinstance(value, dict):
        result = {}
        for key, item in value.items():
            out = mapping.get(key, key)
            require(out not in result, 'compact JSON key collision: '+out)
            result[out] = _translate(item, mapping)
        return result
    return value


def encode(value):
    # Reject ambiguous pre-existing short keys; textual values are never rewritten.
    def check(obj):
        if isinstance(obj, dict):
            require(not set(obj) & set(REVERSE), 'reserved compact key in canonical object')
            for x in obj.values(): check(x)
        elif isinstance(obj, list):
            for x in obj: check(x)
    check(value)
    return _translate(value, KEYS)


def decode(value):
    return _translate(value, REVERSE)


def instructions():
    aliases = ','.join(f'{v}={k}' for k,v in KEYS.items())
    return ('\nJSON key aliases (input/output): '+aliases+'. '
            'All fields/values and semantic rules remain required; change keys only. '
            'Give concise evidence reasons without repeating the rubric; retain sufficient exact quotes.\n')


def compact_rubric(text):
    # Replace keys only in illustrated JSON schemas, never semantic rubric words or evidence text.
    return re.sub(r'"([A-Za-z_]+)"(?=\s*:)',
                  lambda m: json.dumps(KEYS.get(m.group(1), m.group(1))), text)

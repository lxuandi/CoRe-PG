"""Extract only already-generated ORG text for the LIEC judge.

This adapter never completes a graph, drops repeated edges, or borrows PRG/gold
content. Original prediction files remain immutable. A recovered prefix remains
an incomplete prediction and is deliberately presented with its existing errors.
"""
from __future__ import annotations

import json
import re

EXTRACTION_VERSION = 'org_text_recovery_v1'
_ORG_FIELD = re.compile(r'(?m)^[ \t]*"org"\s*:\s*"')
_LATER_FIELD = re.compile(r'"\s*,\s*"[^"\r\n]+"\s*:')
_JSON_ESCAPE = re.compile(r'\\(?:["\\/bfnrt]|u[0-9a-fA-F]{4})')


def _prefix_state(text):
    """Track JSON structural state without interpreting graph labels."""
    depth = arrays = 0
    quote = escaped = False
    for char in text:
        if quote:
            if escaped:
                escaped = False
            elif char == '\\':
                escaped = True
            elif char == '"':
                quote = False
        elif char == '"':
            quote = True
        elif char == '{':
            depth += 1
        elif char == '}':
            depth -= 1
        elif char == '[':
            arrays += 1
        elif char == ']':
            arrays -= 1
    return depth, arrays, quote


def _decode_existing_escapes(text):
    """One pass; preserve unknown and unfinished escape sequences verbatim."""
    def decode(match):
        return json.loads('"' + match.group() + '"')
    decoded = _JSON_ESCAPE.sub(decode, text)
    # Combine a valid UTF-16 surrogate pair; do not alter other characters.
    return re.sub(r'[\ud800-\udbff][\udc00-\udfff]',
                  lambda m: chr(0x10000 + ((ord(m[0][0])-0xd800)<<10)
                                + ord(m[0][1])-0xdc00), decoded)


def prepare_scoring_input(record):
    """Return text/status/source_span and truncation metadata, without scoring.

    source_span is the half-open raw-completion content span, excluding the ORG
    quote delimiters. Recovery requires one top-level, line-start double-quoted
    ORG field. A missing closing quote is accepted only when generation hit its
    output limit. Bare internal quotes are preserved only when the final ORG
    boundary is unambiguous; extra object fields are rejected.
    """
    result = {
        'text': '', 'status': 'missing_org', 'source_span': None,
        'output_truncated': bool(record.get('hit_output_limit')),
        'string_truncated': False, 'extraction_version': EXTRACTION_VERSION,
        'reason': '',
    }
    original = record.get('model_output')
    if isinstance(original, str) and original.strip():
        result.update(text=original, status='unchanged', reason='saved_org_preserved')
        return result
    raw = record.get('completion')
    if not isinstance(raw, str) or not raw.strip():
        result['reason'] = 'no_raw_completion'
        return result
    if not raw.lstrip().startswith('{'):
        result.update(status='ambiguous_org', reason='root_is_not_a_json_object')
        return result
    candidates = [m for m in _ORG_FIELD.finditer(raw)
                  if _prefix_state(raw[:m.start()]) == (1, 0, False)]
    if not candidates:
        result['reason'] = 'no_identifiable_top_level_org_string'
        return result
    if len(candidates) != 1:
        result.update(status='ambiguous_org', reason='multiple_top_level_org_fields')
        return result
    start = candidates[0].end()
    suffix = raw[start:]
    # A later property can otherwise be mistaken for the end of a malformed
    # string. It is safer to leave this prediction unresolved.
    if _LATER_FIELD.search(suffix):
        result.update(status='ambiguous_org', reason='possible_later_object_field')
        return result
    closing = re.search(r'"\s*}\s*$', suffix)
    if closing:
        slash_count = len(suffix[:closing.start()]) - len(suffix[:closing.start()].rstrip('\\'))
        if slash_count % 2:
            closing = None  # An escaped quote cannot terminate the ORG string.
    end = start + closing.start() if closing else None
    if end is None:
        try:
            _, consumed = json.JSONDecoder().raw_decode('"' + suffix)
        except json.JSONDecodeError:
            consumed = None
        if consumed is not None and not ('"' + suffix)[consumed:].strip():
            # The ORG string itself closed; only the outer object is missing.
            end = start + consumed - 2
        elif not result['output_truncated']:
            result.update(status='ambiguous_org', reason='unclosed_org_without_output_limit')
            return result
        else:
            end = len(raw)
            result['string_truncated'] = True
    content = raw[start:end]
    # A root-level key looking like ORG inside the candidate may indicate a
    # duplicate field after an unescaped quote. Never select one opportunistically.
    if _ORG_FIELD.search(content):
        result.update(status='ambiguous_org', reason='possible_duplicate_org_field')
        return result
    result.update(text=_decode_existing_escapes(content), source_span=[start, end])
    if not result['text'].strip():
        result['reason'] = 'explicit_org_is_empty'
        return result
    result.update(status=('recovered_partial_org' if result['string_truncated']
                          else 'recovered_complete_org'),
                  reason='existing_org_text_only')
    return result

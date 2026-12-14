"""Lossless promotion of uniquely labelled A/B/C/D objects; no semantic repairs."""
import copy

from .common import digest, require
from .compact import decode
from .scoring import envelope

VERSION = 'paged-joint-alias-nesting/1'
ALIASES = {'A'}
FIELDS = {'facts_status', 'graph_status', 'fact_issues', 'graph_issues',
          'facts', 'graph', 'audit', 'alignment'}


def normalize_alias_nesting(value, payload):
    result = copy.deepcopy(value)
    expected = {s['id'] for s in payload['samples']}
    events = []
    if not isinstance(result, dict) or not isinstance(result.get('samples'), list):
        return result, events
    for sample in result['samples']:
        if not isinstance(sample, dict) or sample.get('id') not in expected:
            continue
        original = sample.get('predictions')
        if not isinstance(original, dict):
            continue
        found, paths = {}, {}

        def collect(alias, entry, path):
            # Inspect only direct alias children, never hunt for names in facts/graphs.
            if alias not in ALIASES or alias in found or not isinstance(entry, dict):
                raise ValueError('Unknown, duplicate or nonobject alias')
            if not FIELDS <= set(entry) or not set(entry) <= FIELDS | ALIASES:
                raise ValueError('Missing or unexpected fields: cannot move this object safely')
            found[alias] = {key: entry[key] for key in FIELDS}
            paths[alias] = path
            for key, child in entry.items():
                if key in ALIASES:
                    collect(key, child, path+'/'+key)

        try:
            for alias, entry in original.items():
                collect(alias, entry, 'predictions/'+alias)
        except ValueError:
            continue  # Fail closed: leave this sample unmodified for envelope validation.
        if set(found) != ALIASES or found == original:
            continue
        # All semantic fields are copied byte-for-byte as JSON values; only paths move.
        sample['predictions'] = {alias: found[alias] for alias in 'A'}
        for alias in 'A':
            if paths[alias] != 'predictions/'+alias:
                events.append({'policy': VERSION, 'sample_id': sample['id'], 'alias': alias,
                               'from': paths[alias], 'to': 'predictions/'+alias,
                               'preserved_fields_digest': digest(found[alias]),
                               'operation': 'Move uniquely labelled complete alias object; semantic values unchanged.'})
    return result, events


def validated_response(value, payload, input_digest):
    canonical = decode(value)
    normalized, events = normalize_alias_nesting(canonical, payload)
    decoded, samples = envelope(normalized, payload, input_digest)
    for sample in samples.values():
        for prediction in sample['predictions'].values():
            require(not (ALIASES & set(prediction)),
                    'ambiguous or incomplete nested aliases; structural recovery refused')
    return decoded, samples, events

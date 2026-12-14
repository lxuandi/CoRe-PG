"""Audited removal of redundant JSON fields; conflicting values always fail."""
import json

from .common import digest, require
from .response_structure import validated_response


class ObjectPairs(list):
    pass


def parse_response(text):
    events = []

    def invalid_constant(value):
        raise ValueError('Nonfinite JSON constant: ' + value)

    def visit(value, path):
        if isinstance(value, ObjectPairs):
            result, counts = {}, {}
            for key, child in value:
                child_path = path + '/' + key.replace('~', '~0').replace('/', '~1')
                normalized = visit(child, child_path)
                counts[key] = counts.get(key, 0) + 1
                if key in result:
                    # Includes type checks: true != 1, [] != {}, 1 != 1.0.
                    require(digest(result[key]) == digest(normalized),
                            'Conflicting duplicate JSON key at ' + child_path)
                    events.append({'policy': 'identical-json-fields/1',
                                   'operation': 'collapse_identical_duplicate',
                                   'path': child_path, 'occurrence': counts[key],
                                   'preserved_value_digest': digest(normalized)})
                else:
                    result[key] = normalized
            return result
        if isinstance(value, list):
            return [visit(child, path + '/' + str(i)) for i, child in enumerate(value)]
        return value

    value = json.loads(text, object_pairs_hook=ObjectPairs, parse_constant=invalid_constant)
    return visit(value, ''), events


def read_response(text, payload, input_digest):
    value, duplicates = parse_response(text)
    decoded, samples, nesting = validated_response(value, payload, input_digest)
    return decoded, samples, duplicates + nesting

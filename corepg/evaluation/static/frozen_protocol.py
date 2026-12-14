"""Shared target phase followed by bounded prediction batches; no target re-extraction."""
import copy
import json
from .common import digest, require
from .validation import validate_target
from .prompts import SYSTEM, FACT_RULES, FACT_EXAMPLE
from .protocol import prompt as legacy_prompt
from .response_json import parse_response

VERSION = 'paged-frozen-target-ablation/1'
FIELDS = {'facts_status', 'graph_status', 'fact_issues', 'graph_issues', 'facts', 'graph', 'audit', 'alignment'}


def messages(payload):
    signature = digest(payload)
    common = (SYSTEM + '\nCopy these supplied identifiers exactly: protocol=' + VERSION
              + ', input_digest=' + signature + ', id=' + payload['id'] + '.\n')
    if payload['stage'] == 'target':
        rubric = '''Build or review ONE COMPLETE shared target inventory from SOURCE and reference_graph.
No model prediction is available. This inventory will be frozen for all models in the comparison.
SOURCE is authoritative. Reference and previous_targets are fallible aids. Resolve disagreements
in favor of explicit SOURCE evidence; a faulty/incomplete reference alone does not justify
needs_review. Preserve all task-relevant explicit source facts, including control, termination,
local sequence and data direction. Bare Start/End or actor headings alone are not facts.
Use the same atomic granularity as the supplied FACT RULES. Do not cap or abbreviate the inventory.
If SOURCE leaves essential meaning unresolved, retain needs_review, explain the actual ambiguity
and preserve extractable facts. Do not mark ambiguity resolved merely to make a numeric score.
No externally supplied previous status is binding. Keep exact SOURCE quotes and stable occurrence
identities. An ok inventory requires nonempty facts and issues=[].
Return exactly {"protocol":"SUPPLIED_PROTOCOL","input_digest":"SUPPLIED_DIGEST","id":"SUPPLIED_ID",
"target":{"status":"ok|needs_review","issues":[],"facts":[FACT_OBJECT]}}.
'''
        text = common + rubric + '\nFACT RULES\n' + FACT_RULES + '\nFACT EXAMPLE\n' + json.dumps(FACT_EXAMPLE)
    else:
        aliases = ', '.join(payload['predictions'])
        rubric = '''Evaluate ONLY the supplied predictions for this ONE source. Aliases conceal model identity.
The provided frozen_target is an immutable shared inventory. DO NOT derive, rewrite, extend,
renumber, paraphrase or output it again. Use its exact fact IDs for audit coverage. If its status
is needs_review, return audit=null; fact extraction and graph alignment can still proceed under
the existing rules. Target uncertainty must never be replaced by a numeric zero.
Extract each prediction literally, independently of SOURCE/reference and other predictions.
Wrong, incomplete or structurally poor model output remains as-is. Never repair model content.
Then audit against SOURCE and frozen_target, and align to reference_graph. SOURCE remains the
authority for evidence support, even when evaluating against a frozen target for coverage.
For the rules below, 'target.status' means 'frozen_target.status'.
Return exactly {"protocol":"SUPPLIED_PROTOCOL","input_digest":"SUPPLIED_DIGEST","id":"SUPPLIED_ID",
"target_digest":"SUPPLIED_TARGET_DIGEST","predictions":{"ALIAS":PREDICTION_RESULT,...}}.
There is NO output target field and NO samples array. Copy target_digest exactly from the input.
All aliases must be direct siblings under predictions, with no omitted or extra aliases.
'''
        rules = legacy_prompt(signature).split('PREDICTION_RESULT:\n', 1)[1]
        rules = rules.split('Before returning, verify', 1)[0]
        text = common + rubric + '\nRequired aliases: ' + aliases + '\nPREDICTION_RESULT:\n' + rules
        text += '\nVerify every supplied alias, fact, verbatim quote, audit item and one-to-one alignment before returning.\n'
    return [{'role': 'system', 'content': text},
            {'role': 'user', 'content': json.dumps(payload, ensure_ascii=False, separators=(',', ':'))}]


def parse_and_validate(text, payload):
    value, events = parse_response(text)
    require(isinstance(value, dict), 'Response must be one JSON object')
    require(value.get('protocol') == VERSION and value.get('input_digest') == digest(payload)
            and value.get('id') == payload['id'], 'Response identifiers mismatch')
    if payload['stage'] == 'target':
        require(set(value) == {'protocol', 'input_digest', 'id', 'target'}, 'Unexpected target response fields')
        validate_target(value['target'], {'source': payload['source']})
        return value, events
    require(set(value) == {'protocol', 'input_digest', 'id', 'target_digest', 'predictions'}, 'Unexpected prediction response fields')
    require(value['target_digest'] == payload['target_digest'] == digest(payload['frozen_target']), 'Frozen target digest mismatch')
    expected = set(payload['predictions'])
    original = value['predictions']
    require(isinstance(original, dict), 'Predictions must be an object')
    # Retain the prior lossless alias-nesting recovery, restricted to this batch's exact aliases.
    found, paths = {}, {}
    def collect(alias, item, path):
        require(alias in expected and alias not in found and isinstance(item, dict), 'Unknown/duplicate/nonobject prediction alias')
        require(FIELDS <= set(item) and set(item) <= FIELDS | expected, 'Incomplete or unexpected prediction fields: ' + alias)
        found[alias] = {k: copy.deepcopy(item[k]) for k in FIELDS}
        paths[alias] = path
        for key in item:
            if key in expected:
                collect(key, item[key], path + '/' + key)
    for alias, item in original.items():
        collect(alias, item, 'predictions/' + alias)
    require(set(found) == expected, 'Missing/extra prediction aliases')
    for alias in expected:
        if paths[alias] != 'predictions/' + alias:
            events.append({'operation': 'promote_unique_complete_alias', 'alias': alias, 'from': paths[alias],
                           'to': 'predictions/' + alias, 'preserved_value_digest': digest(found[alias])})
    value['predictions'] = {a: found[a] for a in payload['predictions']}
    return value, events

"""Small, auditable ORG grammar. Arbitrary prose is never guessed or discarded."""
import re

from .graph import ProtocolError


def linear_prose(text):
    """Accept only a complete, explicitly ordered action list.

    No conjunction splitting, anaphora resolution, condition or loop guessing.
    Does not invent Start/End nodes or source facts.
    """
    markers = r'(?:first(?:ly)?|then|next|after that|finally|首先|然后|接着|最后|一开始先)'
    # A single introductory 'first' followed by an ordinary compound sentence
    # is not enough: require at least two explicit sequence markers.
    pattern = re.compile(r'(?:^|[.;。；,，]\s*)(' + markers + r')[,，:]?\s*', re.I)
    matches = list(pattern.finditer(text.strip()))
    if len(matches) < 2 or matches[0].start() != 0:
        raise ProtocolError('unsupported_prose_requires_structured_review', text[:120])
    actions = []
    for i, match in enumerate(matches):
        action = text[match.end():matches[i+1].start() if i+1 < len(matches) else len(text)].strip().rstrip('.。;；').strip()
        if not action or re.search(r'\b(if|otherwise|unless|while|until|meanwhile|twice|parallel|simultaneously|requires|generates)\b|如果|否则|同时|重复|直到', action, re.I):
            raise ProtocolError('unsupported_prose_requires_structured_review', text[:120])
        if re.search(r'[.;。；\n]|->|→', action):
            raise ProtocolError('unsupported_prose_requires_structured_review', text[:120])
        actions.append(action)
    # Plain repeated names cannot express occurrence identity in arrow syntax.
    if len({a.casefold() for a in actions}) != len(actions):
        raise ProtocolError('ambiguous_prose_repeated_action', text[:120])
    return '\n'.join(f'{a} -> {b}' for a, b in zip(actions, actions[1:]))


def normalize_org(raw):
    if len(raw) > 2_000_000:
        raise ProtocolError('invalid_org_text')
    changes, lines = [], []
    if '\n' not in raw and '\\n' in raw:
        raw = raw.replace('\\n', '\n')
        changes.append('double_escaped_newline_decoded')
    if not any(arrow in raw for arrow in ('->', '→', '⟶', '⇒')):
        return linear_prose(raw.strip()), ['explicit_linear_prose_normalized']
    for raw_line in raw.splitlines():
        line = raw_line.strip()
        if not line or line.startswith('```'):
            lines.append(line)
            continue
        cleaned = re.sub(r'^\s*(?:[-*•]\s+|\d+[.)]\s+)', '', line)
        if cleaned != line: changes.append('list_marker_removed')
        line = cleaned.replace('⟶', '->').replace('⇒', '->')
        if line != cleaned: changes.append('arrow_glyph_normalized')
        if re.fullmatch(r'(?:In the (?:morning|afternoon|evening)|Every [\w -]+)\s*:', line, re.I):
            # Retain the temporal statement as an unbound annotation. Its exact
            # attachment to an edge/action is not asserted by this notation.
            lines.append('TextAnnotation(' + line[:-1].strip() + ')')
            changes.append('temporal_header_preserved_as_unbound_annotation')
            continue
        # Only declared presentation titles. Temporal/condition headers remain
        # unsupported, e.g. 'Every 2 months:' must not lose its constraint.
        if re.fullmatch(r'(?:(?:the )?[\w -]+ (?:process|workflow)|process|workflow|to process)\s*:', line, re.I):
            changes.append('presentation_title:' + line)
            continue
        lines.append(line)
    return '\n'.join(lines), changes

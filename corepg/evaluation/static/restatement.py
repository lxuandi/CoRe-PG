"""Appendix A.2. Keep the original evidence score alongside its reported value."""
import difflib
import re


def similarity(source,raw):
    words=lambda text:re.findall(r'\w+',text.lower())
    return difflib.SequenceMatcher(None,words(source),words(raw),autojunk=False).ratio()


def classify(source,raw):
    ratio=similarity(source,raw)
    # Explicit graph notation prevents the restatement adjustment under this narrow rule.
    graph_notation=bool(re.search(r'->|=>|→|⇒|"(?:edges|nodes|SequenceFlow)"\s*:',raw))
    return {'word_sequence_similarity':ratio,'explicit_graph_notation':graph_notation,
            'flagged':bool(raw.strip()) and ratio>=.90 and not graph_notation,
            'exact_copy':raw.strip()==source.strip() and bool(raw.strip())}


def report_score(source, raw, original):
    flags = classify(source, raw)
    applies = flags["flagged"] and original is not None and original > 0
    return {**flags, "applied": applies, "original": original,
            "reported": 0.5 if applies else original}

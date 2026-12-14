def zero(reason, *, eligible=False):
    return {'status': reason, 'score': 0.0, 'precision': 0.0, 'recall': 0.0, 'reference_eligible': eligible}


def pending(reason):
    return {'status': 'pending', 'score': None, 'reason': reason}

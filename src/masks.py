"""Legal attacker masks. Convention: observed_mask[j] = True means VISIBLE to the imputer.

Pilot threat model: N empty, H = {target}, O = all other features, attacker hides
EXACTLY `budget` features of the removable set R subset O. C = O minus A.
"""
import itertools

import torch


def base_mask(d, target):
    m = torch.ones(d, dtype=torch.bool)
    m[target] = False
    return m


def candidate_masks(d, target, budget, removable=None, min_visible=1):
    """All legal masks [K, d] hiding target plus exactly `budget` removable features."""
    removable = [j for j in (removable if removable is not None else range(d)) if j != target]
    base = base_mask(d, target)
    if int(base.sum()) - budget < min_visible:
        raise ValueError("budget leaves fewer than min_visible context features")
    combos = list(itertools.combinations(removable, budget))
    masks = base.repeat(len(combos), 1)
    for k, c in enumerate(combos):
        masks[k, list(c)] = False
    return masks


def assert_legal(masks, d, target, budget, removable=None, min_visible=1):
    removable = set(j for j in (removable if removable is not None else range(d)) if j != target)
    masks = masks.reshape(-1, d)
    assert not masks[:, target].any(), "target must stay hidden"
    hidden = ~masks
    hidden[:, target] = False
    assert (hidden.sum(1) == budget).all(), "wrong deletion budget"
    for j in range(d):
        if j not in removable and j != target:
            assert not hidden[:, j].any(), f"non-removable feature {j} hidden"
    assert (masks.sum(1) >= min_visible).all()

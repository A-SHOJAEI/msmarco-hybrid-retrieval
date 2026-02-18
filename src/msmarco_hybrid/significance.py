from __future__ import annotations

import random
from typing import Sequence


def paired_bootstrap_pvalue(
    candidate: Sequence[float],
    reference: Sequence[float],
    n_samples: int,
    seed: int,
) -> dict[str, float]:
    if len(candidate) != len(reference):
        raise ValueError("candidate/reference lengths must match for paired bootstrap")
    if len(candidate) == 0:
        return {"delta": 0.0, "p_value": 1.0}

    rng = random.Random(seed)
    n = len(candidate)

    base_delta = sum(c - r for c, r in zip(candidate, reference)) / n

    worse_or_equal = 0
    for _ in range(n_samples):
        indices = [rng.randrange(n) for _ in range(n)]
        delta = sum(candidate[i] - reference[i] for i in indices) / n
        if delta <= 0:
            worse_or_equal += 1

    p_value = (worse_or_equal + 1) / (n_samples + 1)
    return {"delta": float(base_delta), "p_value": float(p_value)}

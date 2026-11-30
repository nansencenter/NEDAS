import numpy as np

def task_rng(seed, *keys) -> np.random.Generator:
    """Random generator for one task, seeded by the config seed and the task's own keys (e.g.
    member, time), so its draws do not depend on which worker runs it or in which order, and
    different keys give disjoint streams (NEDAS#32). seed None draws fresh entropy."""
    if seed is None:
        return np.random.default_rng()
    return np.random.default_rng([int(seed)] + [int(k) % 2**63 for k in keys])

from .calculations import GROUP

NAMES = "ABCDEFGH"


def ring(step: int):
    return [[name, "r", NAMES[(i + sign * step) % len(NAMES)]]
            for i, name in enumerate(NAMES) for sign in (-1, 1)]


def records():
    neighbors, alternate = ring(1), ring(2)
    if len(neighbors) != GROUP:
        raise ValueError("This fixture requires 16 targets")
    result = {}
    for misses in range(GROUP + 1):
        split = GROUP - misses
        targets = neighbors[:split] + alternate[split:]
        result[str(misses)] = [[[["A", "r", "D", "1"], [], targets, "root"]]]
    return result

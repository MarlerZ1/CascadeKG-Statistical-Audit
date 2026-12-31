from scipy.stats import binom


EVENTS = 200
GROUP = 16
TOTAL = EVENTS * GROUP
ALPHA = 0.1
DELTA = 0.0005


def cdf(n: int, k: int, p: float = ALPHA) -> float:
    if n < 0 or not 0 <= p <= 1:
        raise ValueError("Require n >= 0 and 0 <= p <= 1")

    return float(binom.cdf(k, n, p))


def cutoff(n: int, p: float, delta: float) -> int:
    if n < 1 or not 0 < p < 1 or not 0 < delta < 1:
        raise ValueError("Invalid distribution parameters")

    k = int(binom.ppf(delta, n, p))

    if cdf(n, k, p) > delta:
        k -= 1

    return k


def summary() -> dict[str, int | float]:
    limit = cutoff(TOTAL, ALPHA, DELTA)
    last = limit // GROUP
    misses = last * GROUP
    supremum = cdf(EVENTS, last, ALPHA)

    return {
        "events": EVENTS,
        "group_size": GROUP,
        "updates": TOTAL,
        "alpha": ALPHA,
        "delta": DELTA,
        "last_accepted_update_count": limit,
        "cdf_at_limit": cdf(TOTAL, limit),
        "cdf_after_limit": cdf(TOTAL, limit + 1),
        "last_accepted_event_count": last,
        "misses_at_last_accepted": misses,
        "misses_at_first_rejected": misses + GROUP,
        "observed_loss": misses / TOTAL,
        "p_events": supremum,
        "p_updates": cdf(TOTAL, misses),
        "supremum_false_acceptance": supremum,
        "supremum_over_delta": supremum / DELTA,
    }
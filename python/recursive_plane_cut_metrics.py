"""Directional area moments for the recursive paired-surface objective."""

import math

AREA_RTOL = 1e-10


def moments(metric):
    # The existing evaluator calls inflated -> target "forward".
    if not metric or metric.get("valid") is not True:
        raise ValueError("Missing valid paired surface metrics")
    a, b = metric["target_area"], metric["source_area"]
    f, r = metric["reverse"]["rms"], metric["forward"]["rms"]
    if not all(math.isfinite(x) for x in (a, b, f, r)) or min(a, b) <= 0 or min(f, r) < 0:
        raise ValueError("Invalid directional areas or RMS")
    result = [a, b, a * f * f, b * r * r]
    if not all(math.isfinite(x) for x in result):
        raise ValueError("Invalid squared distance integrals")
    return result


def rms(parts, diagonal, *, expected_area):
    """Return no score for a missing or incomplete partition."""
    if (not parts or not math.isfinite(diagonal) or diagonal <= 0
            or not math.isfinite(expected_area) or expected_area <= 0):
        return None
    if any(p is None or len(p) != 4 or not all(math.isfinite(x) for x in p)
           or min(p[:2]) <= 0 or min(p[2:]) < 0 for p in parts):
        return None
    try:
        a, b, f2, r2 = [math.fsum(values) for values in zip(*parts)]
        if math.isclose(a, expected_area, rel_tol=AREA_RTOL):
            value = math.hypot(math.sqrt(f2 / a), math.sqrt(r2 / b)) / math.sqrt(2) / diagonal
            return value if math.isfinite(value) else None
    except OverflowError:
        pass
    return None

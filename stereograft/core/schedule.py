"""The warp schedule ``r0 -> r1 -> ... -> rm``.

Steps are counted from 0: sampling step ``j`` takes the state at noise level ``t_{N-j}`` to
``t_{N-j-1}``. The first warp (the branch) happens at the end of step ``r0``; the refreshes at the
end of steps ``r1 .. rm``. After ``rm`` the right view finishes sampling with no further warps.
"""

from __future__ import annotations

__all__ = ["parse_schedule", "validate_schedule"]


def parse_schedule(spec) -> list[int]:
    """``"5,10,15,20"`` / ``"10:35:5"`` (start:stop:step, stop inclusive) / a list -> sorted step list."""
    if isinstance(spec, (list, tuple)):
        return [int(x) for x in spec]
    spec = str(spec).strip()
    if ":" in spec:
        a, b, s = (int(x) for x in spec.split(":"))
        return list(range(a, b + 1, s))
    return [int(x) for x in spec.replace(" ", "").split(",") if x]


def validate_schedule(rungs, steps: int, first_allowed: int = 0) -> list[int]:
    """Check that the schedule is strictly ascending and leaves at least one step after the last warp."""
    rungs = [int(r) for r in rungs]
    if not rungs:
        raise ValueError("the warp schedule is empty")
    if rungs != sorted(set(rungs)):
        raise ValueError(f"the warp schedule must be strictly ascending, got {rungs}")
    if rungs[0] < first_allowed or rungs[-1] > steps - 2:
        raise ValueError(f"warp steps must lie in [{first_allowed}, {steps - 2}] for {steps} sampling steps, got {rungs}")
    return rungs

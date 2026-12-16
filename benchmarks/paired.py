"""Replay randomized mirror pairs and the automatic-power eligibility rules."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from . import require, rows

SENSORS = ("limit_mw", "draw_mw", "temp_c", "sm_mhz", "memory_mhz")
WINDOW = (5000, 15000, 3, 1.12, 1.25)
CELL = (2500, 8000, 2, 1.04, 1.05)
PANEL = (1000, 3000, 1.5, 1.0125, 1.0125)
SEED = 771
DRAWS = 20_000


def balanced(x, limits):
    """Power and temperature use absolute ranges. Clocks use ratios."""
    low, high = x.min(axis=0), x.max(axis=0)
    return bool(
        np.all(high[:3] - low[:3] <= limits[:3])
        and np.all(low[3:] > 0)
        and np.all(high[3:] / low[3:] <= limits[3:])
    )


@dataclass(frozen=True)
class Cell:
    eligible: bool
    exposure: np.ndarray
    microseconds: np.ndarray  # method x (wall, CUDA event)


def acceptable(cells):
    return (
        bool(cells)
        and all(c.eligible for c in cells)
        and balanced(np.mean([c.exposure for c in cells], axis=0), PANEL)
    )


def compare_mask(row, eligible, selected, passed=True):
    for key, ids in (("eligible", eligible), ("selected", selected)):
        require(list(map(int, row[key].split())) == ids, f"hardware mask differs {row}")
    require(int(row.get("ok", 1)) == passed, f"panel eligibility differs {row}")


class Timeline:
    """Consume the trace in capture order. Never skip a slow or ineligible cell."""

    def __init__(self, experiment, methods):
        self.items = iter(rows(experiment))
        self.methods = methods
        fields = ("offset_ns", "total_ticks", "busy_ticks", *SENSORS)
        samples = np.array(
            [[int(r[k]) for k in fields] for r in rows(experiment + "_sensors")], dtype=np.int64
        )
        self.stamps = samples[:, 0]
        self.ticks = samples[:, 1:3]
        self.values = samples[:, 3:].astype(float)
        require(np.all(np.diff(self.stamps) > 0), "non-monotone samples")
        require(np.all(np.diff(self.ticks, axis=0) >= 0), "non-monotone CPU counters")
        self.end = 0
        self.count = 0

    def hardware(self, start, end, arms):
        """Only exposure brackets and IDs enter. No candidate ranks or GPU timers."""
        lo = self.stamps.searchsorted(start[0], side="right") - 1
        hi = self.stamps.searchsorted(end[-1])
        require(0 <= lo < hi < len(self.stamps), "missing bracketing telemetry")
        span = self.values[lo : hi + 1]
        total, busy = self.ticks[hi] - self.ticks[lo]
        mid = self.stamps.searchsorted((start + end) * 0.5)
        require(np.all((lo < mid) & (mid <= hi)), "unbracketed midpoint")
        proxy = (self.values[mid - 1] + self.values[mid]) / 2
        exposure = proxy[arms].mean(axis=1)
        ok = bool(
            len(span) >= 6
            and np.diff(self.stamps[lo : hi + 1]).max() <= 50_000_000
            and total > 0
            and 0 <= 100 * busy <= 30 * total
            and np.all((95000 <= span[:, 0]) & (span[:, 0] <= 120000))
            and balanced(span, WINDOW)
            and balanced(exposure, CELL)
        )
        return ok, exposure

    def observe(self, label, rng, second, calls=6):
        """One randomized permutation and its reverse, twice with independent draws."""
        a = rng.sample(self.methods, len(self.methods))
        b = second.sample(self.methods, len(self.methods))
        expected = a + a[::-1] + b + b[::-1]
        arms = np.array([[j for j, op in enumerate(expected) if op == k] for k in self.methods])
        data = []
        for pos, op in enumerate(expected):
            r = next(self.items, None)
            require(r and all(r[k] == str(v) for k, v in label.items()), f"bad cell {label}")
            require(int(r["position"]) == pos and r["method"] == op, f"bad order {label}")
            require(int(r.get("calls", 6)) == calls > 0, "wrong call count")
            ns = int(r["wall_ns"])
            start = int(r["offset_ns"])
            require(start >= self.end and ns > 0, "overlapping wall intervals")
            self.end = start + ns
            data.append([start, self.end, float(r["event_ms"])])
        start, stop, event = np.array(data).T
        eligible, exposure = self.hardware(start, stop, arms)
        us = np.stack(((stop - start) / 1000, event * 1000), axis=1) / calls
        require(np.isfinite(us).all() and np.all(us > 0), "invalid elapsed times")
        self.count += len(data)
        return Cell(eligible, exposure, us[arms].mean(axis=1))

    def finish(self):
        require(next(self.items, None) is None, "unexpected trailing timings")
        return self.count


@lru_cache(maxsize=12)
def weights(n, scheme="indices", strata=()):
    """Whole paired units, with the exact RNG convention for each study."""
    require(n >= 2, "insufficient paired units")
    rng = np.random.default_rng(SEED)
    if scheme == "multinomial":
        counts = rng.multinomial(n, [1 / n] * n, size=DRAWS)
    else:
        if scheme == "indices":
            ids = rng.integers(0, n, size=(DRAWS, n))
        else:
            require(scheme == "stratified" and len(strata) == n, "invalid resampling scheme")
            require(set(strata) == {0, 1, 2}, "missing stream")
            groups = [np.flatnonzero(np.asarray(strata) == i) for i in range(3)]
            require(all(len(g) * 3 == n for g in groups), "unequal stream counts")
            ids = np.hstack([rng.choice(g, (DRAWS, len(g))) for g in groups])
        counts = np.zeros((DRAWS, n), dtype=int)
        np.add.at(counts, (np.arange(DRAWS)[:, None], ids), 1)
    require(np.all(counts.sum(axis=1) == n), "incorrect bootstrap size")
    out = counts.astype(float)
    out.flags.writeable = False
    return out


class Paired:
    """Each row is a complete blocking unit. Re-select the fastest rival per draw."""

    def __init__(self, times, methods, scheme="indices", strata=()):
        data = np.asarray(times, dtype=float)
        require(data.ndim == 2 and data.shape[1] == len(set(methods)) == len(methods), "shape")
        require(np.all(np.isfinite(data)) and np.all(data > 0), "bad times")
        self.methods = methods
        self.units = len(data)
        self.means = data.mean(axis=0)
        self.samples = None if scheme is None else weights(len(data), scheme, strata) @ data

    def compare(self, controls, candidates):
        def choose(names):
            indices = [self.methods.index(name) for name in names]
            require(indices, "no options")
            winner = min(indices, key=self.means.__getitem__)
            samples = None if self.samples is None else self.samples[:, indices].min(axis=1)
            return self.methods[winner], self.means[winner], samples

        ref, base, left = choose(controls)
        op, cost, right = choose(candidates)
        result = dict(
            units=self.units,
            control=ref,
            candidate=op,
            control_us=float(base),
            candidate_us=float(cost),
            ratio=float(base / cost),
        )
        if left is not None:
            low, high = np.percentile(left / right, [2.5, 97.5])
            result.update(low=float(low), high=float(high))
        return result

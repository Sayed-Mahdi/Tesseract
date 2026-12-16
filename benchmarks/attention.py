"""Interleaved production-backend comparison, live checks and separate-page controls."""

from collections import Counter
from itertools import product
import math
import random

import numpy as np

from src.attention.prefill import LAYERS

from . import index, require
from .paired import Paired, Timeline, acceptable, compare_mask

METHODS = ["write", "reuse", "stock", "direct", "FIpages", "FIflat", "SDPA"]
ORDERS = ["sequential", "scrambled"]
STREAMS = ["joined", "repeat", "uniform"]
LANES = ["call", "graph"]
CELLS = list(product(ORDERS, STREAMS, LANES))
SHIPPED = [
    "FIpages",
    "FApages",
    "FIflat",
    "FAflat",
    "SDPA",
    "cuFIpages",
    "cuFIflat",
    "FA4heads",
    "FA4gqa",
]
EXPANDED = SHIPPED + ["B", "flatLPT", "flipFIpages", "flipFIflat"]
ROSTER = EXPANDED + ["C"]
INPUTS = ["source", "ledger", "uniform"]
ALTERNATIVE = list(product(["identity", "fragmented"], ["metadata", "graph"]))


def check_backend():
    table = index("attention_checks", "layout", "stream", "method", "phase", "layer")
    changes = Counter()
    phases = ["before-call", "before-graph", "after-call", "after-graph"]
    for order, label, op, layer in product(ORDERS, STREAMS, METHODS, LAYERS):
        seen = set()
        for phase in phases:
            r = table[order, label, op, phase, str(layer)]
            for key in (
                "nonfinite",
                "cache_diffs",
                "append_diffs",
                "decode_diffs",
                "decode_nonfinite",
                "reference_nonfinite",
                "restore_diffs",
                "repeat_diffs",
            ):
                require(int(r[key]) == 0, f"{key} changed")
            require((op == "write") == (r["output_diffs"] == ""), "missing output test")
            seen.add(int(r["output_diffs"] or 0))
        require(len(seen) == 1 and 0 <= min(seen) <= 4096 * 2048, "unstable output")
        changes[op] += seen.pop()  # Collapse call/graph and before/after repetitions.
    require(len(table) == 1008 and not any(changes[k] for k in METHODS[:4]), "cache check")
    return dict(layer_checks=len(table), differing_words=dict(changes))


def interleaved():
    timing = Timeline("attention", METHODS)
    rng, other = random.Random(153701), random.Random(253701)
    groups = {k: [] for k in CELLS}
    for cycle in range(14):
        for key in rng.sample(CELLS, len(CELLS)):
            layout, stream, lane = key
            label = dict(cycle=cycle, layout=layout, stream=stream, lane=lane)
            groups[key].append(timing.observe(label, rng, other))
    measurements = timing.finish()
    masks = index("attention_selection", "layout", "stream", "lane")
    require(set(masks) == set(CELLS), "unexpected masks")
    take = {}
    for key, cells in groups.items():
        eligible = [i for i, c in enumerate(cells) if c.eligible]
        ids = eligible[:7]
        ok = len(ids) == 7 and acceptable([cells[i] for i in ids])
        compare_mask(masks[key], eligible, ids, ok)
        take[key] = ids

    estimates = {}
    for order, lane in product(ORDERS, LANES):
        keys = [(order, stream, lane) for stream in STREAMS]
        for design, n in (("all14", 14), ("first7", 7), ("matched7", 7)):
            matched = design == "matched7"
            data = np.mean(
                [
                    [groups[k][i].microseconds for i in (take[k] if matched else range(n))]
                    for k in keys
                ],
                axis=0,
            )
            # Matched groups need not share calendar periods. No joint bootstrap there.
            for j, clock in enumerate(("wall", "event")):
                panel = Paired(data[:, :, j], METHODS, None if matched else "indices")
                result = panel.compare(["stock"], ["direct"])
                result["fastest_full"] = METHODS[2 + int(panel.means[2:].argmin())]
                result["means_us"] = dict(zip(METHODS, panel.means.tolist(), strict=True))
                estimates["/".join((order, lane, design, clock))] = result
    return dict(intervals=measurements, timings=estimates, **check_backend())


def live():
    """First observed attention step per group. Decode graphs bypassed these hooks."""
    outputs = index("live_outputs", "run", "group")
    layers = index("live_attention", "run", "group", "layer", "step")
    groups = STREAMS + ["P256", "P1536", "D1", "D16", "MIX", "boundary", "reuse"]
    require(
        len(outputs) == len(groups) * 2 and len(layers) == len(outputs) * len(LAYERS),
        "coverage",
    )
    total = Counter()
    for name in groups:
        a, b = (outputs[run, name] for run in ("0", "1"))
        require(a["token_diffs"] == "" and b["token_diffs"] == "0", "greedy mismatch")
        for key in ("offered", "completed", "tokens", "cached_tokens"):
            require(a[key] == b[key], "pass population changed")
            total[key] += int(b[key])
        require(
            int(b["tokens"]) >= int(b["offered"]) > 0 and b["completed"] == b["offered"],
            "missing offers",
        )
        for layer in LAYERS:
            x, y = (layers[run, name, str(layer), "1"] for run in ("0", "1"))
            require(x["direct"] == x["compared"] == "0", "reference altered")
            require(x["history"] == y["history"] == b["cached_tokens"], "prefix mismatch")
            require(x["queries"] == y["queries"] and int(y["queries"]) > 0, "queries changed")
            for z in (x, y):
                require(
                    all(z[k] == "0" for k in ("output_diffs", "kv_diffs", "guard_diffs")),
                    "live check",
                )
            direct = int(y["history"]) == 0
            require(
                int(y["direct"]) == direct
                and int(y["compared"]) == 2048 * int(y["queries"]) * direct,
                "branch accounting",
            )
            if name == "reuse":
                require(not direct and int(y["history"]) == 1152 and y["queries"] == "37", "reuse")
            total["direct_calls"] += int(direct)
            total["output_words"] += int(y["compared"])
    return dict(total)


def alternative():
    """A different kernel, layout and two-reload rule. Never pool with interleaved."""
    masks = index("alternative_selection", "reload")
    reference = index("alternative_kernel", "reload", "panel", "layout", "lane", "controls")
    numerical = index("alternative_checks", "mode", "layout", "op", "label")
    results = {}
    for number, name in enumerate(("first", "second"), 1):
        timing = Timeline("alternative_" + name, ROSTER)
        rng, second = random.Random(615200 + number), random.Random(715200 + number)
        cells = {k: [] for k in ALTERNATIVE}
        labels, eligible, selected = [], [], []
        counts = Counter()
        for _ in range(16):
            for stream in rng.sample(INPUTS, 3):
                i = len(labels)
                labels.append(INPUTS.index(stream))
                for k in rng.sample(ALTERNATIVE, len(ALTERNATIVE)):
                    fields = dict(cycle=i, stream=stream, layout=k[0], lane=k[1])
                    cells[k].append(timing.observe(fields, rng, second))
                if all(v[i].eligible for v in cells.values()):
                    eligible.append(i)
                    counts[stream] += 1
                    if counts[stream] <= 8:
                        selected.append(i)
        ok = len(selected) == 24 and all(
            acceptable([v[i] for i in selected]) for v in cells.values()
        )
        compare_mask(masks[name,], eligible, selected, ok)
        intervals = timing.finish()
        diffs = Counter()
        for method, stream in product(ROSTER, INPUTS):
            pair = [numerical[name, order, method, stream] for order in ("identity", "fragmented")]
            require(all(int(v["bf16_count"]) == 6 * 4096 * 2048 for v in pair), "wrong output size")
            values = {int(v["bf16_diffs"]) for v in pair}
            require(len(values) == 1 and 0 <= min(values) <= 6 * 4096 * 2048, "layout mismatch")
            diffs[method] += values.pop()
        require(not diffs["C"], "candidate changed")
        estimates = {}
        panels = {"all48": range(48)}
        if ok:
            panels["matched24"] = selected
        for design, ids in panels.items():
            for (layout, lane), blocks in cells.items():
                times = [blocks[i].microseconds[:, 0] for i in ids]
                p = Paired(times, ROSTER, "stratified", tuple(labels[i] for i in ids))
                for group, controls in (("shipped", SHIPPED), ("expanded", EXPANDED)):
                    q = p.compare(controls, ["C"])
                    rec = reference.pop((name, design, layout, lane, group))
                    require(
                        q["control"] == rec["fastest"]
                        and int(rec["selected_blocks"]) == len(selected),
                        "control identity",
                    )
                    for stat in ("ratio", "low", "high"):
                        require(
                            math.isclose(q[stat], float(rec[stat]), abs_tol=1e-10, rel_tol=0),
                            "archived alternative contrast",
                        )
                    estimates["/".join((design, layout, lane, group))] = q
        results[name] = dict(
            intervals=intervals,
            eligible=len(eligible),
            selected=len(selected),
            matched=ok,
            timings=estimates,
            differing_words=dict(diffs),
        )
    require(not reference and len(numerical) == 168 and len(masks) == 2, "unaccounted records")
    return results

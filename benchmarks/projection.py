"""Retrospective score accounting, arithmetic checks and full-cost projection timing."""

from collections import defaultdict
from itertools import groupby

import numpy as np

from . import index, require, rows
from .paired import Paired

CATEGORIES = {
    "13.1": {"pythia", "smol", "qwen"},
    "13.2": {"smol", "qwen", "q35"},
    "13.3": {"smol", "qwen", "q35"},
}
DIMENSIONS = {
    "pythia": (512, 50304),
    "qwen": (1024, 151936),
    "smol": (576, 49152),
    "q35": (1024, 248320),
}


def arithmetic():
    meta = index("dispatches", "archive", "model")
    tiles = defaultdict(list)
    for r in rows("score_tiles"):
        tiles[r["archive"], r["model"]].append(r)
    require(
        set(tiles) == {(a, m) for a, models in CATEGORIES.items() for m in models},
        "missing arithmetic cohort",
    )
    totals = defaultdict(int)
    for (archive, model), chunks in sorted(tiles.items()):
        kind = "cpu" if archive == "13.3" else "gpu"
        paths, states = (1, 4736) if kind == "cpu" else (2, 1344)
        dim, vocab = DIMENSIONS[model]
        end = 0
        totals[kind + "_states"] += states
        for r in chunks:
            shape = tuple(int(r[k]) for k in ("states", "paths", "dim", "vocab"))
            require(shape == (states, paths, dim, vocab), f"wrong dimensions {model}")
            length = int(r["rows"])
            require(
                int(r["column"]) == end and length == min(4096, vocab - end) > 0,
                "gap or duplicate vocabulary rows",
            )
            end += length
            count = length * states
            require(0 <= int(r["errors"]) <= count * paths, "bad error count")
            totals[kind + "_comparisons"] += count * paths
            totals[kind + "_errors"] += int(r["errors"])
            for k in ("between_paths", "inferred_fp32_diffs"):
                if paths == 2:
                    require(0 <= int(r[k]) <= count, "pair count outside tile")
                    totals[k] += int(r[k])
                else:
                    require(r[k] == "", "invented CPU comparison")
        require(end == vocab, "incomplete coverage")
        if paths == 2:
            r = meta.pop((archive, model))
            require(int(r["states"]) == states and int(r["vocab"]) == vocab, "dispatch shape")
            fit = int(r["fit_positions_per_path"])
            require(fit % vocab == 0 and 0 <= fit <= states * vocab, "fit count")
            require(0 <= int(r["width_id_changes"]) <= states, "ID count")
            totals["fit_positions_per_path"] += fit
            totals["width_id_changes"] += int(r["width_id_changes"])
    require(not meta, "unpaired metadata")
    incident = index("discrepancies", "gap", "nearer")
    for (gap, nearer), r in incident.items():
        require(gap in ("adjacent", "larger") and nearer in ("old", "stock"), "unknown gap")
        require(
            int(r["words"]) > 0
            and int(r["bf16_replay_errors"]) == 0
            and int(r["fp32_replay_errors"]) == 0,
            "incident replay failed",
        )
        totals["incident"] += int(r["words"])
        totals[gap] += int(r["words"])
        totals["nearer_" + nearer] += int(r["words"])
    controls = index("arithmetic_controls", "hypothesis")
    for model in (
        "published",
        "normalized",
        "24",
        "26",
        "normRN",
        "eight",
        "floor",
        "backwards",
    ):
        q = controls.pop((model,))
        total, fp, bf = (int(q[k]) for k in ("tests", "fp32_misses", "bf16_misses"))
        require(total == totals["incident"] and 0 <= bf <= fp <= total, "control counts")
        totals[model + "_fp32_misses"] = fp
        totals[model + "_bf16_misses"] = bf
    require(not controls, "extra controls")
    return dict(totals)


PANELS = {
    # units, rounds per unit, calls per interval, complete roster
    "short": (
        8,
        40,
        10,
        [
            "reader",
            "NF12",
            "CUTLASS",
            "cuBLAS12",
            "BinadeR4",
            "cuBLAS13",
            "cuBLASLt12",
            "cuBLASLt13",
            "layout_control",
            "dense_control",
        ],
    ),
    "sustained": (24, 1, 400, ["reader", "NF12", "CUTLASS", "cuBLAS12", "BinadeR4"]),
    "inclusive": (24, 1, 512, ["reader", "NF12", "CUTLASS", "cuBLAS12"]),
}


def projection():
    """Each short input pair or complete long block gets one vote."""
    panels = {}
    records = iter(rows("projection"))
    for panel, series in groupby(records, lambda r: r["panel"]):
        require(panel in PANELS and panel not in panels, "unknown or split panel")
        units, rounds, repeats, roster = PANELS[panel]
        clocks = ["wall_us", "event_us"] if panel != "inclusive" else ["wall_us"]
        times = np.full((units, rounds, len(roster), len(clocks)), np.nan)
        for i, r in enumerate(series):
            j, pos = divmod(i, len(roster))
            unit, cycle = divmod(j, rounds)
            require(
                unit < units
                and int(r["unit"]) == unit
                and int(r["position"]) == pos
                and int(r["round"]) == (cycle if panel == "short" else unit)
                and int(r["repeats"]) == repeats,
                "changed order or repetition count",
            )
            require((r["event_us"] == "") == (panel == "inclusive"), "clock coverage")
            times[unit, cycle, roster.index(r["method"])] = [float(r[c]) for c in clocks]
        require(np.all(np.isfinite(times)) and np.all(times > 0), "missing or invalid method")
        by_clock = {}
        for j, clock in enumerate(clocks):
            data = times[:, :, :, j].mean(axis=1)
            paired = Paired(data, roster, "multinomial")
            matches = {op: paired.compare([op], ["reader"]) for op in roster[1:]}
            external = [k for k in roster[1:] if not k.endswith("_control")]
            matches["best_external"] = paired.compare(external, ["reader"])
            matches["faster_than_nf12"] = int(np.sum(data[:, 0] < data[:, 1]))
            by_clock[clock] = matches
        panels[panel] = by_clock
    require(set(panels) == set(PANELS), "panel missing")
    return panels

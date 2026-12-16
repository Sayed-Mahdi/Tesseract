"""Use interval unions to distinguish overlap from time exposed on the GPU trace."""

from collections import defaultdict
import math

from . import index, require, rows

CATEGORIES = {
    "attention",
    "conv",
    "kv_write",
    "matrix",
    "mlp_act",
    "norm",
    "other",
    "out_gate",
    "recurrent",
    "rope",
    "sample",
    "small_gate",
    "transfer",
}
GROUPS = {
    "matrix": {"matrix", "small_gate"},
    "attention_and_write": {"attention", "kv_write"},
    "gate": {"small_gate"},
}


def union_ns(intervals):
    """Length of half-open intervals in start order. Adjacent endpoints cost zero."""
    prev = end = duration = 0
    for a, b in intervals:
        require(prev <= a <= b, "reversed or unsorted interval")
        duration += max(0, b - max(a, end))
        prev, end = a, max(end, b)
    return duration


def price(exposure, factor):
    """Conditional fixed-work rate change as a fraction. No service-time prediction."""
    require(math.isfinite(factor) and factor >= 1 and 0 <= exposure <= 1, "invalid repricing")
    saved = exposure * (1 - 1 / factor)
    return saved / (1 - saved)


def cost(trace, span):
    require(trace and span > 0, "empty trace")
    require(all(b <= span and k in CATEGORIES for _, b, k in trace), "out of window")
    busy = union_ns((a, b) for a, b, _ in trace)
    report = dict(span_ns=span, covered_ns=busy, unobserved_ns=span - busy)
    for group, kinds in GROUPS.items():
        others = union_ns((a, b) for a, b, k in trace if k not in kinds)
        total = sum(b - a for a, b, k in trace if k in kinds)
        exposed = busy - others
        require(0 <= exposed <= min(total, span), "impossible exposure")
        report[group] = dict(summed_ns=total, exclusive_ns=exposed, share=exposed / span)
    return report


def profile():
    windows = index("windows", "group")
    traces = defaultdict(list)
    for row in rows("activities"):
        start = int(row["begin_ns"])
        traces[row["group"]].append((start, start + int(row["duration_ns"]), row["category"]))
    require(set(windows) == {(k,) for k in traces}, "unknown profile group")
    output = {}
    for (group,), row in windows.items():
        trace = traces[group]
        require(int(row["activities"]) == len(trace), f"activity count for {group}")
        summary = cost(trace, int(row["span_ns"]))
        for key in ("activities", "offers", "completed", "output_tokens", "host_ns"):
            summary[key] = int(row[key])
        require(summary["offers"] == summary["completed"] > 0, "missing completions")
        output[group] = summary
    return output

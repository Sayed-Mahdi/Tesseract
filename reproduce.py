"""Recompute timing, selection, arithmetic counts and activity overlap on CPU."""

import argparse
import json

from benchmarks import verify
from benchmarks.attention import alternative, interleaved, live
from benchmarks.matrix import matrix
from benchmarks.profile import price, profile
from benchmarks.projection import arithmetic, projection


def replay():
    files = verify()
    attention = interleaved()
    windows = profile()
    # Optimistic repricing uses separate maxima from two different experiments.
    factor = max(
        s["ratio"] for label, s in attention["timings"].items() if label.endswith("/all14/wall")
    )
    exposure = max(
        windows[k]["attention_and_write"]["share"] for k in ("joined", "repeat", "uniform")
    )
    return dict(
        files=files,
        attention=attention,
        live=live(),
        alternative=alternative(),
        matrix=matrix(),
        arithmetic=arithmetic(),
        projection=projection(),
        windows=windows,
        conditional_fixed_work=dict(factor=factor, exposure=exposure, gain=price(exposure, factor)),
    )


def interval(r):
    return " ".join(f"{100 * (r[field] - 1):+6.2f}" for field in ("ratio", "low", "high"))


def display(report):
    print(f"TESSERACT    |    {report['files']} evidence tables verified    |    CPU replay")
    print("\nFresh prefill       Stock us  Direct us    Gain %   95% endpoints     Matched %")
    for name, cell in report["attention"]["timings"].items():
        if not name.endswith("/all14/wall"):
            continue
        matched = report["attention"]["timings"][name.replace("all14", "matched7")]
        print(
            f"{name.split('/all14')[0]:18} {cell['control_us']:9.2f} {cell['candidate_us']:10.2f}"
            f"    {interval(cell)}          {100 * (matched['ratio'] - 1):+5.2f}"
        )
    live_data = report["live"]
    print(
        f"Untimed comparison   {live_data['output_words']:,} attention words   "
        f"{live_data['tokens']:,} token positions   {live_data['completed']}/{live_data['offered']} per pass"
    )
    print("\nSeparate-page kernel    Required blocks    Matched expanded-control comparison")
    for name, run in report["alternative"].items():
        print(f"{name:25} {run['selected']:2}/24", end="")
        if run["matched"]:
            gains = [
                100 * (item["ratio"] - 1)
                for label, item in run["timings"].items()
                if label.startswith("matched24/") and label.endswith("/expanded")
            ]
            print(f"              {min(gains):+.2f}% to {max(gains):+.2f}%")
        else:
            print("              ineligible")
    print("\nProjection vs NF12       Gain %   95% endpoints")
    for panel, group in report["projection"].items():
        print(f"{panel:25} {interval(group['wall_us']['NF12'])}")
    n = report["arithmetic"]
    print("\nRetrospective counts from the comparison logs")
    for kind in ("gpu", "cpu"):
        print(
            f"{kind.upper()}    {n[kind + '_comparisons']:,} comparisons   {n[kind + '_errors']} errors"
        )
    print(
        f"Width change    {n['between_paths']:,} BF16 changes   {n['width_id_changes']} changed IDs"
    )
    m = report["matrix"]
    print(
        f"Dense kernels   {m['exact_cases']}/60 exact   {m['matched_shapes']}/15 matched shapes"
        f"   {m['diagnostic_passes']} diagnostic passes"
    )
    print("\nStock trace    Activities   Matrix %    Attention + writes %")
    for label, item in report["windows"].items():
        print(
            f"{label:13} {item['activities']:11,} {100 * item['matrix']['share']:10.2f}"
            f" {100 * item['attention_and_write']['share']:20.2f}"
        )
    print(f"\nIllustrative fixed-work gain    {report['conditional_fixed_work']['gain']:+.2%}")
    print("End-to-end SLO goodput remains unverified.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="write the full report to stdout")
    args = parser.parse_args()
    results = replay()
    if args.json:
        print(json.dumps(results, allow_nan=False, indent=2))
    else:
        display(results)

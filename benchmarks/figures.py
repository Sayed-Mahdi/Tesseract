"""Render the repository figures directly from the CPU replay, without a plotting library."""

import argparse
from pathlib import Path
from xml.sax.saxutils import escape

from reproduce import replay

BG, MAIN, SOFT, GRID = "#101d2d", "#f3f7fc", "#b3c5da", "#33465f"
JADE, BLUE, AMBER = "#5ce3c0", "#8abaff", "#ffc379"


def num(v):
    return f"{v:.2f}".rstrip("0").rstrip(".")


class Plot:
    def __init__(self, height, title, subtitle):
        self.height = height
        self.lines = [
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1080 {height}" '
            f'width="1080" height="{height}" role="img" aria-labelledby="title subtitle">',
            f'<title id="title">{escape(title)}</title><desc id="subtitle">{escape(subtitle)}</desc>',
            f'<rect width="1080" height="{height}" rx="14" fill="{BG}"/>',
            '<g font-family="DejaVu Sans, Arial, sans-serif">',
        ]
        self.text(36, 49, title, 26, MAIN, True)
        self.text(36, 83, subtitle, 17, SOFT)
        self.line(36, 108, 1044, 108)

    def text(self, x, y, text, size=17, color=MAIN, bold=False, anchor="start"):
        self.lines.append(
            f'<text x="{num(x)}" y="{num(y)}" text-anchor="{anchor}" font-size="{size}" '
            f'font-weight="{700 if bold else 400}" fill="{color}">{escape(text)}</text>'
        )

    def line(self, x1, y1, x2, y2, color=GRID, width=1):
        self.lines.append(
            f'<path d="M{num(x1)} {num(y1)} L{num(x2)} {num(y2)}" fill="none" '
            f'stroke="{color}" stroke-width="{width}" stroke-linecap="round"/>'
        )

    def dot(self, x, y, color):
        self.lines.append(
            f'<circle cx="{num(x)}" cy="{num(y)}" r="7" fill="{color}" '
            f'stroke="{BG}" stroke-width="2"/>'
        )

    def write(self, path):
        path.write_text("\n".join([*self.lines, "</g>", "</svg>", ""]), encoding="utf-8")


def forest(path, title, subtitle, series, ticks, foot):
    bottom = 138 + 52 * len(series)
    chart = Plot(bottom + 99, title, subtitle)

    def axis(v):
        return 311 + 454 * (v - ticks[0]) / (ticks[-1] - ticks[0])

    for v in ticks:
        x = axis(v)
        chart.line(x, 128, x, bottom, SOFT if v == 0 else GRID, 2 if v == 0 else 1)
        chart.text(x, bottom + 26, f"{v:g}%", 16, SOFT, anchor="middle")
    chart.text(889, 139, "Rate", 15, SOFT, True, "end")
    chart.text(1042, 139, "95% interval", 15, SOFT, True, "end")
    for i, (label, stats) in enumerate(series):
        y = 164 + i * 52
        v, lo, hi = [100 * (stats[k] - 1) for k in ("ratio", "low", "high")]
        color = JADE if lo > 0 else AMBER if hi < 0 else BLUE
        chart.text(36, y + 6, label, 18)
        chart.line(axis(lo), y, axis(hi), y, color, 3)
        for t in (lo, hi):
            chart.line(axis(t), y - 6, axis(t), y + 6, color, 2)
        chart.dot(axis(v), y, color)
        chart.text(889, y + 6, f"{v:+.2f}%", 18, color, True, "end")
        chart.text(1042, y + 6, f"[{lo:.2f}, {hi:.2f}]", 17, MAIN, False, "end")
    chart.line(36, bottom + 45, 1044, bottom + 45)
    chart.text(36, bottom + 78, foot, 16, SOFT)
    chart.write(path)


def bars(path, windows):
    title = "GPU time exposed in the stock engine"
    subtitle = "Exclusive share of each profiled window  /  Qwen3.5-0.8B  /  vLLM 0.35.0"
    chart = Plot(534, title, subtitle)
    labels = [
        ("joined", "Joined, 4K"),
        ("repeat", "Repeat, 4K"),
        ("uniform", "Uniform, 4K"),
        ("D1", "D1"),
        ("D16", "D16"),
        ("MIX", "Mixed"),
    ]
    for x, color, label in [
        (217, BLUE, "Matrix operations"),
        (510, JADE, "Attention + cache writes"),
    ]:
        chart.line(x, 139, x + 22, 139, color, 7)
        chart.text(x + 38, 145, label, 17, MAIN)
    for tick in range(0, 81, 20):
        x = 216 + 9.4 * tick
        chart.line(x, 167, x, 452)
        chart.text(x, 479, f"{tick}%", 16, SOFT, anchor="middle")
    for j, (key, label) in enumerate(labels):
        y = 187 + j * 47 + (14 if j >= 3 else 0)
        chart.text(36, y + 6, label, 18)
        for field, color, offset in [("matrix", BLUE, -8), ("attention_and_write", JADE, 9)]:
            v = 100 * windows[key][field]["share"]
            x = 216 + 9.4 * v
            chart.line(216, y + offset, x, y + offset, color, 6)
            chart.text(x + 13, y + offset + 5, f"{v:.2f}%", 15, color)
    chart.line(36, 311, 1044, 311)
    chart.text(
        36,
        513,
        "Six selected windows shown. All eight windows and 66,810 activity intervals are in the replay.",
        16,
        SOFT,
    )
    chart.write(path)


def create(directory, report):
    directory.mkdir(parents=True, exist_ok=True)
    attn = report["attention"]["timings"]
    series = [
        (f"{order.capitalize()}  /  {lane}", attn[f"{order}/{lane}/all14/wall"])
        for order in ("sequential", "scrambled")
        for lane in ("call", "graph")
    ]
    forest(
        directory / "attention.svg",
        "Fresh prefill with a persistent KV write",
        "Component rate gain over stock vLLM paged FA2  /  4,096 tokens  /  BF16  /  RTX 5090 Laptop",
        series,
        [6.5, 7, 7.5, 8, 8.5, 9],
        "Synchronized wall time  ·  14 paired cycles  ·  20,000 bootstrap draws  ·  Automatic power",
    )
    panels = report["projection"]
    cases = [("Short", "short"), ("Sustained", "sustained"), ("Inclusive module", "inclusive")]
    forest(
        directory / "projection.svg",
        "The comparison changes with the cost boundary",
        "Vocabulary projection rate relative to NF12 1.1.0  /  Qwen3-0.6B  /  BF16",
        [(label, panels[key]["wall_us"]["NF12"]) for label, key in cases],
        [-4, -2, 0, 2, 4, 6],
        "Paired wall time  ·  Different conditioning across panels  ·  Intervals spanning zero shown in blue",
    )
    bars(directory / "exposure.svg", report["windows"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="output directory for the three SVG figures")
    create(parser.parse_args().directory, replay())

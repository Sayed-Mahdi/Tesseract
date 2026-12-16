"""Regression tests on public evidence and counterexamples to naive analysis."""

import hashlib
from pathlib import Path
import tempfile
import unittest

import numpy as np

from benchmarks import rows, verify
from benchmarks.paired import Paired, WINDOW, balanced, compare_mask, weights
from benchmarks.profile import cost, price, union_ns
from reproduce import replay


class Controls(unittest.TestCase):
    def test_registry_rejects_edits_and_path_escape(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            p = root / "clean.csv"
            m = root / "SHA256SUMS"
            p.write_bytes(b"a\n1\n")
            digest = hashlib.sha256(p.read_bytes()).hexdigest()
            m.write_text(f"{digest}  clean.csv\n")
            self.assertEqual(verify(root), 1)
            p.write_bytes(b"a\n2\n")
            with self.assertRaises(ValueError):
                verify(root)
            m.write_text(f"{digest}  ../clean.csv\n")
            with self.assertRaises(ValueError):
                verify(root)

    def test_overlap_and_omitted_intervals(self):
        self.assertEqual(union_ns([(1, 9), (2, 8), (8, 10), (10, 11), (13, 14)]), 11)
        with self.assertRaises(ValueError):
            union_ns([(3, 5), (2, 4)])
        sample = cost(
            [(0, 7, "matrix"), (1, 4, "small_gate"), (5, 8, "attention"), (7, 9, "kv_write")],
            12,
        )
        self.assertEqual(sample["matrix"]["exclusive_ns"], 5)
        self.assertEqual(sample["attention_and_write"]["exclusive_ns"], 2)
        self.assertEqual(sample["gate"]["exclusive_ns"], 0)
        self.assertEqual(sample["unobserved_ns"], 3)
        self.assertAlmostEqual(price(2 / 11, 2), 0.1)
        with self.assertRaises(ValueError):
            price(1.1, 3)

    def test_both_clock_ratios_and_absolute_spreads(self):
        low = [100000, 80000, 54, 2000, 8000]
        high = [105000, 95000, 57, 2240, 10000]
        self.assertTrue(balanced(np.array([low, high]), WINDOW))
        for i in range(5):
            edit = np.array([low, high])
            edit[1, i] += 1
            self.assertFalse(balanced(edit, WINDOW))
        with self.assertRaises(ValueError):
            compare_mask(dict(eligible="0 1", selected="1"), [0, 1], [0])

    def test_unit_pairing_and_reselection(self):
        # A point estimate against a fixed rival misses the effect of reselection.
        p = Paired([[1, 9, 4], [9, 1, 4]], ["A", "B", "candidate"])
        same = p.compare(["A"], ["A"])
        self.assertEqual((same["low"], same["high"]), (1, 1))
        res = p.compare(["A", "B"], ["candidate"])
        self.assertEqual((res["ratio"], res["low"], res["high"]), (1.25, 0.25, 1.25))
        q = Paired([[1, 1], [3, 5]], ["A", "B"]).compare(["A"], ["B"])
        self.assertAlmostEqual(q["ratio"], 4 / 6)
        counts = weights(6, "stratified", (0, 1, 2, 1, 2, 0))
        self.assertTrue(np.all(counts[:, [0, 5]].sum(axis=1) == 2))
        with self.assertRaises(ValueError):
            Paired([[np.nan], [1]], ["A"])


class Archived(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = replay()

    def test_backend(self):
        a = self.r["attention"]
        self.assertEqual(a["intervals"], 4704)
        self.assertEqual(a["layer_checks"], 1008)
        cells = [q for k, q in a["timings"].items() if k.endswith("/all14/wall")]
        self.assertEqual(len(cells), 4)
        for cell, gain, low, high in zip(
            cells,
            [8.11, 7.42, 7.89, 7.17],
            [7.81, 7.02, 7.55, 6.92],
            [8.47, 7.83, 8.20, 7.42],
            strict=True,
        ):
            self.assertEqual(cell["fastest_full"], "direct")
            for k, v in zip(("ratio", "low", "high"), (gain, low, high), strict=True):
                self.assertAlmostEqual(100 * (cell[k] - 1), v, places=2)
        for k, q in a["timings"].items():
            if "matched7" in k:
                self.assertNotIn("low", q)
        self.assertEqual(
            self.r["live"],
            dict(
                offered=32,
                completed=32,
                tokens=1194,
                cached_tokens=1152,
                direct_calls=54,
                output_words=344457216,
            ),
        )

    def test_counterevidence(self):
        a = self.r["alternative"]
        self.assertFalse(a["first"]["matched"])
        self.assertEqual(a["first"]["selected"], 23)
        self.assertTrue(a["second"]["matched"])
        self.assertTrue(
            all(v["high"] < 1 for k, v in a["second"]["timings"].items() if k.endswith("/expanded"))
        )
        m = self.r["matrix"]
        self.assertEqual((m["exact_cases"], m["diagnostic_passes"]), (52, 0))
        self.assertEqual((m["eligible_cycles"], m["matched_shapes"]), (56, 5))
        self.assertEqual(
            [m["shapes"][f"down-{i}"]["changed"] for i in (4, 8, 16)], [82642, 164922, 0]
        )
        p = self.r["projection"]
        for name, lift in (("short", 4.79), ("sustained", -1.56), ("inclusive", -0.36)):
            q = p[name]["wall_us"]["NF12"]
            self.assertAlmostEqual(100 * (q["ratio"] - 1), lift, places=2)
            if name != "short":
                self.assertTrue(q["low"] < 1 < q["high"])

    def test_numerics(self):
        x = self.r["arithmetic"]
        self.assertEqual(x["published_fp32_misses"], 0)
        self.assertEqual((x["normalized_fp32_misses"], x["normalized_bf16_misses"]), (5, 0))
        self.assertEqual(x["gpu_comparisons"], 1883750400)
        self.assertEqual(x["cpu_comparisons"], 2128396288)
        self.assertEqual(x["cpu_errors"] + x["gpu_errors"], 0)
        self.assertEqual(x["fit_positions_per_path"], 63963136)
        self.assertEqual((x["between_paths"], x["width_id_changes"]), (469945, 3))
        self.assertEqual((x["incident"], x["nearer_old"]), (201, 183))

    def test_published_timing_boundaries(self):
        for panel, count, ceiling, cold, hot, slow, fast, excess in (
            ("attention", 1950, 106296, 52, 58, 2010, 2175, 35),
            ("alternative_first", 4978, 114106, 46, 58, 1942, 2235, 1095),
            ("alternative_second", 5087, 117845, 53, 60, 1935, 2212, 8),
            ("matrix", 1741, 120000, 40, 51, 307, 2722, 66),
        ):
            trace = list(rows(panel + "_sensors"))
            self.assertEqual(len(trace), count)
            for field, lo, hi in (
                ("limit_mw", ceiling, 120000),
                ("temp_c", cold, hot),
                ("sm_mhz", slow, fast),
            ):
                values = [int(sample[field]) for sample in trace]
                self.assertEqual((min(values), max(values)), (lo, hi))
            ratios = [float(r["event_ms"]) * 1e6 / int(r["wall_ns"]) for r in rows(panel)]
            self.assertEqual(sum(x > 1 for x in ratios), excess)
            self.assertLess(max(ratios), 1.005812)

    def test_engine_profile(self):
        windows = self.r["windows"]
        self.assertEqual(sum(v["activities"] for v in windows.values()), 66810)
        self.assertEqual(sum(v["offers"] for v in windows.values()), 30)
        self.assertEqual(sum(v["output_tokens"] for v in windows.values()), 1189)
        self.assertEqual(windows["MIX"]["gate"]["exclusive_ns"], 98919)
        self.assertEqual(windows["MIX"]["gate"]["summed_ns"], 61579529)
        self.assertAlmostEqual(self.r["conditional_fixed_work"]["gain"], 0.0068, places=4)

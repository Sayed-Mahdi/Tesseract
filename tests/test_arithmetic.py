"""Independent storage and finite-arithmetic witnesses. No model files."""

import ctypes as ct
import math
import os
from pathlib import Path
import random
import struct
import unittest

import numpy as np

from src.arithmetic import reference as ref
from src.representation import bf16


class Representation(unittest.TestCase):
    def test_all_words_including_nonfinite(self):
        words = np.arange(1 << 16, dtype=np.uint16).reshape(32, 16, 128)
        keys = bf16.ordered_key(words)
        self.assertEqual(np.unique(keys).size, words.size)
        np.testing.assert_array_equal(bf16.from_key(keys), words)
        for data in (words, words.transpose(1, 0, 2), keys, words[:, :, ::-1]):
            encoded = bf16.encode(data)
            restored = bf16.decode(encoded)
            self.assertEqual(restored.tobytes(), data.tobytes())
            self.assertEqual((len(encoded) - 16) % 128, 0)

    def test_signed_zero_and_nan_payloads(self):
        x = np.array([0, 0x8000, 0x7F80, 0xFF80, 0x7F81, 0x7FFF, 0xFFFF], np.uint16)
        np.testing.assert_array_equal(bf16.ordered_key(x)[:2], [0x8000, 0x7FFF])
        np.testing.assert_array_equal(bf16.decode(bf16.encode(x)), x)
        with self.assertRaises(TypeError):
            bf16.encode(x.astype(float))
        with self.assertRaises(ValueError):
            bf16.encode(x[:0])

    def test_detect_corrupt_records(self):
        record = bf16.encode(np.zeros(2048, np.uint16))
        for i in (0, 5, 8, 14, 17, -1):
            edit = bytearray(record)
            edit[i] ^= 1
            with self.subTest(i=i), self.assertRaises(ValueError):
                bf16.decode(edit)
        for blob in (b"", record[:16], record[:-1], record + b"\0" * 128, record + record):
            with self.assertRaises(ValueError):
                bf16.decode(blob)


class Arithmetic(unittest.TestCase):
    def test_input_scaling_and_envelope(self):
        for exponent in (77, 94, 127, 139):
            for frac in (0, 1, 126, 127):
                word = (exponent << 7) | frac
                for u in (word, word | 0x8000):
                    oracle = struct.unpack(">f", struct.pack(">I", u << 16))[0]
                    self.assertEqual(math.ldexp(ref.units(u), -133), oracle)
                    self.assertEqual(ref.as_word(oracle), u)
        for u in (-1, 1, 0x7F7F, 0x7F80, 0xFFFF, 65536):
            with self.assertRaises(ValueError):
                ref.units(u)
        with self.assertRaises(ValueError):
            ref.as_word(1.1)
        with self.assertRaises(ValueError):
            ref.block16([0], [0])

    def test_rounding_boundaries(self):
        for sign in (-1, 1):
            self.assertEqual(ref.nearest(sign * 257, 8), sign * 256)
            self.assertEqual(ref.nearest(sign * 259, 8), sign * 260)
            self.assertEqual(ref.trim(sign * 7, 2), sign * 4)
            self.assertEqual(ref.cast_word(sign * 257 << 258), ref.as_word(sign * 1.0))
            self.assertEqual(ref.cast_word(sign * 259 << 258), ref.as_word(sign * 1.015625))
        self.assertEqual(ref.split_witness(), (0.25, 0))
        first = [ref.as_word(x) for x in (128, 0.25, -128)]
        terms = [0] * 3584
        terms[0], terms[16], terms[256] = first
        one = ref.as_word(1)
        chunks = [
            ref.block16(terms[j : j + 256], [one] * 256).inferred for j in range(0, len(terms), 256)
        ]
        self.assertEqual(ref.value(sum(chunks)), 0.25)
        self.assertEqual(sum(ref.units(ref.cast_word(v)) for v in chunks), 0)

    def test_ledger_and_independent_sum(self):
        rng = random.Random(4401)
        members = [0, 0, 0x8000] + [
            ref.as_word(math.ldexp(i, p))
            for p in (-32, -16, -4, 0, 6)
            for i in (-17, -9, -1, 1, 3, 17)
        ]
        active = set()
        for _ in range(120):
            a, b = (rng.choices(members, k=128) for _ in range(2))
            ledger = ref.block16(a, b)
            self.assertTrue(ledger.closes())
            self.assertGreaterEqual(min(ledger.positive, ledger.negative), 0)
            active.update(
                k for k in ("positive", "negative", "carry", "normalization") if getattr(ledger, k)
            )

            def exact(word):
                x = struct.unpack(">f", struct.pack(">I", word << 16))[0]
                return int(math.ldexp(x, 133))

            self.assertEqual(
                ledger.exact, sum(exact(x) * exact(w) for x, w in zip(a, b, strict=True))
            )
        self.assertEqual(active, {"positive", "negative", "carry", "normalization"})

    def test_order_is_part_of_the_contract(self):
        x = [ref.as_word(1)] * 16
        w = [ref.as_word(1), ref.as_word(2**-25), ref.as_word(-1)] + [0] * 13
        self.assertEqual(ref.forward(x, w), 0)
        self.assertEqual(ref.value(ref.stripe8(x, w)), 2**-25)
        self.assertTrue(ref.block16(x, w).closes())


@unittest.skipUnless(os.environ.get("TESSERACT_NATIVE"), "opt in to a trusted local AVX2 build")
class Native(unittest.TestCase):
    def test_cpp_models_against_integer_arithmetic(self):
        lib = ct.CDLL(str(Path(os.environ["TESSERACT_NATIVE"]).resolve(strict=True)))
        rng = np.random.default_rng(2401)
        rows, dim, states = 7, 128, 64

        def sample(n):
            exponents = rng.integers(110, 132, (n, dim))
            fraction = rng.integers(0, 128, (n, dim))
            signs = rng.integers(0, 2, (n, dim))
            words = ((signs << 15) | (exponents << 7) | fraction).astype(np.uint16)
            return words, (words.astype(np.uint32) << 16).view(np.float32)

        w, weights = sample(rows)
        x, inputs = sample(states)
        fp32 = np.empty((states, rows), np.float32)
        bf = np.empty((rows, states), np.uint16)
        for fn, a, out in ((lib.forward, inputs.T.copy(), bf), (lib.stripe8, inputs, fp32)):
            fn.argtypes = [ct.c_int] * 3 + [ct.c_void_p] * 3
            fn.restype = None
            fn(rows, dim, states, weights.ctypes.data, a.ctypes.data, out.ctypes.data)
        for i, j in np.ndindex((states, rows)):
            self.assertEqual(ref.cast_word(ref.forward(x[i], w[j])), bf[j, i])
            self.assertEqual(ref.value(ref.stripe8(x[i], w[j])), fp32[i, j])

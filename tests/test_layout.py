"""CPU contract checks for the attention and dense projection fixtures."""

from itertools import permutations, product
import unittest

import numpy as np
from src.attention.prefill import PAGE, plan


class Addressing(unittest.TestCase):
    def test_all_small_tables(self):
        for page in (1, 2, 3, 5):
            for ids in permutations(range(3)):
                flat = [i * page + offset for i in ids for offset in range(page)]
                for n in range(1, len(flat) + 1):
                    for past in range(n):
                        result = plan([0, n - past], [n], [ids], 3, page)
                        self.assertEqual(result.slots, tuple(flat[past:n]))
                        self.assertEqual(result.history, (past,))
                        self.assertEqual(result.direct, past == 0 and n > 1)

    def test_partial_page_and_prefix(self):
        ids = [7, 0, 13, 1, 5, 3, 15, 2]
        result = plan([0, 4096], [4096], [ids], 16)
        self.assertEqual(result.slots[-1], 2 * PAGE + 63)
        self.assertEqual(len(set(result.slots)), 4096)
        self.assertTrue(result.direct)
        tail = plan([0, 37], [1189], [ids], 16)
        self.assertEqual(tail.slots, result.slots[1152:1189])
        self.assertFalse(tail.direct)
        # Equal maxima do not imply an empty history in every sequence.
        mixed = plan([0, 3, 5], [3, 3], [[0], [1]], 2)
        self.assertEqual(max(mixed.lengths), 3)
        self.assertFalse(mixed.direct)

    def test_invalid_metadata(self):
        for s, n, pages in (
            ([0, 0], [1], [[1]]),
            ([0, 5], [4], [[1]]),
            ([0, 2], [8], [[0]]),
            ([0, 2], [8], [[0, 0]]),
            ([0, 2], [4], [[2]]),
            ([0, 2], [4], [[-1]]),
            ([0, 2], [4], [[True]]),
            ([0, 1, 3], [1, 2], [[0], [0]]),
            ([1, 2], [2], [[0]]),
        ):
            with self.subTest(s=s, n=n, pages=pages), self.assertRaises(ValueError):
                plan(s, n, pages, 2, 4)


class Fragments(unittest.TestCase):
    def test_mma_pair_coordinates(self):
        # Independently invert the store address using lane / pair identities.
        words = np.arange(65536, dtype=np.uint16).reshape(256, 256)
        for width in (8, 16):
            packed = []
            for tile, j, lane in product(range(256 // width), range(16), range(32)):
                g, u = divmod(lane, 4)
                for half, bank in product(range(2), range(width // 8)):
                    row = width * tile + g + 8 * bank
                    start = 16 * j + 2 * u + 8 * half
                    packed.extend(words[row, start : start + 2])
            r, c = np.indices(words.shape)
            slab = (r // width) * 16 + c // 16
            lane = 4 * (r % 8) + (c % 8) // 2
            chunk = (c % 16) // 8 * (width // 8) + (r % width) // 8
            address = ((32 * slab + lane) * (width // 4) + chunk) * 2 + c % 2
            self.assertEqual(len(np.unique(address)), words.size)
            np.testing.assert_array_equal(np.asarray(packed)[address], words)

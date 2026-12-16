"""Small, inspectable arithmetic witnesses for finite normal BF16 operands.

One input unit is 2^-133, one product unit is 2^-266. Python integers avoid a
second rounding in the reference. The block model follows Khattak and Mikaitis
(arXiv 2512.07004). This is an empirical model with a deliberately narrow domain.
"""

import math
import operator
import struct
from dataclasses import dataclass

PRODUCT_SCALE = 266


def units(word):
    """Decode a BF16 word into integer units. Keep the tested operand range."""
    word = operator.index(word)
    if not 0 <= word <= 0xFFFF:
        raise ValueError("word outside uint16")
    if word & 0x7FFF == 0:
        return 0
    exponent = (word >> 7) & 255
    if not 77 <= exponent <= 139:
        raise ValueError("outside the finite normal operand envelope")
    magnitude = (128 + (word & 127)) << (exponent - 1)
    return -magnitude if word & 0x8000 else magnitude


def trim(x, shift):
    """Drop low bits of the magnitude. Signed right shift would floor negatives."""
    if shift <= 0:
        return x
    value = (abs(x) >> shift) << shift
    return -value if x < 0 else value


def nearest(x, precision):
    """Nearest, ties to even, on the integer lattice for ordinary FP32/BF16 sums."""
    if precision not in (8, 24):
        raise ValueError("use 8 or 24 significant bits")
    if not x:
        return 0
    shift = max(0, abs(x).bit_length() - precision)
    if not shift:
        return x
    high, rem = divmod(abs(x), 1 << shift)
    half = 1 << (shift - 1)
    high += rem > half or (rem == half and high % 2 == 1)
    value = high << shift
    return -value if x < 0 else value


def cast_word(x):
    """Convert a product-unit integer to a normal BF16 word with a single rounding."""
    if x == 0:
        return 0
    a = abs(nearest(x, 8))
    exp = a.bit_length() - 1 - PRODUCT_SCALE
    if not -126 <= exp <= 127:
        raise ValueError("unsupported underflow or overflow")
    return ((x < 0) << 15) | ((exp + 127) << 7) | ((a >> (exp + PRODUCT_SCALE - 7)) & 127)


def value(x):
    """For displaying small witnesses only."""
    return math.ldexp(x, -PRODUCT_SCALE)


def as_word(x):
    """Get the BF16 encoding of an already exactly representable finite normal."""
    raw = struct.unpack("<I", struct.pack("<f", x))[0]
    if not math.isfinite(x) or raw & 0xFFFF or struct.unpack("<f", struct.pack("<I", raw))[0] != x:
        raise ValueError("input must already be representable")
    units(raw >> 16)
    return raw >> 16


def _terms(x, w):
    if not 0 < len(x) == len(w) <= 1024:
        raise ValueError("expected equal lengths in [1, 1024]")
    return [units(a) * units(b) for a, b in zip(x, w, strict=True)]


def forward(x, w):
    """One ordered FP32 fused multiply-add per term."""
    total = 0
    for v in _terms(x, w):
        total = nearest(total + v, 24)
    return total


def stripe8(x, w):
    """Eight strided lanes followed by pairwise reductions at distances 4, 2, 1."""
    lanes = [0] * 8
    for i, term in enumerate(_terms(x, w)):
        lanes[i % 8] = nearest(lanes[i % 8] + term, 24)
    for stride in (4, 2, 1):
        lanes = [nearest(lanes[j] + lanes[j + stride], 24) for j in range(stride)]
    return lanes[0]


@dataclass(frozen=True)
class Ledger:
    exact: int
    inferred: int
    positive: int
    negative: int
    carry: int
    normalization: int

    def closes(self):
        return self.exact - self.inferred == (
            self.positive - self.negative + self.carry + self.normalization
        )


def block16(x, w):
    """Explain a finite dot by recording the error source at every 16-term update."""
    p = _terms(x, w)
    if len(p) % 16:
        raise ValueError("block16 needs a whole number of 16-term blocks")
    z = pos = neg = carry = norm = 0
    for lo in range(0, len(p), 16):
        # Add the unbiased exponents of the two inputs, before normalizing the
        # product. Adding 266 to express the result in lattice units leaves +12.
        peaks = [abs(z).bit_length() - 1]
        for j in range(lo, lo + 16):
            if p[j]:
                peaks.append(((int(x[j]) >> 7) & 255) + ((int(w[j]) >> 7) & 255) + 12)
        shift = max(0, max(peaks) - 25)
        total = trim(z, shift)
        carry += z - total
        for term in p[lo : lo + 16]:
            aligned = trim(term, shift)
            total += aligned
            if term > 0:
                pos += term - aligned
            else:
                neg += aligned - term
        z = trim(total, abs(total).bit_length() - 24)
        norm += total - z
    return Ledger(sum(p), z, pos, neg, carry, norm)


def split_witness():
    """A sparse length-3584 dot, with two nonempty 256-term partial sums."""
    terms = [128, 0.25, -128]
    serial = sum(terms)
    first_word = cast_word(int((terms[0] + terms[1]) * (1 << PRODUCT_SCALE)))
    rounded_first = math.ldexp(units(first_word), -133)
    return serial, rounded_first + terms[2]

"""Reversible control using the BF16 word order and a conventional DEFLATE stream.

Input and output are opaque unsigned words. No floating-point conversions occur.
The 16-byte descriptor and 128-byte payload accounting follow the synthetic
compression study. This demo also makes the stream length and CRC explicit.
"""

from struct import Struct
import zlib

import numpy as np

HEADER = Struct("<4sIII")
ALIGNMENT = 128
MAX_WORDS = 1 << 20
MAGIC = b"BF16"


def _check(words):
    if not isinstance(words, np.ndarray) or words.dtype != np.dtype("uint16"):
        raise TypeError("supply the original BF16 storage as native uint16 words")


def ordered_key(words):
    """Permutation of all 2**16 bit patterns, including signed zeros and NaNs."""
    _check(words)
    return np.where(words & 0x8000, ~words, words ^ 0x8000).astype(np.uint16)


def from_key(keys):
    _check(keys)
    return np.where(keys & 0x8000, keys ^ 0x8000, ~keys).astype(np.uint16)


def aligned(size):
    return (size + ALIGNMENT - 1) // ALIGNMENT * ALIGNMENT


def encode(words):
    """Encode one tile in row-major order. The caller retains its logical shape."""
    _check(words)
    if not 0 < words.size <= MAX_WORDS:
        raise ValueError("invalid tile size")
    raw = words.astype("<u2", copy=False).tobytes(order="C")
    compressed = zlib.compress(raw, level=1)
    header = HEADER.pack(MAGIC, words.size, len(compressed), zlib.crc32(raw))
    return header + compressed.ljust(aligned(len(compressed)), b"\0")


def decode(blob):
    """Require one complete, bounded stream and canonical zero padding."""
    if len(blob) < HEADER.size:
        raise ValueError("missing header")
    magic, count, size, expected = HEADER.unpack_from(blob)
    if magic != MAGIC or not 0 < count <= MAX_WORDS or not 0 < size <= 3 * MAX_WORDS:
        raise ValueError("invalid descriptor")
    if len(blob) != HEADER.size + aligned(size) or any(blob[HEADER.size + size :]):
        raise ValueError("invalid extent or padding")
    decoder = zlib.decompressobj()
    try:
        raw = decoder.decompress(blob[HEADER.size : HEADER.size + size], count * 2 + 1)
    except zlib.error as error:
        raise ValueError("invalid compressed data") from error
    if not decoder.eof or decoder.unused_data or decoder.unconsumed_tail:
        raise ValueError("truncated or trailing stream")
    if len(raw) != count * 2 or zlib.crc32(raw) != expected:
        raise ValueError("wrong size or checksum")
    return np.frombuffer(raw, dtype="<u2").astype(np.uint16, copy=True)

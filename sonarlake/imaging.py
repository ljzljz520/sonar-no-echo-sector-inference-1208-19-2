"""Grayscale PNG codec and synthetic side-scan sonar imagery.

Only the Python standard library is available in the target environment, so
the PNG reader/writer is implemented directly on zlib.  Every image produced
here is a single-channel 8-bit grayscale picture of a 96x96 lakebed cell.
"""

from __future__ import annotations

import struct
import zlib
from array import array

SIZE = 96


# --------------------------------------------------------------------------- #
# Minimal grayscale PNG
# --------------------------------------------------------------------------- #
def _chunk(tag: bytes, payload: bytes) -> bytes:
    return (
        struct.pack(">I", len(payload))
        + tag
        + payload
        + struct.pack(">I", zlib.crc32(tag + payload) & 0xFFFFFFFF)
    )


def write_png(path: str, pixels, size: int = SIZE) -> None:
    """Write an 8-bit grayscale PNG from a flat indexable sequence."""
    if len(pixels) != size * size:
        raise ValueError("pixels must fill a size*size square")
    raw = bytearray()
    row_bytes = bytes
    for r in range(size):
        raw.append(0)  # filter type 0 (none) for this scanline
        raw.extend(row_bytes(pixels[r * size:(r + 1) * size]))
    ihdr = struct.pack(">IIBBBBB", size, size, 8, 0, 0, 0, 0)
    with open(path, "wb") as fh:
        fh.write(b"\x89PNG\r\n\x1a\n")
        fh.write(_chunk(b"IHDR", ihdr))
        fh.write(_chunk(b"IDAT", zlib.compress(bytes(raw), 6)))
        fh.write(_chunk(b"IEND", b""))


def read_png(path: str):
    """Read an 8-bit grayscale PNG; returns (size, flat list of ints)."""
    with open(path, "rb") as fh:
        blob = fh.read()
    if blob[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("not a PNG file: %s" % path)
    pos = 8
    width = height = bit_depth = color_type = 0
    idat = bytearray()
    while pos < len(blob):
        (length,) = struct.unpack(">I", blob[pos:pos + 4])
        tag = blob[pos + 4:pos + 8]
        payload = blob[pos + 8:pos + 8 + length]
        pos += 12 + length
        if tag == b"IHDR":
            width, height, bit_depth, color_type = struct.unpack(">IIBB", payload[:10])
        elif tag == b"IDAT":
            idat.extend(payload)
        elif tag == b"IEND":
            break
    if bit_depth != 8 or color_type != 0:
        raise ValueError("only 8-bit grayscale PNGs are supported")
    raw = zlib.decompress(bytes(idat))
    stride = width
    pixels = array("B")
    prev = bytearray(stride)
    i = 0
    for _ in range(height):
        ftype = raw[i]
        i += 1
        line = bytearray(raw[i:i + stride])
        i += stride
        if ftype == 1:  # Sub
            for x in range(1, stride):
                line[x] = (line[x] + line[x - 1]) & 0xFF
        elif ftype == 2:  # Up
            for x in range(stride):
                line[x] = (line[x] + prev[x]) & 0xFF
        elif ftype == 3:  # Average
            for x in range(stride):
                left = line[x - 1] if x else 0
                line[x] = (line[x] + (left + prev[x]) // 2) & 0xFF
        elif ftype == 4:  # Paeth
            for x in range(stride):
                a = line[x - 1] if x else 0
                b = prev[x]
                c = prev[x - 1] if x else 0
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                pr = a if pa <= pb and pa <= pc else (b if pb <= pc else c)
                line[x] = (line[x] + pr) & 0xFF
        elif ftype != 0:
            raise ValueError("unknown PNG filter %d" % ftype)
        pixels.extend(line)
        prev = line
    return width, list(pixels)


# --------------------------------------------------------------------------- #
# Sonar texture synthesis
# --------------------------------------------------------------------------- #
CLASS_FLAT = "flat"
CLASS_LOSS = "loss"
CLASS_SHOAL = "shoal"
CLASSES = (CLASS_FLAT, CLASS_SHOAL, CLASS_LOSS)


def _gauss(rng, mu: float, sigma: float) -> float:
    return rng.gauss(mu, sigma)


def synthesize(kind: str, rng):
    """Return a 96x96 flat list of grayscale values for one sonar cell."""
    n = SIZE
    img = [0] * (n * n)
    if kind == CLASS_LOSS:
        # Signal dropout: a big black (no-echo) sector plus a few stray
        # speckles.  Zero pixels are the visual signature of lost returns.
        drop_r0 = rng.uniform(0.05, 0.30) * n
        drop_r1 = rng.uniform(0.55, 0.95) * n
        a0 = rng.uniform(0.0, 5.0)
        a1 = rng.uniform(1.6, 3.0)
        cx, cy = n / 2, n / 2
        for r in range(n):
            for c in range(n):
                dx, dy = c - cx, r - cy
                rad = (dx * dx + dy * dy) ** 0.5
                ang = math_atan2(dy, dx)
                if drop_r0 <= rad <= drop_r1 and a0 <= ang % 6.2831853 <= a0 + a1:
                    img[r * n + c] = 0
                elif rng.random() < 0.015:
                    img[r * n + c] = max(0, min(255, int(_gauss(rng, 60, 18))))
                else:
                    img[r * n + c] = max(0, min(255, int(_gauss(rng, 35, 12))))
        return img

    # Flat bed vs shoal: range attenuation + textured backscatter.
    if kind == CLASS_FLAT:
        base, sigma, edge_level = 128.0, 14.0, 6.0
    else:  # shoal: brighter, stronger relief texture and a bright ridge
        base, sigma, edge_level = 178.0, 26.0, 20.0
    ridge_c = rng.uniform(0.25, 0.75) * n
    ridge_w = rng.uniform(3.0, 7.0)
    phase = rng.uniform(0.0, 6.2831853)
    prev_row = [base] * n
    for r in range(n):
        row_start = r * n
        prev_v = base
        for c in range(n):
            range_atten = 1.0 - 0.35 * (r / n)
            ripple = math_sin(phase + r * 0.35 + c * 0.12) * edge_level
            ridge = 0.0
            if kind == CLASS_SHOAL:
                d = (c - ridge_c) / ridge_w
                ridge = 42.0 * math_exp(-d * d)
            v = (base + ripple + ridge) * range_atten + _gauss(rng, 0, sigma)
            # gentle horizontal correlation so texture looks like returns
            v = 0.8 * v + 0.2 * prev_v
            prev_v = v
            img[row_start + c] = int(max(0, min(255, v)))
        prev_row = img[row_start:row_start + n]
    return img


# small wrappers keep the hot loop import-local and easy to patch in tests
import math as _math

math_atan2 = _math.atan2
math_sin = _math.sin
math_exp = _math.exp

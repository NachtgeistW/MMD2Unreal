"""Create an import copy for MMD2Unreal issue #6. Requires Python 3.9+."""

import argparse
import math
import struct
import sys
from fractions import Fraction
from pathlib import Path


def has_area(a, b, c):
    # No tolerance: even a tiny non-collinear face protects its SDEF vertices.
    if a == b or a == c or b == c:
        return False
    x, y, z = (u - v for u, v in zip(b, a))
    p, q, r = (u - v for u, v in zip(c, a))
    if y * r != z * q or z * p != x * r or x * q != y * p:
        return True
    # Check apparent collinearity exactly before discarding a face. Even a
    # double can lose a tiny difference between two PMX float32 positions.
    x, y, z = (Fraction(u) - Fraction(v) for u, v in zip(b, a))
    p, q, r = (Fraction(u) - Fraction(v) for u, v in zip(c, a))
    return y * r != z * q or z * p != x * r or x * q != y * p


def inspect_pmx(data):
    """Return SDEF count, valid SDEF corner count and orphan record offsets."""
    pos = 0

    def take(size):
        nonlocal pos
        start = pos
        if size < 0 or size > len(data) - start:
            raise ValueError(f"Invalid size or truncated PMX at byte {start}")
        pos += size
        return start

    def count():
        value, = struct.unpack_from("<i", data, take(4))
        if value < 0:
            raise ValueError(f"Negative count at byte {pos - 4}")
        return value

    magic, version, size = struct.unpack_from("<4s4sB", data, take(9))
    if magic != b"PMX " or version not in (struct.pack("<f", 2.0), struct.pack("<f", 2.1)):
        raise ValueError("Expected PMX 2.0 or 2.1")
    if size != 8:
        raise ValueError("Unsupported PMX globals")
    encoding, uv, *widths = struct.unpack_from("<8B", data, take(size))
    if encoding > 1 or uv > 4 or any(n not in (1, 2, 4) for n in widths):
        raise ValueError("Invalid PMX encoding, additional UV count or index width")
    vertex_size, bone_size = widths[0], widths[3]
    for _ in range(4):  # Localized names and comments
        take(count())

    # Bytes following the deform type for BDEF1, BDEF2, BDEF4, SDEF and QDEF.
    bdef2 = 2 * bone_size + 4
    bdef4 = 4 * bone_size + 16
    lengths = (bone_size, bdef2, bdef4, bdef2 + 36, bdef4)
    positions = []
    sdef = {}
    for i in range(count()):
        xyz = struct.unpack_from("<3f", data, take(32 + 16 * uv))
        if not all(map(math.isfinite, xyz)):
            raise ValueError(f"Non-finite position at vertex {i}")
        positions.append(xyz)
        offset = take(1)
        kind = data[offset]
        if kind >= len(lengths) or (kind == 4 and version == struct.pack("<f", 2.0)):
            raise ValueError(f"Unexpected deform type {kind} at vertex {i}")
        if kind == 3:
            sdef[i] = (offset, offset + 1 + bdef2)
        take(lengths[kind] + 4)  # Includes edge scale

    indices = count()
    if not indices or indices % 3:
        raise ValueError("Expected a non-empty triangle list")
    triangle = struct.Struct("<3" + {1: "B", 2: "H", 4: "I"}[vertex_size])
    start = take(indices * vertex_size)
    used = set()
    corners = 0
    for a, b, c in triangle.iter_unpack(memoryview(data)[start:pos]):
        if max(a, b, c) >= len(positions):
            raise ValueError("Triangle references a missing vertex")
        if has_area(positions[a], positions[b], positions[c]):
            used.update((a, b, c))
            corners += (a in sdef) + (b in sdef) + (c in sdef)
    if not used:
        raise ValueError("No non-degenerate triangles")
    orphans = [span for i, span in sdef.items() if i not in used]
    return len(sdef), corners, orphans


def repair(data):
    total, corners, offsets = inspect_pmx(data)
    if not offsets:
        return data, 0, total, corners
    output = bytearray()
    start = 0
    for offset, end in offsets:
        output.extend(data[start:offset])
        output.append(1)  # BDEF2 has the same two bone indices and weight.
        output.extend(data[offset + 1:end])
        start = end + 36  # Omit only the three SDEF vectors C, R0 and R1.
    output.extend(data[start:])  # Preserve faces and all subsequent sections verbatim.
    result = bytes(output)
    if inspect_pmx(result) != (total - len(offsets), corners, []):
        raise ValueError("Output failed SDEF verification")
    return result, len(offsets), total, corners


def process(path, check=False):
    if path.suffix.lower() != ".pmx":
        raise ValueError("Expected a .pmx file")
    result, changed, total, corners = repair(path.read_bytes())
    summary = f"{path.name}: orphan SDEF {changed}/{total}, retained SDEF corners {corners}"
    if check or not changed:
        return summary + " (no file written)"
    target = path.with_name(path.stem + "_M2U.pmx")
    with target.open("xb") as stream:
        stream.write(result)
    return summary + f"\n  -> {target}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Inspect without writing")
    parser.add_argument("files", nargs="*", type=Path, help="Input PMX files")
    args = parser.parse_args()
    gui = not args.files
    if gui:
        try:
            import tkinter as tk
            from tkinter import filedialog, messagebox
            root = tk.Tk()
            root.withdraw()
        except ImportError as exc:
            parser.error(f"Pass PMX paths on the command line. GUI unavailable: {exc}")
        except tk.TclError as exc:
            parser.error(f"Pass PMX paths on the command line. GUI unavailable: {exc}")
        args.files = [Path(p) for p in filedialog.askopenfilenames(
            title="MMD2Unreal - Select PMX files", filetypes=[("PMX", "*.pmx")])]
        if not args.files:
            return 0
    messages = []
    failed = False
    for path in args.files:
        try:
            messages.append(process(path, args.check))
        except (OSError, ValueError) as exc:
            failed = True
            messages.append(f"{path.name}: {exc}")
    report = "\n".join(messages)
    if gui:
        show = messagebox.showwarning if failed else messagebox.showinfo
        show("MMD2Unreal - SDEF", report)
    else:
        print(report, file=sys.stderr if failed else sys.stdout)
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())

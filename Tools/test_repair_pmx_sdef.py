import itertools
import struct
import tempfile
import unittest
from pathlib import Path

from repair_pmx_sdef import has_area, process, repair


def fixture(vi=1, bi=1, uv=0, version=2.1, fixed=False, faces=(0, 1, 2, 0, 2, 3)):
    """Vertex 3 is collinear with 0 and 2. Vertex 4 is never referenced."""
    data = bytearray(struct.pack("<4sf9B", b"PMX ", version, 8, 1, uv, vi, 1, 1, bi, 1, 1))
    for text in ("テスト".encode(), b"", b"test", b""):
        data += struct.pack("<i", len(text)) + text
    data += struct.pack("<i", 7)
    points = [(0, 0), (1e-15, 0), (0, 1), (0, 2), (1, 1), (1, 2), (1, 3)]
    first = (1).to_bytes(bi, "little")
    pair = first + (2).to_bytes(bi, "little")
    for i, (x, y) in enumerate(points):
        data += struct.pack("<3f", x, y, 0) + bytes(20 + uv * 16)
        if i == 1:
            data += b"\x00" + first
        elif i in (5, 6):
            data += bytes([4 if i == 6 and version == 2.1 else 2]) + pair * 2 + bytes(16)
        else:
            weight = pair + struct.pack("<f", 0.625)
            if fixed and i in (3, 4):
                data += b"\x01" + weight
            else:
                data += b"\x03" + weight + struct.pack("<9f", *range(9))
        data += struct.pack("<f", 1.25)
    data += struct.pack("<i", len(faces))
    for index in faces:
        data += index.to_bytes(vi, "little")
    return bytes(data) + b"\x00\xffopaque trailing sections\x03"


class RepairTests(unittest.TestCase):
    def test_roundoff_does_not_remove_a_tiny_face(self):
        self.assertTrue(has_area((1.0, 1.0, 0), (0, 0, 0), (1e-25, 0, 0)))

    def test_preserves_all_other_bytes(self):
        # Two vertices use both a tiny but valid triangle and a collapsed one.
        for args in itertools.product((1, 2, 4), (1, 2, 4), (0, 4), (2.0, 2.1)):
            with self.subTest(args=args):
                self.assertEqual(repair(fixture(*args)), (fixture(*args, fixed=True), 2, 4, 2))

    def test_idempotent(self):
        data = fixture(fixed=True)
        self.assertEqual(repair(data), (data, 0, 2, 2))

    def test_bad_inputs(self):
        for data in (b"", b"PMD" + fixture()[3:], fixture()[:90], fixture(uv=5),
                     fixture(faces=(0, 1, 7)), fixture(faces=(0, 1)), fixture(faces=(0, 0, 2))):
            with self.assertRaises(ValueError):
                repair(data)

    def test_no_overwrite(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "衣装.pmx"
            target = Path(folder) / "衣装_M2U.pmx"
            source.write_bytes(fixture())
            process(source, check=True)
            self.assertFalse(target.exists())
            process(source)
            self.assertEqual(target.read_bytes(), fixture(fixed=True))
            process(target)
            self.assertFalse((Path(folder) / "衣装_M2U_M2U.pmx").exists())
            target.write_bytes(b"existing file")
            with self.assertRaises(FileExistsError):
                process(source)
            self.assertEqual(target.read_bytes(), b"existing file")
            self.assertEqual(source.read_bytes(), fixture())


if __name__ == "__main__":
    unittest.main()

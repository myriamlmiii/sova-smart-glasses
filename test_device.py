import unittest
import struct
from pathlib import Path
from device import next_audio, summarize


class Checks(unittest.TestCase):
    def test_disconnect(self):
        self.assertEqual(next_audio(False, None, "stale"), "offline_notice.wav")
        self.assertEqual(next_audio(False, "warning", "stale"), "warning")

    def test_timing(self):
        s = summarize(list(range(1,101)))
        self.assertEqual(s["p95_ms"],95)
        self.assertEqual(s["p50_ms"],50.5)

    def test_binary_stl(self):
        raw = Path("hardware/sova_glasses.stl").read_bytes()
        n, = struct.unpack_from("<I", raw, 80)
        self.assertGreater(n,0)
        self.assertEqual(len(raw), 84+50*n)

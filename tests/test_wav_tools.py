import io
import json
import math
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout

from wav_tools import (
    WavError,
    dbfs,
    peak,
    read_wav,
    resample,
    rms,
    tone,
    trim,
    write_wav,
)
from wav_tools.cli import main


class TestRoundtrip(unittest.TestCase):
    def roundtrip(self, samples, width, channels):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "t.wav")
            write_wav(path, samples, 8000, channels=channels, sample_width=width)
            info = read_wav(path)
            return info

    def test_16bit_roundtrip(self):
        samples = [0.0, 0.5, -0.5, 1.0, -1.0, 0.25]
        info = self.roundtrip(samples, 2, 1)
        self.assertEqual(info["sample_rate"], 8000)
        self.assertEqual(info["channels"], 1)
        self.assertEqual(info["sample_width"], 2)
        self.assertEqual(info["n_frames"], 6)
        self.assertAlmostEqual(info["duration"], 6 / 8000)
        for got, want in zip(info["samples"], samples):
            self.assertAlmostEqual(got, want, places=3)

    def test_8bit_roundtrip(self):
        samples = [0.0, 0.5, -0.5, 1.0, -1.0]
        info = self.roundtrip(samples, 1, 1)
        self.assertEqual(info["sample_width"], 1)
        for got, want in zip(info["samples"], samples):
            self.assertAlmostEqual(got, want, delta=0.02)

    def test_24bit_roundtrip(self):
        samples = [0.0, 0.5, -0.5, 0.99, -0.99]
        info = self.roundtrip(samples, 3, 1)
        self.assertEqual(info["sample_width"], 3)
        for got, want in zip(info["samples"], samples):
            self.assertAlmostEqual(got, want, places=5)

    def test_32bit_roundtrip(self):
        samples = [0.0, 0.5, -0.5, 0.999, -0.999]
        info = self.roundtrip(samples, 4, 1)
        self.assertEqual(info["sample_width"], 4)
        for got, want in zip(info["samples"], samples):
            self.assertAlmostEqual(got, want, places=6)

    def test_stereo_interleaving(self):
        samples = [1.0, -1.0, 0.5, -0.5, 0.25, -0.25]
        info = self.roundtrip(samples, 2, 2)
        self.assertEqual(info["channels"], 2)
        self.assertEqual(info["n_frames"], 3)
        for got, want in zip(info["samples"], samples):
            self.assertAlmostEqual(got, want, places=3)

    def test_clipping_on_write(self):
        info = self.roundtrip([2.0, -2.0, 0.0], 2, 1)
        self.assertAlmostEqual(info["samples"][0], 32767 / 32768, places=4)
        self.assertAlmostEqual(info["samples"][1], -1.0, places=3)

    def test_write_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = os.path.join(tmp, "x.wav")
            with self.assertRaises(WavError):
                write_wav(p, [0.1, 0.2, 0.3], 8000, channels=2)
            with self.assertRaises(WavError):
                write_wav(p, [0.1], 0)
            with self.assertRaises(WavError):
                write_wav(p, [0.1], 8000, channels=0)
            with self.assertRaises(WavError):
                write_wav(p, [0.1], 8000, sample_width=5)
            with self.assertRaises(WavError):
                write_wav(p, [0.1], True)

    def test_read_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing = os.path.join(tmp, "missing.wav")
            with self.assertRaises(WavError):
                read_wav(missing)
            bad = os.path.join(tmp, "bad.wav")
            with open(bad, "wb") as fh:
                fh.write(b"RIFFxxxxWAVEfmt ")
            with self.assertRaises(WavError):
                read_wav(bad)
            empty = os.path.join(tmp, "empty.wav")
            with open(empty, "wb") as fh:
                fh.write(b"")
            with self.assertRaises(WavError):
                read_wav(empty)


class TestSignals(unittest.TestCase):
    def test_tone_frequency_and_amplitude(self):
        rate = 8000
        samples = tone(440.0, 1.0, rate, amplitude=0.5)
        self.assertEqual(len(samples), 8000)
        self.assertAlmostEqual(peak(samples), 0.5, places=6)
        # count positive-going zero crossings -> ~440 cycles
        crossings = 0
        for i in range(1, len(samples)):
            if samples[i - 1] <= 0 < samples[i]:
                crossings += 1
        self.assertAlmostEqual(crossings, 440, delta=1)

    def test_tone_rms(self):
        samples = tone(100.0, 1.0, 8000, amplitude=0.8)
        self.assertAlmostEqual(rms(samples), 0.8 / math.sqrt(2), places=2)

    def test_tone_stereo_split(self):
        samples = tone(200.0, 0.1, 8000, channels=2)
        self.assertEqual(len(samples), 1600)
        self.assertAlmostEqual(samples[0], samples[1], places=9)

    def test_tone_validation(self):
        for kwargs in [
            dict(freq=0), dict(freq=-1), dict(duration_s=0), dict(rate=0),
            dict(amplitude=2.0), dict(amplitude=-0.1), dict(channels=0),
        ]:
            base = dict(freq=440, duration_s=0.1, rate=8000, amplitude=0.5, channels=1)
            base.update(kwargs)
            with self.assertRaises(WavError, msg=str(kwargs)):
                tone(**base)

    def test_peak_rms_dbfs(self):
        self.assertEqual(peak([]), 0.0)
        self.assertEqual(rms([]), 0.0)
        self.assertEqual(peak([0.5, -0.9, 0.3]), 0.9)
        self.assertAlmostEqual(rms([1.0, -1.0, 1.0, -1.0]), 1.0)
        self.assertAlmostEqual(rms([0.5, -0.5]), 0.5)
        self.assertIsNone(dbfs(0.0))
        self.assertAlmostEqual(dbfs(1.0), 0.0)
        self.assertAlmostEqual(dbfs(0.5), -6.0206, places=3)


class TestResample(unittest.TestCase):
    def test_length_and_duration(self):
        rate = 8000
        samples = tone(200.0, 1.0, rate, amplitude=0.5)
        up = resample(samples, 1, rate, 16000)
        self.assertEqual(len(up), 16000)
        down = resample(samples, 1, rate, 4000)
        self.assertEqual(len(down), 4000)
        self.assertAlmostEqual(len(up) / 16000, len(samples) / 8000, places=6)

    def test_shape_preserved(self):
        samples = tone(200.0, 1.0, 8000, amplitude=0.5)
        down = resample(samples, 1, 8000, 8000)
        self.assertEqual(down, samples)
        up = resample(samples, 1, 8000, 16000)
        self.assertAlmostEqual(peak(up), 0.5, delta=0.01)
        crossings = sum(1 for i in range(1, len(up)) if up[i - 1] <= 0 < up[i])
        self.assertAlmostEqual(crossings, 200, delta=2)

    def test_stereo_resample(self):
        samples = [0.0, 1.0, 0.5, 0.5, 1.0, 0.0, 0.5, -0.5]
        out = resample(samples, 2, 2, 4)
        self.assertEqual(len(out) % 2, 0)
        self.assertEqual(len(out) // 2, 8)

    def test_constant(self):
        out = resample([0.5] * 100, 1, 100, 50)
        self.assertEqual(len(out), 50)
        self.assertTrue(all(abs(v - 0.5) < 1e-9 for v in out))

    def test_resample_validation(self):
        with self.assertRaises(WavError):
            resample([0.1, 0.2], 2, 0, 100)
        with self.assertRaises(WavError):
            resample([0.1, 0.2], 1, 100, 0)
        with self.assertRaises(WavError):
            resample([0.1, 0.2, 0.3], 2, 100, 200)
        self.assertEqual(resample([], 1, 8000, 16000), [])


class TestTrim(unittest.TestCase):
    def test_trim_frames(self):
        samples = list(range(100))  # 10 frames stereo
        out = trim(samples, 2, 10, start_s=0.2, end_s=0.5)
        self.assertEqual(len(out), 6)
        self.assertEqual(out[0], 4)
        self.assertEqual(out[-1], 9)

    def test_trim_default_end(self):
        samples = list(range(20))
        out = trim(samples, 1, 10, start_s=1.0)
        self.assertEqual(out[0], 10)
        self.assertEqual(len(out), 10)

    def test_trim_errors(self):
        with self.assertRaises(WavError):
            trim([0.1, 0.2], 1, 10, start_s=-1)
        with self.assertRaises(WavError):
            trim([0.1, 0.2], 1, 10, start_s=1, end_s=0.5)
        with self.assertRaises(WavError):
            trim([0.1, 0.2], 1, 10, start_s=5, end_s=6)
        with self.assertRaises(WavError):
            trim([0.1, 0.2, 0.3], 2, 10)


class TestCli(unittest.TestCase):
    def test_tone_info_stats_trim_resample(self):
        with tempfile.TemporaryDirectory() as tmp:
            wav = os.path.join(tmp, "t.wav")
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = main(["tone", "--freq", "440", "--duration", "1.0", "--rate", "8000", "--out", wav])
            self.assertEqual(rc, 0)
            self.assertIn("wrote 8000 frames", buf.getvalue())

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = main(["info", "--in", wav, "--json"])
            self.assertEqual(rc, 0)
            info = json.loads(buf.getvalue())
            self.assertEqual(info["sample_rate"], 8000)
            self.assertEqual(info["n_frames"], 8000)
            self.assertAlmostEqual(info["peak"], 0.5, delta=0.01)
            self.assertAlmostEqual(info["rms"], 0.5 / math.sqrt(2), delta=0.01)
            self.assertAlmostEqual(info["dbfs"], 20 * math.log10(0.5 / math.sqrt(2)), delta=0.06)
            self.assertNotIn("samples", info)

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = main(["stats", "--in", wav])
            self.assertEqual(rc, 0)
            self.assertIn("dBFS:", buf.getvalue())

            cut = os.path.join(tmp, "cut.wav")
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = main(["trim", "--in", wav, "--out", cut, "--start", "0.25", "--end", "0.5"])
            self.assertEqual(rc, 0)
            self.assertIn("wrote 2000 frames", buf.getvalue())
            info2 = read_wav(cut)
            self.assertEqual(info2["n_frames"], 2000)

            small = os.path.join(tmp, "small.wav")
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = main(["resample", "--in", wav, "--out", small, "--rate", "4000"])
            self.assertEqual(rc, 0)
            self.assertIn("wrote 4000 frames", buf.getvalue())
            self.assertEqual(read_wav(small)["sample_rate"], 4000)

    def test_silent_stats(self):
        with tempfile.TemporaryDirectory() as tmp:
            wav = os.path.join(tmp, "silent.wav")
            write_wav(wav, [0.0] * 100, 8000, channels=1, sample_width=2)
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = main(["stats", "--in", wav, "--json"])
            self.assertEqual(rc, 0)
            stats = json.loads(buf.getvalue())
            self.assertEqual(stats["peak"], 0.0)
            self.assertIsNone(stats["dbfs"])

    def test_cli_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing = os.path.join(tmp, "missing.wav")
            with redirect_stderr(io.StringIO()):
                self.assertEqual(main(["info", "--in", missing]), 2)
                self.assertEqual(main(["trim", "--in", missing, "--out", os.path.join(tmp, "o.wav")]), 2)
                self.assertEqual(main(["tone", "--freq", "0", "--out", os.path.join(tmp, "o.wav")]), 2)


if __name__ == "__main__":
    unittest.main()

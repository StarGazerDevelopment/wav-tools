# wav-tools

Zero-dependency **PCM WAV toolkit** (Python 3.8+ stdlib only): read and write
8/16/24/32-bit PCM WAV files as normalised floats, resample, trim, generate
sine tones, and compute peak / RMS / dBFS statistics.

Handy for audio experiments, dataset prep, and test-signal generation without
NumPy, SciPy, or ffmpeg.

## Usage

```bash
python -m wav_tools info --in clip.wav --json
python -m wav_tools stats --in clip.wav --json
python -m wav_tools tone --freq 440 --duration 1.0 --rate 16000 --out a440.wav
python -m wav_tools trim --in clip.wav --out cut.wav --start 0.5 --end 2.0
python -m wav_tools resample --in clip.wav --out clip16k.wav --rate 16000
```

```python
from wav_tools import read_wav, write_wav, resample, trim, tone, peak, rms

info = read_wav("clip.wav")          # dict with sample_rate, channels, sample_width, samples...
write_wav("out.wav", info["samples"], 16000, channels=1, sample_width=2)
clipped = trim(info["samples"], info["channels"], info["sample_rate"], start_s=0.5, end_s=2.0)
smaller = resample(clipped, info["channels"], info["sample_rate"], 16000)
```

## Data model

- Samples are flat interleaved `float` values in `[-1.0, 1.0]` (frames are
  `samples[i*channels : (i+1)*channels]`).
- 8-bit WAV is unsigned (offset 128); 16/24/32-bit are signed little-endian.
- Scale factors: 128, 32768, 8388608, 2147483648 for decode; write clips to
  `[0, 255]` / `[-32767, 32767]` / etc.

## Functions

- `read_wav(path)` → metadata + samples (`WavError` on non-PCM/corrupt files)
- `write_wav(path, samples, rate, channels=1, sample_width=2)`
- `resample(samples, channels, src_rate, dst_rate)` — linear interpolation
- `trim(samples, channels, rate, start_s=0.0, end_s=None)` — frame-aligned
- `tone(freq, duration_s, rate, amplitude=0.5, channels=1)` — sine wave
- `peak(samples)`, `rms(samples)`, `dbfs(rms_value)` — `None` for silence
- CLI: `info`, `stats`, `tone`, `trim`, `resample`

## Honest scope

- PCM only: compressed WAV codecs (ADPCM, MP3-in-WAV) and IEEE-float WAV are
  rejected with `WavError`. Non-PCM files fail via the `wave` module's
  format check.
- Resampling is simple linear interpolation (no anti-aliasing filter), so it
  is fine for speech/resampling demos but not hi-fi.
- No streaming: whole files are loaded into Python lists (memory ≈ 8× file
  size in float objects; fine for short clips).
- Writing 24-bit packs bytes manually; endianness is forced little-endian as
  the WAV spec requires.

## Tests

```bash
python -m unittest discover -s tests -v
```

Tests verify bit-depth round-trips (8/16/24/32-bit and stereo), sine
frequency via zero crossings, RMS of full-scale/sine signals, linear
resample length and shape, trim alignment and errors, info/stats CLI JSON,
and corrupt/missing-file exit codes.

## License

MIT

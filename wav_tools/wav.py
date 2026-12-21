"""Pure-stdlib PCM WAV reading, writing and processing."""
from __future__ import annotations

import array
import math
import os
import wave

VALID_WIDTHS = (1, 2, 3, 4)


class WavError(ValueError):
    pass


def _decode(raw, width):
    """Decode interleaved PCM bytes to floats in [-1, 1]."""
    if width == 1:
        return [(b - 128) / 128.0 for b in raw]
    if width == 2:
        samples = array.array("h")
        samples.frombytes(raw[: len(raw) // 2 * 2])
        if array.array("h").itemsize != 2:
            raise WavError("platform does not have 16-bit shorts")
        sample_count = len(samples)
        return [samples[i] / 32768.0 for i in range(sample_count)]
    if width == 3:
        out = []
        for i in range(0, len(raw) - 2, 3):
            value = raw[i] | (raw[i + 1] << 8) | (raw[i + 2] << 16)
            if value & 0x800000:
                value -= 0x1000000
            out.append(value / 8388608.0)
        return out
    if width == 4:
        samples = array.array("i")
        samples.frombytes(raw[: len(raw) // 4 * 4])
        return [samples[i] / 2147483648.0 for i in range(len(samples))]
    raise WavError(f"unsupported sample width: {width} bytes")


def _encode(samples, width):
    out = bytearray()
    if width == 1:
        for s in samples:
            v = int(round(_clip(s) * 127.0 + 128.0))
            out.append(0 if v < 0 else 255 if v > 255 else v)
        return bytes(out)
    if width == 2:
        arr = array.array("h", (int(round(_clip(s) * 32767.0)) for s in samples))
        return arr.tobytes()
    if width == 3:
        for s in samples:
            v = int(round(_clip(s) * 8388607.0))
            if v < 0:
                v += 0x1000000
            out.append(v & 0xFF)
            out.append((v >> 8) & 0xFF)
            out.append((v >> 16) & 0xFF)
        return bytes(out)
    if width == 4:
        arr = array.array("i", (int(round(_clip(s) * 2147483647.0)) for s in samples))
        return arr.tobytes()
    raise WavError(f"unsupported sample width: {width} bytes")


def _clip(value):
    if value > 1.0:
        return 1.0
    if value < -1.0:
        return -1.0
    return float(value)


def parse_wav(raw_bytes, *, name=None):
    """Parse WAV bytes (via a temp file-free BytesIO using the wave module)."""
    import io

    try:
        with wave.open(io.BytesIO(raw_bytes), "rb") as reader:
            channels = reader.getnchannels()
            width = reader.getsampwidth()
            rate = reader.getframerate()
            n_frames = reader.getnframes()
            comp = reader.getcomptype()
            frames = reader.readframes(n_frames)
    except (wave.Error, EOFError) as exc:
        raise WavError(f"invalid WAV data: {exc}")
    if comp != "NONE":
        raise WavError(f"compressed WAV not supported: {comp}")
    if width not in VALID_WIDTHS:
        raise WavError(f"unsupported sample width: {width} bytes")
    if channels < 1 or rate < 1:
        raise WavError("invalid channel count or sample rate")
    samples = _decode(frames, width)
    real_frames = len(samples) // channels
    info = {
        "sample_rate": rate,
        "channels": channels,
        "sample_width": width,
        "n_frames": real_frames,
        "duration": real_frames / rate,
        "samples": samples,
    }
    if name is not None:
        info["path"] = name
    return info


def read_wav(path):
    if not os.path.isfile(path):
        raise WavError(f"file not found: {path}")
    try:
        with open(path, "rb") as fh:
            raw = fh.read()
    except OSError as exc:
        raise WavError(f"cannot read {path}: {exc}")
    info = parse_wav(raw, name=path)
    return info


def write_wav(path, samples, rate, channels=1, sample_width=2):
    if isinstance(rate, bool) or not isinstance(rate, int) or rate <= 0:
        raise WavError("sample rate must be a positive integer")
    if isinstance(channels, bool) or not isinstance(channels, int) or channels < 1:
        raise WavError("channels must be a positive integer")
    if sample_width not in VALID_WIDTHS:
        raise WavError(f"sample_width must be one of {VALID_WIDTHS}")
    values = list(samples)
    if len(values) % channels != 0:
        raise WavError(f"sample count {len(values)} is not divisible by channels {channels}")
    try:
        with wave.open(path, "wb") as writer:
            writer.setnchannels(channels)
            writer.setsampwidth(sample_width)
            writer.setframerate(rate)
            writer.writeframes(_encode(values, sample_width))
    except (OSError, wave.Error) as exc:
        raise WavError(f"cannot write WAV: {exc}")
    return path


def _split(samples, channels):
    return [list(samples[c::channels]) for c in range(channels)]


def _merge(channel_lists):
    if not channel_lists:
        return []
    n = min(len(ch) for ch in channel_lists)
    out = []
    for i in range(n):
        for ch in channel_lists:
            out.append(ch[i])
    return out


def resample(samples, channels, src_rate, dst_rate):
    if channels < 1 or src_rate <= 0 or dst_rate <= 0:
        raise WavError("invalid channels or sample rates")
    values = list(samples)
    if len(values) % channels != 0:
        raise WavError("sample count is not divisible by channels")
    if len(values) == 0:
        return []
    if src_rate == dst_rate:
        return values
    chans = _split(values, channels)
    n_frames = len(chans[0])
    out_frames = max(1, int(round(n_frames * dst_rate / src_rate)))
    out_chans = []
    for ch in chans:
        out = []
        last = n_frames - 1
        for i in range(out_frames):
            src_pos = i * src_rate / dst_rate
            if src_pos >= last:
                out.append(ch[last])
                continue
            lo = int(src_pos)
            frac = src_pos - lo
            hi = min(lo + 1, last)
            out.append(ch[lo] * (1.0 - frac) + ch[hi] * frac)
        out_chans.append(out)
    return _merge(out_chans)


def trim(samples, channels, rate, start_s=0.0, end_s=None):
    if channels < 1 or rate <= 0:
        raise WavError("invalid channels or sample rate")
    values = list(samples)
    if len(values) % channels != 0:
        raise WavError("sample count is not divisible by channels")
    if start_s < 0:
        raise WavError("start_s must be >= 0")
    n_frames = len(values) // channels
    start_frame = int(round(start_s * rate))
    end_frame = n_frames if end_s is None else int(round(end_s * rate))
    if end_s is not None and end_s < start_s:
        raise WavError("end_s must be >= start_s")
    start_frame = max(0, min(start_frame, n_frames))
    end_frame = max(0, min(end_frame, n_frames))
    if end_frame <= start_frame:
        raise WavError("trim range is empty")
    return values[start_frame * channels: end_frame * channels]


def tone(freq, duration_s, rate, amplitude=0.5, channels=1):
    if freq <= 0:
        raise WavError("freq must be positive")
    if duration_s <= 0:
        raise WavError("duration_s must be positive")
    if rate <= 0 or channels < 1:
        raise WavError("invalid rate or channels")
    if not 0.0 <= amplitude <= 1.0:
        raise WavError("amplitude must be between 0 and 1")
    n_frames = max(1, int(round(duration_s * rate)))
    out = []
    two_pi_f = 2.0 * math.pi * freq
    for i in range(n_frames):
        value = amplitude * math.sin(two_pi_f * i / rate)
        for _ in range(channels):
            out.append(value)
    return out


def peak(samples):
    best = 0.0
    for s in samples:
        a = abs(s)
        if a > best:
            best = a
    return best


def rms(samples):
    values = list(samples)
    if not values:
        return 0.0
    return math.sqrt(sum(s * s for s in values) / len(values))


def dbfs(rms_value):
    """dBFS from an RMS in [0, 1]; None for silence (rms <= 0)."""
    if rms_value <= 0:
        return None
    return 20.0 * math.log10(rms_value)


def describe(info):
    """Metadata + stats summary from a read_wav dict."""
    samples = info["samples"]
    r = rms(samples)
    return {
        "path": info.get("path"),
        "sample_rate": info["sample_rate"],
        "channels": info["channels"],
        "sample_width": info["sample_width"],
        "n_frames": info["n_frames"],
        "duration": round(info["duration"], 6),
        "peak": round(peak(samples), 6),
        "rms": round(r, 6),
        "dbfs": round(dbfs(r), 3) if dbfs(r) is not None else None,
    }

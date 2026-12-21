"""Zero-dependency PCM WAV toolkit (stdlib only)."""
from .wav import (  # noqa: F401
    WavError,
    dbfs,
    parse_wav,
    peak,
    read_wav,
    resample,
    rms,
    tone,
    trim,
    write_wav,
)

__version__ = "1.0.0"

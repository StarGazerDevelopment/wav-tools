"""CLI for wav-tools (stdlib only)."""
from __future__ import annotations

import argparse
import json
import sys

from wav_tools.wav import WavError, describe, read_wav, resample, tone, trim, write_wav


def build_parser():
    parser = argparse.ArgumentParser(prog="wav-tools", description="PCM WAV info, stats, tone, trim and resample (stdlib only).")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("info")
    p.add_argument("--in", dest="input", required=True)
    p.add_argument("--json", action="store_true")

    p = sub.add_parser("stats")
    p.add_argument("--in", dest="input", required=True)
    p.add_argument("--json", action="store_true")

    p = sub.add_parser("tone")
    p.add_argument("--freq", type=float, default=440.0)
    p.add_argument("--duration", type=float, default=1.0)
    p.add_argument("--rate", type=int, default=16000)
    p.add_argument("--amplitude", type=float, default=0.5)
    p.add_argument("--channels", type=int, default=1)
    p.add_argument("--width", type=int, default=2)
    p.add_argument("--out", required=True)

    p = sub.add_parser("trim")
    p.add_argument("--in", dest="input", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--start", type=float, default=0.0)
    p.add_argument("--end", type=float, default=None)

    p = sub.add_parser("resample")
    p.add_argument("--in", dest="input", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--rate", type=int, required=True)
    return parser


def _print_info(info, as_json):
    summary = describe(info)
    if as_json:
        print(json.dumps(summary, indent=2))
    else:
        print(f"sample_rate: {summary['sample_rate']}")
        print(f"channels: {summary['channels']}")
        print(f"sample_width: {summary['sample_width']} bytes")
        print(f"frames: {summary['n_frames']} ({summary['duration']}s)")
        print(f"peak: {summary['peak']}  rms: {summary['rms']}  dBFS: {summary['dbfs']}")


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        if args.command in ("info", "stats"):
            info = read_wav(args.input)
            _print_info(info, args.json)
            return 0
        if args.command == "tone":
            samples = tone(args.freq, args.duration, args.rate, amplitude=args.amplitude, channels=args.channels)
            write_wav(args.out, samples, args.rate, channels=args.channels, sample_width=args.width)
            frames = len(samples) // args.channels
            print(f"wrote {frames} frames ({frames / args.rate:.3f}s) -> {args.out}")
            return 0
        if args.command == "trim":
            info = read_wav(args.input)
            cut = trim(info["samples"], info["channels"], info["sample_rate"], args.start, args.end)
            write_wav(args.out, cut, info["sample_rate"], channels=info["channels"], sample_width=info["sample_width"])
            frames = len(cut) // info["channels"]
            print(f"wrote {frames} frames ({frames / info['sample_rate']:.3f}s) -> {args.out}")
            return 0
        if args.command == "resample":
            info = read_wav(args.input)
            out = resample(info["samples"], info["channels"], info["sample_rate"], args.rate)
            write_wav(args.out, out, args.rate, channels=info["channels"], sample_width=info["sample_width"])
            frames = len(out) // info["channels"]
            print(f"wrote {frames} frames at {args.rate} Hz -> {args.out}")
            return 0
    except (OSError, WavError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 1


if __name__ == "__main__":
    sys.exit(main())

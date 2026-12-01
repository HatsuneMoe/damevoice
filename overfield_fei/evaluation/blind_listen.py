"""Build an original-first blind listening reel and a separate answer key."""

import argparse
import json
import random
import subprocess
import wave
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument(
        "--take", nargs=2, action="append", required=True, metavar=("LABEL", "AUDIO")
    )
    parser.add_argument("--output", required=True, type=Path, help="New output WAV")
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()
    if args.output.suffix.lower() != ".wav" or len(args.take) < 2:
        parser.error("Choose a WAV output and at least two takes")
    key = args.output.with_suffix(".key.json")
    if args.output.exists() or key.exists():
        parser.error("Choose a new output filename")
    import numpy as np

    random.Random(args.seed).shuffle(args.take)
    rate = 24000
    clips, answers = [], []
    offset = 0
    for i, (label, source) in enumerate([("原声", args.original), *args.take]):
        pcm = subprocess.check_output(
            [
                "ffmpeg",
                "-v",
                "error",
                "-i",
                str(source),
                "-vn",
                "-ac",
                "1",
                "-ar",
                str(rate),
                "-f",
                "f32le",
                "pipe:1",
            ]
        )
        y = np.frombuffer(pcm, dtype="<f4")
        active = y[np.abs(y) > 0.015]
        if not active.size or not np.isfinite(y).all():
            raise ValueError(f"No usable audio: {source}")
        gain = min(0.13 / np.sqrt(np.mean(active**2)), 0.94 / np.max(np.abs(y)))
        take = "原声" if i == 0 else str(i)
        answers.append(
            {"take": take, "label": label, "start_s": round(offset / rate, 3)}
        )
        clips.extend([y * gain, np.zeros(rate // 2, dtype=np.float32)])
        offset += y.size + rate // 2
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(args.output), "wb") as f:
        f.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        f.writeframes(
            (np.concatenate(clips[:-1]) * 32767).round().astype("<i2").tobytes()
        )
    key.write_text(
        json.dumps(answers, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(args.output, key)


if __name__ == "__main__":
    main()

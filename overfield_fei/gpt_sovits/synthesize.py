"""Generate one WAV per line of Chinese text with a fixed reference and seed."""

import argparse
import math
import os
import sys
import tempfile
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("repo", "gpt", "sovits", "reference", "texts", "output"):
        p.add_argument(name, type=Path)
    p.add_argument(
        "--prompt", required=True, help="Exact transcript of reference audio"
    )
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--device", choices=("cpu", "cuda", "auto"), default="auto")
    a = p.parse_args()
    repo, gpt, sovits, ref, texts, output = (
        v.resolve() for v in (a.repo, a.gpt, a.sovits, a.reference, a.texts, a.output)
    )
    lines = [
        s.strip()
        for s in texts.read_text(encoding="utf-8-sig").splitlines()
        if s.strip()
    ]
    if not lines or not a.prompt.strip():
        p.error("Supply reference transcript and at least one target line")
    if output.is_dir() and any(output.glob("*.wav")):
        p.error("Choose a directory without existing WAV files")
    import numpy as np
    import soundfile as sf
    import torch
    import yaml
    from scipy.signal import resample_poly

    os.chdir(repo)
    sys.path[:0] = [str(repo), str(repo / "GPT_SoVITS")]
    os.environ["version"] = "v2Pro"
    from GPT_SoVITS.TTS_infer_pack.TTS import TTS, TTS_Config

    device = (
        ("cuda" if torch.cuda.is_available() else "cpu")
        if a.device == "auto"
        else a.device
    )
    cfg = yaml.safe_load((repo / "GPT_SoVITS/configs/tts_infer.yaml").read_text())[
        "v2Pro"
    ]
    cfg.update(
        device=device,
        is_half=device == "cuda",
        t2s_weights_path=str(gpt),
        vits_weights_path=str(sovits),
    )
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "tts.yaml"
        path.write_text(yaml.safe_dump({"custom": cfg}))
        pipe = TTS(TTS_Config(str(path)))
        for i, text in enumerate(lines, 1):
            rate, y = next(
                pipe.run(
                    {
                        "text": text,
                        "text_lang": "all_zh",
                        "ref_audio_path": str(ref),
                        "prompt_text": a.prompt,
                        "prompt_lang": "all_zh",
                        "text_split_method": "cut0",
                        "seed": a.seed,
                        "top_k": 5,
                        "top_p": 1.0,
                        "temperature": 1.0,
                        "speed_factor": 1.0,
                        "batch_size": 1,
                        "parallel_infer": False,
                    }
                )
            )
            if y.dtype == np.int16:
                y = y.astype("float32") / 32768
            if (
                y.ndim != 1
                or not y.size
                or not np.isfinite(y).all()
                or np.abs(y).max() < 1e-6
            ):
                raise ValueError(f"Invalid generated waveform for line {i}")
            divisor = math.gcd(rate, 24000)
            wav = output / f"{i:03d}.wav"
            sf.write(
                wav,
                resample_poly(y, 24000 // divisor, rate // divisor),
                24000,
                subtype="PCM_16",
            )
            print(wav, flush=True)


if __name__ == "__main__":
    main()

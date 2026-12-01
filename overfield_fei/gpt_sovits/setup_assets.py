"""Fetch the upstream v2Pro pretrained assets into an existing GPT-SoVITS checkout."""

import argparse
import subprocess
import tempfile
import zipfile
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    args = parser.parse_args()
    root = args.repo.resolve() / "GPT_SoVITS"
    if not (root / "configs/s2v2Pro.json").is_file():
        parser.error("Expected a GPT-SoVITS checkout with v2Pro support")
    from huggingface_hub import snapshot_download

    snapshot_download(
        "lj1995/GPT-SoVITS",
        revision="8f8857563c040d542de108a2c18b0425abd6c9c5",
        local_dir=root / "pretrained_models",
        allow_patterns=[
            "s1v3.ckpt",
            "v2Pro/s2Gv2Pro.pth",
            "v2Pro/s2Dv2Pro.pth",
            "sv/pretrained_eres2netv2w24s4ep4.ckpt",
            "fast_langdetect/*.bin",
            *[
                f"{folder}/*.{ext}"
                for folder in ("chinese-roberta-wwm-ext-large", "chinese-hubert-base")
                for ext in ("json", "bin", "safetensors", "txt")
            ],
        ],
        ignore_patterns=["*/onnx/*"],
    )
    text = root / "text"
    if not (text / "G2PWModel/g2pW.onnx").is_file():
        with tempfile.TemporaryDirectory(dir=text) as tmp:
            path = Path(tmp) / "g2pw.zip"
            subprocess.run(
                [
                    "curl",
                    "-fLsS",
                    "--retry",
                    "3",
                    "-o",
                    str(path),
                    "https://huggingface.co/XXXXRT/GPT-SoVITS-Pretrained/resolve/main/G2PWModel.zip",
                ],
                check=True,
            )
            with zipfile.ZipFile(path) as archive:
                for member in archive.namelist():
                    if not member.startswith("G2PWModel/"):
                        continue
                    if not (text / member).resolve().is_relative_to(text / "G2PWModel"):
                        raise ValueError(f"Unexpected G2PW member: {member}")
                    archive.extract(member, text)
            if not (text / "G2PWModel/g2pW.onnx").is_file():
                raise FileNotFoundError("G2PW archive is missing g2pW.onnx")


if __name__ == "__main__":
    main()

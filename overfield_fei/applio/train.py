"""Train the 40 kHz Fei model with the pinned Applio checkout."""

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path, help="Prepared Applio checkout")
    parser.add_argument("audio", type=Path, help="Directory of selected training clips")
    parser.add_argument("--name", default="fei_overfield_v1")
    parser.add_argument(
        "--export", type=Path, help="Copy the three selected inference weights here"
    )
    args = parser.parse_args()
    export = args.export.resolve() if args.export else None
    repo, audio = args.repo.resolve(), args.audio.resolve()
    exp = repo / "logs" / args.name
    if exp.exists():
        parser.error(f"Choose a fresh experiment name: {exp}")
    if not audio.is_dir() or not any(audio.iterdir()):
        parser.error(f"Missing training clips: {audio}")
    if not args.name or Path(args.name).name != args.name or args.name in {".", ".."}:
        parser.error("Use a single directory name for the experiment")
    os.chdir(repo)
    sys.path.insert(0, str(repo))
    os.environ["APPLIO_LOGS_DIR"] = str(exp.parent)

    import torch
    from rvc.lib.user_config import config_path, load_config

    if not torch.cuda.is_available():
        parser.error(
            "Feature extraction and training require a CUDA runtime for this recipe"
        )
    exp.mkdir(parents=True)
    preferences = load_config()
    preferences["precision"] = "bf16" if torch.cuda.is_bf16_supported() else "fp16"
    path = config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(preferences))

    def run(script, *values):
        subprocess.run([sys.executable, "-u", script, *map(str, values)], check=True)

    run(
        "rvc/train/preprocess/preprocess.py",
        exp,
        audio,
        40000,
        2,
        "Automatic",
        False,
        3.0,
        0.3,
        "none",
    )
    run(
        "rvc/train/extract/extract.py",
        exp,
        "rmvpe",
        2,
        0,
        40000,
        "contentvec",
        "None",
        0,
    )
    from rvc.train.data_utils import (
        DistributedBucketSampler,
        TextAudioLoaderMultiNSFsid,
    )
    from rvc.train.utils import HParams

    config = HParams(**json.loads((exp / "config.json").read_text()))
    config.data.training_files = str(exp / "filelist.txt")
    dataset = TextAudioLoaderMultiNSFsid(config.data)
    batch = 8
    sampler = DistributedBucketSampler(
        dataset,
        batch,
        [50, *range(100, 901, 100)],
        num_replicas=1,
        rank=0,
        shuffle=True,
    )
    steps = len(sampler)
    if not steps:
        raise ValueError("No usable training batches")
    first = max(1, round(10000 / steps))
    last = math.ceil(30000 / steps)
    targets = [first, 2 * first, last]
    plan = {
        "steps_per_epoch": steps,
        "epochs": targets,
        "steps": [steps * e for e in targets],
    }
    (exp / "training_plan.json").write_text(json.dumps(plan, indent=2))
    print(plan, flush=True)
    pretrained = repo / "rvc/models/pretraineds/hifi-gan"
    run(
        "rvc/train/train.py",
        args.name,
        first,
        last,
        pretrained / "f0G40k.pth",
        pretrained / "f0D40k.pth",
        0,
        batch,
        40000,
        True,
        True,
        False,
        False,
        "HiFi-GAN",
        False,
    )
    for epoch in targets:
        weight = exp / f"{args.name}_{epoch}e_{epoch * steps}s.pth"
        if not weight.is_file():
            raise FileNotFoundError(weight)
        if export:
            export.mkdir(parents=True, exist_ok=True)
            tmp = export / (weight.name + ".part")
            shutil.copyfile(weight, tmp)
            tmp.replace(export / weight.name)


if __name__ == "__main__":
    main()

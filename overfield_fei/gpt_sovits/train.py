"""Run the original S2/GPT training stages or their Fei continuation experiments."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["s2", "s2-e19", "gpt", "gpt-e20"])
    for arg in ("repo", "work", "output"):
        p.add_argument(arg, type=Path)
    p.add_argument(
        "--parent", type=Path, help="GPT epoch-15 inference checkpoint for gpt-e20"
    )
    a = p.parse_args()
    repo, work, out = (v.resolve() for v in (a.repo, a.work, a.output))
    parent = a.parent.resolve() if a.parent else None
    if not (work / "6-name2semantic.tsv").is_file():
        p.error("Run prepare.py first")
    import torch
    import yaml

    gsv = repo / "GPT_SoVITS"
    models = gsv / "pretrained_models"
    out.mkdir(parents=True, exist_ok=True)
    env = dict(
        os.environ,
        version="v2Pro",
        _CUDA_VISIBLE_DEVICES="0",
        CUDA_VISIBLE_DEVICES="0",
        PYTHONPATH=os.pathsep.join(map(str, (repo, gsv))),
        USE_TF="0",
        USE_FLAX="0",
    )
    if a.stage.startswith("s2"):
        d = work / "logs_s2_v2Pro"
        d.mkdir(exist_ok=True)
        extending = a.stage == "s2-e19"
        if extending:
            for prefix in ("G", "D"):
                files = list(d.glob(f"{prefix}_*.pth"))
                if len(files) != 1:
                    p.error(
                        f"Supply exactly one epoch-8 {prefix} training checkpoint in {d}"
                    )
                state = torch.load(
                    files[0], map_location="cpu", weights_only=False, mmap=True
                )
                if state["iteration"] != 8 or not state["optimizer"]["state"]:
                    p.error(f"Invalid epoch-8 checkpoint: {files[0]}")
                del state
        elif any(d.glob("*.pth")):
            p.error("Use fresh S2 logs for the initial eight epochs")
        cfg = json.loads((gsv / "configs/s2v2Pro.json").read_text())
        cfg["train"].update(
            batch_size=8,
            epochs=19 if extending else 8,
            gpu_numbers="0",
            pretrained_s2G=str(models / "v2Pro/s2Gv2Pro.pth"),
            pretrained_s2D=str(models / "v2Pro/s2Dv2Pro.pth"),
            if_save_latest=True,
            if_save_every_weights=True,
            save_every_epoch=1,
            log_interval=25,
            grad_ckpt=False,
            lora_rank=32,
        )
        cfg["model"]["version"] = "v2Pro"
        cfg["data"]["exp_dir"] = str(work)
        cfg.update(
            s2_ckpt_dir=str(work),
            save_weight_dir=str(out),
            name="fei_zh_v2Pro",
            version="v2Pro",
        )
        config = work / "s2.json"
        config.write_text(json.dumps(cfg))
        trainer = gsv / "s2_train.py"
        if extending:
            # Upstream silently falls back to pretrained weights on a resume failure.
            marker = '    print("start training from epoch %s" % epoch_str)'
            source = trainer.read_text()
            if source.count(marker) != 1:
                raise RuntimeError("Expected pinned upstream S2 trainer")
            guard = (
                '    if epoch_str != 9: raise RuntimeError("Epoch-8 restore failed")\n'
            )
            with tempfile.TemporaryDirectory() as tmp:
                checked = Path(tmp) / "s2_checked.py"
                checked.write_text(source.replace(marker, guard + marker))
                subprocess.run(
                    [sys.executable, str(checked), "--config", str(config)],
                    cwd=repo,
                    env=env,
                    check=True,
                )
        else:
            subprocess.run(
                [sys.executable, str(trainer), "--config", str(config)],
                cwd=repo,
                env=env,
                check=True,
            )
        return

    extending = a.stage == "gpt-e20"
    if extending and not parent:
        p.error("gpt-e20 requires --parent")
    if extending:
        state = torch.load(parent, map_location="cpu", weights_only=False, mmap=True)
        if state.get("info") != "GPT-e15" or not state.get("weight"):
            p.error("Expected the exported GPT-e15 inference weights")
        cfg = state["config"]
        del state
    else:
        cfg = yaml.safe_load((gsv / "configs/s1longer-v2.yaml").read_text())
    logs = work / ("logs_gpt_from15" if extending else "logs_s1_v2Pro")
    if any((logs / "ckpt").glob("*.ckpt")):
        p.error(f"Stage already has training checkpoints in {logs}")
    name = "fei_gpt_from15" if extending else "fei_zh_v2Pro"
    cfg["train"].update(
        batch_size=8,
        epochs=5 if extending else 15,
        save_every_n_epoch=5,
        if_save_every_weights=True,
        if_save_latest=True,
        if_dpo=False,
        half_weights_save_dir=str(out),
        exp_name=name,
    )
    cfg["data"]["num_workers"] = 2
    cfg.update(
        pretrained_s1=str(parent if extending else models / "s1v3.ckpt"),
        train_semantic_path=str(work / "6-name2semantic.tsv"),
        train_phoneme_path=str(work / "2-name2text.txt"),
        output_dir=str(logs),
    )
    trainer = gsv / "s1_train.py"
    if extending:
        cfg["continuation"] = {
            "parent_epoch": 15,
            "parent_updates": 570,
            "sampler_epoch_offset": 15,
        }
        trainer = Path(__file__).with_name("warm_start.py").resolve()
    config = work / f"{a.stage}.yaml"
    config.write_text(yaml.safe_dump(cfg))
    subprocess.run(
        [sys.executable, str(trainer), "--config_file", str(config)],
        cwd=repo,
        env=env,
        check=True,
    )
    if extending:
        full = max((logs / "ckpt").glob("*.ckpt"), key=lambda path: path.stat().st_size)
        training = torch.load(full, map_location="cpu", weights_only=False, mmap=True)
        if (
            training["epoch"] != 4
            or training["global_step"] != 190
            or not training["optimizer_states"][0]["state"]
        ):
            raise ValueError(
                "Expected five Fei continuation epochs and 190 additional updates"
            )
        del training
        state = torch.load(
            out / f"{name}-e5.ckpt", map_location="cpu", weights_only=False, mmap=True
        )
        state["info"] = "GPT-e20"
        state["lineage"] = {
            "parent_epoch": 15,
            "new_epochs": 5,
            "optimizer": "reinitialized",
        }
        path = out / "fei_zh_v2Pro-e20.ckpt"
        torch.save(state, path.with_suffix(".tmp"))
        path.with_suffix(".tmp").replace(path)


if __name__ == "__main__":
    main()

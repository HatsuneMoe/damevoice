"""Prepare text, speaker and semantic features from a local archive and manifest."""

import argparse
import io
import os
import subprocess
import sys
import zipfile
from pathlib import Path, PurePosixPath


def read_manifest(path):
    rows = []
    names = set()
    for number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        fields = line.split("|")
        if len(fields) != 4:
            raise ValueError(f"Expected four fields on line {number}")
        key, speaker, language, text = fields
        name = PurePosixPath(key)
        if (
            language.lower() != "zh"
            or not name.name
            or name.is_absolute()
            or ".." in name.parts
            or not all((speaker, language, text.strip()))
        ):
            raise ValueError(f"Invalid manifest line {number}")
        wav = name.stem + ".wav"
        if wav in names:
            raise ValueError(f"Duplicate output name: {wav}")
        rows.append((key, wav, speaker, language, text))
        names.add(wav)
    if not rows:
        raise ValueError("Empty manifest")
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("repo", "archive", "manifest", "work"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    repo, work = args.repo.resolve(), args.work.resolve()
    rows = read_manifest(args.manifest)
    if work.exists() and any(work.iterdir()):
        p.error("Use an empty feature directory")
    import soundfile as sf

    work.mkdir(exist_ok=True, parents=True)
    audio = work / "audio"
    audio.mkdir()
    lines = []
    with zipfile.ZipFile(args.archive) as archive:
        for key, wav, speaker, language, text in rows:
            samples, rate = sf.read(io.BytesIO(archive.read(key)), dtype="float32")
            dest = audio / wav
            sf.write(dest, samples, rate, subtype="PCM_24")
            lines.append(f"{dest}|{speaker}|{language}|{text}")
    manifest = work / "train.list"
    manifest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    gsv = repo / "GPT_SoVITS"
    models = gsv / "pretrained_models"
    env = dict(
        os.environ,
        version="v2Pro",
        inp_text=str(manifest),
        inp_wav_dir=str(audio),
        exp_name="fei_zh_v2Pro",
        opt_dir=str(work),
        i_part="0",
        all_parts="1",
        _CUDA_VISIBLE_DEVICES="0",
        CUDA_VISIBLE_DEVICES="0",
        is_half="True",
        bert_pretrained_dir=str(models / "chinese-roberta-wwm-ext-large"),
        cnhubert_base_dir=str(models / "chinese-hubert-base"),
        sv_path=str(models / "sv/pretrained_eres2netv2w24s4ep4.ckpt"),
        pretrained_s2G=str(models / "v2Pro/s2Gv2Pro.pth"),
        hz="25hz",
        s2config_path=str(gsv / "configs/s2v2Pro.json"),
        PYTHONPATH=os.pathsep.join(map(str, (repo, gsv))),
    )
    for script in (
        "1-get-text.py",
        "2-get-hubert-wav32k.py",
        "2-get-sv.py",
        "3-get-semantic.py",
    ):
        subprocess.run(
            [sys.executable, str(gsv / "prepare_datasets" / script)],
            cwd=repo,
            env=env,
            check=True,
        )
    expected = {r[1] for r in rows}
    for folder, suffix in (
        ("3-bert", ".pt"),
        ("4-cnhubert", ".pt"),
        ("5-wav32k", ""),
        ("7-sv_cn", ".pt"),
    ):
        actual = {f.name.removesuffix(suffix) for f in (work / folder).iterdir()}
        if not expected <= actual:
            raise ValueError(f"{folder}: missing {len(expected - actual)} features")
    for stem, ext, header in (
        ("2-name2text", "txt", ""),
        ("6-name2semantic", "tsv", "item_name\tsemantic_audio\n"),
    ):
        data = (work / f"{stem}-0.{ext}").read_text().splitlines()
        if {line.split("\t", 1)[0] for line in data} != expected or len(data) != len(
            rows
        ):
            raise ValueError(f"{stem}: feature IDs do not match manifest")
        (work / f"{stem}.{ext}").write_text(header + "\n".join(data) + "\n")
    print(f"Prepared {len(rows)} clips in {work}")


if __name__ == "__main__":
    main()

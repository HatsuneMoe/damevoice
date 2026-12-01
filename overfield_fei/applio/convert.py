"""Convert the vocal in a song with Applio and write a stereo 320 kbps MP3."""

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path


def separate(audio, rate):
    import numpy as np
    import soxr
    import torch
    from demucs.apply import apply_model
    from demucs.pretrained import get_model

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = get_model("htdemucs").to(device).eval()
    stereo = soxr.resample(audio, rate, model.samplerate)
    mix = torch.from_numpy(stereo.T.copy())
    reference = mix.mean(0)
    mean, std = reference.mean(), reference.std()
    if not std.isfinite() or std < 1e-8:
        raise ValueError("Cannot separate a silent input")
    with torch.inference_mode():
        stems = apply_model(
            model,
            ((mix - mean) / std)[None],
            device=device,
            shifts=0,
            overlap=0.25,
            split=True,
            progress=True,
        )
        vocal = (stems[0, model.sources.index("vocals")] * std + mean).cpu().numpy().T
    vocal = soxr.resample(vocal, model.samplerate, rate)
    vocal = np.pad(vocal, ((0, max(0, len(audio) - len(vocal))), (0, 0)))[: len(audio)]
    backing = audio - vocal
    if np.mean(backing**2) < 10 ** (-22 / 10) * np.mean(vocal**2):
        return audio.mean(1), np.zeros_like(audio)
    return vocal.mean(1), backing


def remix(voice, backing, converted, rate):
    import numpy as np

    if (
        abs(len(converted) - len(voice)) > rate * 0.4
        or not np.isfinite(converted).all()
    ):
        raise ValueError("Converted vocal duration or samples are invalid")
    converted = np.pad(converted, (0, max(0, len(voice) - len(converted))))[
        : len(voice)
    ]
    block = rate // 50
    frames = np.pad(voice, (0, -len(voice) % block)).reshape(-1, block)
    active = np.repeat((frames**2).mean(1) > 0.015**2, block)[: len(voice)]
    if not active.any() or (converted[active] ** 2).mean() < 1e-10:
        raise ValueError("Insufficient active vocal for level matching")
    gain = np.sqrt((voice[active] ** 2).mean() / (converted[active] ** 2).mean())
    mix = backing + converted[:, None] * gain
    return mix * min(1, 10 ** (-1 / 20) / max(1e-10, np.abs(mix).max()))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("repo", "model", "source", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--pitch", type=int, default=0, help="Semitones")
    p.add_argument(
        "--dry", action="store_true", help="Input already contains only the voice"
    )
    a = p.parse_args()
    repo, model, source, output = (
        path.resolve() for path in (a.repo, a.model, a.source, a.output)
    )
    if output.suffix.lower() != ".mp3" or output == source:
        p.error("Choose a separate output .mp3")
    import numpy as np
    import soundfile as sf
    import soxr

    os.chdir(repo)
    sys.path.insert(0, str(repo))
    from rvc.infer.infer import VoiceConverter

    output.parent.mkdir(parents=True, exist_ok=True)
    # Encode beside the output so the final rename works across mounted filesystems.
    with (
        tempfile.TemporaryDirectory() as scratch,
        tempfile.TemporaryDirectory(dir=output.parent) as export,
    ):
        work = Path(scratch)
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-i",
                str(source),
                "-vn",
                "-ar",
                "48000",
                "-ac",
                "2",
                "-c:a",
                "pcm_f32le",
                str(work / "source.wav"),
            ],
            check=True,
        )
        audio, rate = sf.read(work / "source.wav", dtype="float32", always_2d=True)
        voice, backing = (
            (audio.mean(1), np.zeros_like(audio)) if a.dry else separate(audio, rate)
        )
        sf.write(work / "voice.wav", voice, rate, subtype="FLOAT")
        VoiceConverter().convert_audio(
            str(work / "voice.wav"),
            str(work / "converted.wav"),
            str(model),
            "",
            pitch=a.pitch,
            index_rate=0,
            volume_envelope=1.0,
            protect=0.33,
            embedder_model="contentvec",
            f0_method="rmvpe",
            inference_engine="torch",
        )
        converted, sr = sf.read(work / "converted.wav", dtype="float32", always_2d=True)
        mix = remix(voice, backing, soxr.resample(converted.mean(1), sr, rate), rate)
        sf.write(work / "mix.wav", mix, rate, subtype="PCM_24")
        mp3 = Path(export) / "result.mp3"
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-i",
                str(work / "mix.wav"),
                "-c:a",
                "libmp3lame",
                "-b:a",
                "320k",
                str(mp3),
            ],
            check=True,
        )
        mp3.replace(output)
    print(output)


if __name__ == "__main__":
    main()

"""Download the official Applio weights needed for the 40 kHz Fei recipe."""

import argparse
import os
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    args = parser.parse_args()
    repo = args.repo.resolve()
    os.chdir(repo)
    sys.path.insert(0, str(repo))
    from rvc.lib.tools.prerequisites_download import folder_mapping_list, url_base

    groups = {
        "pretrained_v2/": ["f0G40k.pth", "f0D40k.pth"],
        "embedders/contentvec/": ["config.json", "pytorch_model.bin"],
        "predictors/": ["rmvpe.pt"],
    }
    for directory, names in groups.items():
        for name in names:
            dest = repo / folder_mapping_list[directory] / name
            if dest.is_file() and dest.stat().st_size > (
                100 if name.endswith(".json") else 2000000
            ):
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            part = dest.with_suffix(dest.suffix + ".part")
            subprocess.run(
                [
                    "curl",
                    "-fLsS",
                    "--retry",
                    "4",
                    "--output",
                    str(part),
                    f"{url_base}/{directory}{name}",
                ],
                check=True,
            )
            part.replace(dest)


if __name__ == "__main__":
    main()

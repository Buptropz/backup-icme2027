"""Download a verified subset of the public CLIPBench-Blending feature release."""

import concurrent.futures as cf
import hashlib
import json
import subprocess
import time
from pathlib import Path

HOME = Path(__file__).resolve().parents[1]
CACHE = HOME / "cache"
REV = "699f3ba7039321aaa7e463b89cef9e6adbd776e2"
URL = (
    "https://huggingface.co/datasets/Liangzhi-Li/clipbench-blending/resolve/"
    + REV
    + "/"
)
DATASETS = [
    "dtd",
    "eurosat",
    "flowers",
    "pets",
    "aircraft",
    "caltech101",
    "cars",
    "food101",
]
MODELS = ["ViT-B-16", "ViT-L-14", "SigLIP2-B-16", "DINOv2-B-14"]


def fetch(row):
    name = row["group"] + "/" + row["file"]
    path = CACHE / name
    path.parent.mkdir(exist_ok=True, parents=True)

    def valid(p):
        if not p.exists() or p.stat().st_size != row["size"]:
            return False
        if row["sha256"]:
            with p.open("rb") as f:
                sha = hashlib.sha256()
                for block in iter(lambda: f.read(2**20), b""):
                    sha.update(block)
                return sha.hexdigest() == row["sha256"]
        b = p.read_bytes()
        return hashlib.sha1(b"blob %d\0" % len(b) + b).hexdigest() == row["git_oid"]

    if valid(path):
        return
    temp = path.with_suffix(path.suffix + ".part")
    for attempt in range(4):
        code = subprocess.call(
            [
                "curl",
                "-sfSL",
                "--connect-timeout",
                "16",
                "--max-time",
                "300",
                URL + name,
                "-o",
                str(temp),
            ]
        )
        if code == 0 and valid(temp):
            temp.replace(path)
            print("verified", name, flush=True)
            return
        time.sleep(2**attempt)
    raise RuntimeError(name)


def main():
    CACHE.mkdir(exist_ok=True)
    path = CACHE / "manifest.json"
    if not path.is_file():
        subprocess.run(
            [
                "curl",
                "-fsSL",
                "--retry",
                "3",
                URL + "release/MANIFEST.json",
                "-o",
                str(path),
            ],
            check=True,
        )
    entries = json.loads(path.read_text())["entries"]
    for group, models in [("feats", MODELS), ("feats_coop", ["ViT-B-16"])]:
        rows = [
            r
            for r in entries
            if r["group"] == group
            and r["file"].split("__")[0] in DATASETS
            and (
                ".feat.npy" not in r["file"]
                or any("__" + m + ".feat.npy" in r["file"] for m in models)
            )
        ]
        rows.sort(
            key=lambda r: (
                r["file"].endswith(".feat.npy") and "__ViT-B-16." not in r["file"],
                DATASETS.index(r["file"].split("__")[0]),
            )
        )
        print(group, len(rows), sum(r["size"] for r in rows), flush=True)
        with cf.ThreadPoolExecutor(max_workers=6) as ex:
            list(ex.map(fetch, rows))


if __name__ == "__main__":
    main()

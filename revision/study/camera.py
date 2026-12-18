"""Prepare an ordered, location-disjoint archive from Caltech Camera Traps.

This script uses image-level annotations and the full-dataset location split.
No bounding boxes, labels at evaluation time or model scores inform sampling.
"""

import hashlib
import json
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from zipfile import ZipFile

from fetch import CACHE, HOME

BASE = "https://storage.googleapis.com/public-datasets-lila/"
ROOT = CACHE / "stream"
PHOTOS = ROOT / "cct"
LOCATION = "caltechcameratraps/"
META = {
    "cct.zip": (
        LOCATION + "labels/caltech_camera_traps.json.zip",
        "976bd9bc9380df7a03018ac70b5340bd2ff81d79a99271058f026a539450d1d6",
    ),
    "split.json": (
        LOCATION + "CaltechCameraTrapsSplits_v0.json",
        "4deddfc58791124b37db375d45eeccb52d980b40cdd1dbac4881d0aae7ef34b4",
    ),
}
YEARS = range(2011, 2015)
LOCAL = threading.local()


def hashed(b):
    return hashlib.sha256(b).hexdigest()


def retrieve(name, dest, expected=None):
    import requests

    if not hasattr(LOCAL, "session"):
        LOCAL.session = requests.Session()
    for trial in range(5):
        try:
            if dest.is_file():
                b = dest.read_bytes()
            else:
                r = LOCAL.session.get(BASE + name, timeout=(15, 60))
                r.raise_for_status()
                b = r.content
            digest = hashed(b)
            if expected and digest != expected:
                raise ValueError("Hash mismatch for " + dest.name)
            if dest.suffix == ".jpg" and not b.startswith(b"\xff\xd8"):
                raise ValueError("Expected JPEG " + dest.name)
            if not dest.is_file():
                tmp = dest.with_suffix(".part")
                tmp.write_bytes(b)
                tmp.replace(dest)
            return digest
        except requests.RequestException:
            if trial == 4:
                raise
            time.sleep(2**trial)


def rows():
    ROOT.mkdir(exist_ok=True, parents=True)
    for name, (url, sha) in META.items():
        retrieve(url, ROOT / name, sha)
    with ZipFile(ROOT / "cct.zip") as z:
        meta = json.loads(z.read("caltech_images_20210113.json"))
    split = json.loads((ROOT / "split.json").read_text())["splits"]
    train, held = set(split["train"]), set(split["val"])
    assert not train & held
    cats = {c["id"]: c["name"] for c in meta["categories"]}
    annotations = defaultdict(list)
    for a in meta["annotations"]:
        annotations[a["image_id"]].append(cats[a["category_id"]])
    first = {}
    for im in meta["images"]:
        if im["frame_num"] != 1:
            continue
        names = annotations[im["id"]]
        if len(names) != 1 or names[0] in ("empty", "car"):
            continue
        try:
            ts = datetime.strptime(im["date_captured"], "%Y-%m-%d %H:%M:%S")
        except (TypeError, ValueError):
            continue
        if ts.year not in YEARS:
            continue
        site = im["location"]
        assert site in train or site in held
        tag = "train" if site in train else "test"
        name = im["file_name"]
        assert name == im["id"] + ".jpg" and Path(name).name == name
        key = (site, ts.date(), names[0])
        row = (ts, name, tag, site, im["seq_id"])
        if key not in first or row < first[key]:
            first[key] = row
    pools = defaultdict(list)
    labels = sorted(set(c for s, d, c in first))
    for (_, day, c), (_, name, tag, site, seq) in first.items():
        pools[c, tag, day.year].append((hashed(name.encode()), name, site, seq))
    output = []
    for c in labels:
        sizes = [len(pools[c, "train", y]) for y in YEARS]
        n = sum(len(pools[c, "test", y]) for y in YEARS)
        if min(sizes) < 32 or n < 64:
            continue
        for y in YEARS:
            for tag in ("train", "test"):
                cap = 64 if tag == "train" else None
                for _, name, site, seq in sorted(pools[c, tag, y])[:cap]:
                    output.append(
                        dict(
                            label=c,
                            split=tag,
                            period=y,
                            name=name,
                            site=site,
                            sequence=seq,
                        )
                    )
    assert len({row["name"] for row in output}) == len(output)
    assert len({row["sequence"] for row in output}) == len(output)
    return output


def prepare():
    data = rows()
    PHOTOS.mkdir(exist_ok=True, parents=True)
    print(
        "camera", len(data), Counter((r["label"], r["split"]) for r in data), flush=True
    )
    known = HOME / "results" / "camera-sha256.txt"
    expected = {}
    if known.is_file():
        expected = {
            n: h for h, n in (line.split() for line in known.read_text().splitlines())
        }
        assert set(expected) == {r["name"] for r in data}

    def download(row):
        name = row["name"]
        return retrieve(
            "caltech-unzipped/cct_images/" + name, PHOTOS / name, expected.get(name)
        )

    hashes = {}
    errors = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        pending = {pool.submit(download, r): r for r in data}
        for i, f in enumerate(as_completed(pending), start=1):
            name = pending[f]["name"]
            try:
                hashes[name] = f.result()
            except Exception as e:
                errors.append(name)
                if len(errors) <= 5:
                    print(name, repr(e), flush=True)
            if i % 250 == 0:
                print(i, "of", len(data), "missing", len(errors), flush=True)
    if errors:
        raise RuntimeError(f"Missing {len(errors)} images, retry the command to resume")
    if not expected:
        known.write_text("".join(hashes[k] + "  " + k + "\n" for k in sorted(hashes)))
    (ROOT / "camera.json").write_text(json.dumps(data, indent=1))
    print(
        "CCT validated",
        len(hashes),
        "files,",
        len(set(hashes.values())),
        "unique",
        flush=True,
    )


if __name__ == "__main__":
    prepare()

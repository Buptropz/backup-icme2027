"""Download and encode the two dated archives. Run after camera.py.

Only the selection code, checksums and aggregate numbers are distributed.
No raw photos, user attributes, paths or model weights are required for summary.
"""

import argparse
import hashlib
import json
import os
import time
from collections import Counter, defaultdict
from contextlib import ExitStack
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from camera import PHOTOS, ROOT, hashed
from fetch import CACHE
from torch.nn import functional as F

CLIP = CACHE / "clip"
HF_CLEAR = "elvishelvis6/CLEAR-Continual_Learning_Benchmark"
HASH_CLEAR = "b518a845a98f1c913497ab98a19727cb65b74e65"
HF_CLIP = "openai/clip-vit-base-patch16"
HASH_CLIP = "57c216476eefef5ab752ec549e440a49ae4ae5f3"
ZIP = {
    "train": (
        "clear10-train-image-only.zip",
        "train_image_only",
        "3d00fea8c1acb052bf91806b7d8ab423b9aaa770f803afa640ab6c43cc6bc5bb",
    ),
    "test": (
        "clear10-test.zip",
        "test",
        "74c020cd8d59706527a6fa311c2f75727911c7430802cb0efe5ced5743e7e8bd",
    ),
}


def verified(repo, rev, kind, dest, name, checksum):
    from huggingface_hub import hf_hub_download

    path = dest / name
    if not path.is_file():
        hf_hub_download(repo, name, revision=rev, repo_type=kind, local_dir=dest)
    if len(checksum) == 40:
        b = path.read_bytes()
        digest = hashlib.sha1(b"blob %d\0" % len(b) + b).hexdigest()
    else:
        h = hashlib.sha256()
        with path.open("rb") as f:
            for b in iter(lambda: f.read(2**20), b""):
                h.update(b)
        digest = h.hexdigest()
    if digest != checksum:
        raise ValueError("checksum mismatch " + name)


def clear_rows():
    records = []
    owners = set()
    ids = set()
    train_ids = set()
    test_ids = set()
    times = defaultdict(list)
    for fold in ("test", "train"):
        name, prefix, sha = ZIP[fold]
        verified(HF_CLEAR, HASH_CLEAR, "dataset", ROOT, name, sha)
        with ZipFile(ROOT / name) as z:
            labels = z.read(prefix + "/class_names.txt").decode().split()
            labels = sorted(set(labels) - {"BACKGROUND"})
            assert len(labels) == 10
            for year in range(int(fold == "train"), 11):
                for label in labels:
                    meta = json.loads(
                        z.read(f"{prefix}/labeled_metadata/{year}/{label}.json")
                    )
                    ordered = sorted(
                        meta.values(), key=lambda a: hashed(str(a["ID"]).encode())
                    )
                    seen = set()
                    for a in ordered:
                        user, uid = a["USER_ID"], a["ID"]
                        if fold == "train" and (user in owners or user in seen):
                            continue
                        seen.add(user)
                        if fold == "test":
                            owners.add(user)
                            test_ids.add(uid)
                        else:
                            train_ids.add(uid)
                        assert uid not in ids
                        ids.add(uid)
                        times[year].append(int(a["DATE_UPLOADED"]))
                        records.append(
                            dict(
                                label=label,
                                split=fold,
                                period=year,
                                name=prefix + "/" + a["IMG_PATH"],
                            )
                        )
                        if fold == "train" and len(seen) == 32:
                            break
                    if fold == "train":
                        assert 20 <= len(seen) <= 32, (label, year, len(seen))
    assert len(test_ids) == 5500 and len(train_ids) == 3172
    assert not (test_ids & train_ids)
    assert all(max(times[p]) <= min(times[p + 1]) for p in range(10))
    return records


def prompt(which, c):
    if which == "camera":
        return f"a camera trap photo of a {c}."
    article = "a " if c in ("bus", "camera", "dress", "laptop", "sweater") else ""
    return f"a photo of {article}{c}."


def load_clip():
    from transformers import CLIPModel, CLIPTokenizer

    manifest = json.loads(Path(__file__).with_name("clip-hashes.json").read_text())
    for name, checksum in manifest.items():
        verified(HF_CLIP, HASH_CLIP, "model", CLIP, name, checksum)
    model = CLIPModel.from_pretrained(
        CLIP, local_files_only=True, use_safetensors=False
    )
    tokenizer = CLIPTokenizer.from_pretrained(CLIP, local_files_only=True)
    return model.eval().float(), tokenizer


def prep(im):
    # OpenAI CLIP's standard resize, center crop, RGB conversion and normalization.
    from torchvision.transforms import InterpolationMode
    from torchvision.transforms.functional import center_crop, resize

    im = center_crop(resize(im, 224, InterpolationMode.BICUBIC), [224, 224]).convert(
        "RGB"
    )
    return np.array(im, dtype=np.uint8)


@torch.inference_mode()
def encode(which, model, tok, bs):
    from PIL import Image

    rows = (
        json.loads((ROOT / "camera.json").read_text())
        if which == "camera"
        else clear_rows()
    )
    print(which, len(rows), Counter(r["split"] for r in rows), flush=True)
    names = sorted(set(r["label"] for r in rows))
    prompts = [prompt(which, c) for c in names]
    tokens = tok(prompts, padding=True, return_tensors="pt").to(
        next(model.parameters()).device
    )
    text = F.normalize(
        model.text_projection(model.text_model(**tokens).pooler_output), dim=1
    ).cpu()
    mean = torch.tensor([0.48145466, 0.4578275, 0.40821073])[None, :, None, None]
    std = torch.tensor([0.26862954, 0.26130258, 0.27577711])[None, :, None, None]
    raw_hashes, features = [], []
    start = time.time()
    device = next(model.parameters()).device
    print("image device", device, flush=True)
    with ExitStack() as stack:
        if which == "clear":
            files = {
                k: stack.enter_context(ZipFile(ROOT / v[0])) for k, v in ZIP.items()
            }
        for offset in range(0, len(rows), bs):
            batch = []
            for row in rows[offset : offset + bs]:
                data = (
                    files[row["split"]].read(row["name"])
                    if which == "clear"
                    else (PHOTOS / row["name"]).read_bytes()
                )
                with Image.open(BytesIO(data)) as im:
                    # Use only the first frame for the few GIFs.
                    im.seek(0)
                    rgb = prep(im)
                batch.append(rgb)
                raw_hashes.append(hashed(rgb.tobytes()))
            x = torch.from_numpy(np.stack(batch)).permute(0, 3, 1, 2).float() / 255.0
            z = model.visual_projection(
                model.vision_model(
                    pixel_values=((x - mean) / std).to(device)
                ).pooler_output
            )
            features.append(F.normalize(z, dim=1).cpu().numpy())
            if (offset // bs) % 20 == 0:
                print(
                    which,
                    offset + len(batch),
                    "/",
                    len(rows),
                    "seconds",
                    round(time.time() - start),
                    flush=True,
                )
    x = np.concatenate(features)
    assert np.isfinite(x).all() and np.allclose(np.linalg.norm(x, axis=1), 1.0)
    tr = np.array([r["split"] == "train" for r in rows])
    tr_h = set(np.array(raw_hashes)[tr])
    exact = np.array([a in tr_h for a in raw_hashes]) & ~tr
    sim = np.zeros(len(rows))
    sim[~tr] = (x[~tr] @ x[tr].T).max(1)
    remove = (sim >= 0.995) | exact
    print(
        which,
        "exact",
        exact.sum(),
        "removed",
        remove.sum(),
        "max cosine",
        sim.max(),
        flush=True,
    )
    y = np.array([names.index(r["label"]) for r in rows])
    period = np.array([r["period"] for r in rows])
    np.savez(
        ROOT / (which + "-emb.npz"),
        x=x,
        y=y,
        t=text.numpy(),
        period=period,
        train=tr,
        labels=names,
        prompts=prompts,
        remove=remove,
        exact=exact,
        sim=sim,
    )


if __name__ == "__main__":
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    p = argparse.ArgumentParser()
    p.add_argument("datasets", nargs="+", choices=["clear", "camera"])
    p.add_argument("--batch", type=int, default=24)
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if str(args.device).startswith("cuda"):
        torch.cuda.set_per_process_memory_fraction(0.16)

    net, tokenizer = load_clip()
    net = net.to(args.device)
    for which in args.datasets:
        encode(which, net, tokenizer, args.batch)

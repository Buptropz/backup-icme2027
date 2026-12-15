"""Extract + cache L2-normalised CLIP features on CPU. Resumable.

  python code/extract_features.py --dataset dtd --backbone ViT-B-32 --max-seconds 500

Resume: features are written into a growing .npy memmap plus a `done` bitmask,
so re-running the SAME command continues where it stopped. This is the survival
mechanism for environments where a long job may be interrupted
-- everything runs in the foreground in bounded
slices.
"""
from __future__ import annotations

import argparse, json, os, sys, time

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import datasets_cfg as DC

FEAT_DIR = "data/features"
CACHE = ".cache/openclip"

# openai weights were trained with QuickGELU; open_clip needs the explicit
# *-quickgelu model name or it silently builds a mismatched activation.
QUICKGELU = {"ViT-B-32": "ViT-B-32-quickgelu", "ViT-B-16": "ViT-B-16-quickgelu"}


def load_model(backbone):
    import open_clip
    name = QUICKGELU.get(backbone, backbone)
    model, _, preprocess = open_clip.create_model_and_transforms(
        name, pretrained="openai", cache_dir=CACHE)
    model.eval()
    torch.set_num_threads(2)
    tokenizer = open_clip.get_tokenizer(name)
    return model, preprocess, tokenizer


def paths(dataset, split, backbone):
    b = os.path.join(FEAT_DIR, f"{dataset}__{split}__{backbone}")
    return b + ".feat.npy", b + ".done.npy", b + ".meta.json"


def extract_split(dataset, split, backbone, model, preprocess, max_seconds, batch=32):
    cfg = DC.build(dataset)
    items = cfg[split]
    parts = cfg["parts"]
    n = len(items)
    dim = 512
    fp, dp, mp = paths(dataset, split, backbone)
    os.makedirs(FEAT_DIR, exist_ok=True)

    if os.path.exists(fp):
        feats = np.lib.format.open_memmap(fp, mode="r+")
        done = np.load(dp)
        assert feats.shape == (n, dim), f"shape drift {feats.shape} vs {(n, dim)}"
    else:
        feats = np.lib.format.open_memmap(fp, mode="w+", dtype=np.float32, shape=(n, dim))
        done = np.zeros(n, dtype=bool)

    todo = np.flatnonzero(~done)
    t0 = time.time()
    n_done_now = 0
    print(f"[{dataset}/{split}/{backbone}] {n} items, {done.sum()} cached, {todo.size} to go",
          flush=True)

    for s in range(0, todo.size, batch):
        if time.time() - t0 > max_seconds:
            print("  time slice exhausted, stopping cleanly", flush=True)
            break
        idxs = todo[s:s + batch]
        ims = []
        for j in idxs:
            p, i = items[j]
            img, _ = parts[p][i]
            if not isinstance(img, Image.Image):
                img = Image.fromarray(np.asarray(img))
            ims.append(preprocess(img.convert("RGB")))
        x = torch.stack(ims)
        with torch.no_grad():
            f = model.encode_image(x).float()
            f = f / f.norm(dim=-1, keepdim=True)
        feats[idxs] = f.numpy().astype(np.float32)
        done[idxs] = True
        n_done_now += len(idxs)
        if (s // batch) % 10 == 0:
            el = time.time() - t0
            print(f"  {done.sum()}/{n}  {n_done_now/max(el,1e-9):.1f} img/s  {el:.0f}s",
                  flush=True)
            feats.flush()
            np.save(dp, done)

    feats.flush()
    np.save(dp, done)

    json.dump({"dataset": dataset, "split": split, "backbone": backbone,
               "n": n, "n_done": int(done.sum()),
               "classnames": cfg["classnames"]}, open(mp, "w"))
    return int(done.sum()), n


def extract_labels(dataset, split):
    """Labels only -- no model needed, so this is fast and always complete."""
    lp = os.path.join(FEAT_DIR, f"{dataset}__{split}.labels.npy")
    if os.path.exists(lp):
        return np.load(lp)
    cfg = DC.build(dataset)
    parts, items = cfg["parts"], cfg[split]
    y = np.empty(len(items), dtype=np.int64)
    for k, (p, i) in enumerate(items):
        ds = parts[p]
        # avoid decoding the image where the dataset exposes targets directly
        if hasattr(ds, "_labels"):
            y[k] = ds._labels[i]
        elif hasattr(ds, "targets"):
            y[k] = ds.targets[i]
        else:
            y[k] = ds[i][1]
    os.makedirs(FEAT_DIR, exist_ok=True)
    np.save(lp, y)
    return y


def extract_text(dataset, backbone, model, tokenizer):
    os.makedirs(FEAT_DIR, exist_ok=True)
    cfg = DC.build(dataset)
    names = cfg["classnames"]
    out = {}
    for tkey, tmpls in DC.TEMPLATES[dataset].items():
        protos = []
        for nm in names:
            toks = tokenizer([t.format(nm) for t in tmpls])
            with torch.no_grad():
                tf = model.encode_text(toks).float()
                tf = tf / tf.norm(dim=-1, keepdim=True)
                tf = tf.mean(dim=0)
                tf = tf / tf.norm()
            protos.append(tf.numpy().astype(np.float32))
        out[tkey] = np.stack(protos)
    p = os.path.join(FEAT_DIR, f"{dataset}__text__{backbone}.npz")
    np.savez(p, **out)
    print(f"  text prototypes -> {p}  {[f'{k}:{v.shape}' for k, v in out.items()]}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--backbone", default="ViT-B-32")
    ap.add_argument("--splits", nargs="+", default=["pool", "test"])
    ap.add_argument("--max-seconds", type=float, default=500)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--text-only", action="store_true")
    args = ap.parse_args()

    model, preprocess, tokenizer = load_model(args.backbone)
    extract_text(args.dataset, args.backbone, model, tokenizer)
    if args.text_only:
        return

    budget = args.max_seconds
    for split in args.splits:
        y = extract_labels(args.dataset, split)
        print(f"  labels[{split}] n={y.size} classes={len(np.unique(y))}", flush=True)
        t0 = time.time()
        nd, n = extract_split(args.dataset, split, args.backbone, model, preprocess,
                              budget, args.batch)
        budget -= time.time() - t0
        print(f"  -> {nd}/{n} done", flush=True)
        if budget <= 5:
            print("  overall budget exhausted", flush=True)
            break


if __name__ == "__main__":
    main()

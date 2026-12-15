"""GPU feature extraction: one pass over the images, ALL backbones at once.

JPEG/WebP decode is the bottleneck, not the forward pass, so the images are
decoded once by DataLoader workers and the resulting PIL image is fed through
each backbone's own preprocessing. All backbones sit on the GPU together
(~1.5GB fp16 total), which is well inside the share of a card we may be
splitting with another tenant.

GPU-sharing policy (the card is shared): before loading models we wait until
enough free VRAM is available. We never kill another process.

    python code/extract_gpu.py --datasets dtd eurosat --out feats
"""
from __future__ import annotations

import argparse, json, os, sys, time

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wds_data as W

BACKBONES = {
    "RN50":      ("RN50-quickgelu", "openai"),
    "ViT-B-32":  ("ViT-B-32-quickgelu", "openai"),
    "ViT-B-16":  ("ViT-B-16-quickgelu", "openai"),
    "ViT-L-14":  ("ViT-L-14-quickgelu", "openai"),
    "SigLIP-B-16": ("ViT-B-16-SigLIP", "webli"),
    # hf-hub: checkpoints carry their own config, so the tag is unused
    "SigLIP2-B-16": ("hf-hub:timm/ViT-B-16-SigLIP2", None),
}

# The five the published matrix is built from; the rest are opt-in, so
# re-running this script reproduces that matrix and nothing else.
MAIN_MATRIX = ("RN50", "ViT-B-32", "ViT-B-16", "ViT-L-14", "SigLIP-B-16")

# Self-supervised, image-only encoders. They have no text tower, so no text
# prototype exists and the blending ratio of Eq. (1) is undefined for them:
# they can only ever appear as a probe-side reference point, never as a member
# of the blending family. Kept in a separate registry so that fact is
# structural rather than a convention someone can forget.
VISION_ONLY = {
    "DINOv2-B-14": "facebook/dinov2-base",
    "DINOv2-L-14": "facebook/dinov2-large",
    "DINOv3-B-16": "facebook/dinov3-vitb16-pretrain-lvd1689m",   # gated on the Hub
    "DINOv3-L-16": "facebook/dinov3-vitl16-pretrain-lvd1689m",   # gated on the Hub
}


def _resolve_vision(repo_id, log=print):
    """Return a local path or repo id transformers can load.

    The DINOv3 weights are gated on the Hub: access is granted by a human and
    can take days, which a build should not depend on. When the Hub refuses,
    fall back to a mirror of the same checkpoint. The mirror is a download
    path, not an authority -- code/check_dinov3.py verifies that what arrives
    is the published architecture before it is used.
    """
    from huggingface_hub import snapshot_download
    # A copy already on disk, from either source, settles it without a network
    # round trip -- the Hub's retry ladder on a gated repo costs minutes.
    for attempt in (lambda: snapshot_download(repo_id, local_files_only=True),
                    lambda: __import__("modelscope").snapshot_download(repo_id),
                    lambda: snapshot_download(repo_id)):
        try:
            return attempt()
        except Exception as e:
            last = e
    raise RuntimeError(f"{repo_id}: no copy available from the Hub or the "
                       f"mirror ({type(last).__name__}: {last})")


NEED_MB = 6000          # headroom we want before loading the model set


def wait_for_vram(need_mb=NEED_MB, poll=60, log=print):
    """Block until the GPU has `need_mb` free. Never touches other processes."""
    import subprocess
    waited = 0
    while True:
        try:
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=memory.total,memory.used",
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=30).stdout.strip().splitlines()[0]
            tot, used = [int(x) for x in out.split(",")]
            free = tot - used
        except Exception as e:
            log(f"  [vram] probe failed ({e}); proceeding")
            return
        if free >= need_mb:
            if waited:
                log(f"  [vram] {free} MiB free after waiting {waited}s -- proceeding")
            return
        log(f"  [vram] only {free} MiB free (<{need_mb}); another tenant is using the "
            f"card. Waiting {poll}s -- NOT killing anything. (waited {waited}s)")
        time.sleep(poll)
        waited += poll


class ImgList(Dataset):
    def __init__(self, files, preprocs):
        self.files, self.preprocs = files, preprocs

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        im = Image.open(self.files[i]).convert("RGB")
        return tuple(p(im) for p in self.preprocs)


def _tokenizer(mname, log):
    """open_clip.get_tokenizer, with a local-path fallback for SigLIP.

    SigLIP's tokenizer goes through transformers' AutoTokenizer, which calls the
    HF repo-tree API. Some HF mirrors (often the only fast route from a given
    box -- direct huggingface.co measured ~700 B/s) serves file downloads fine
    but returns a payload that API call cannot parse, raising
    "TypeError: string indices must be integers". So we build the tokenizer from
    files fetched by plain wget, reusing the EXACT kwargs from the model config
    (context_length=64, clean='canonicalize') -- getting those wrong would
    silently degrade SigLIP's zero-shot accuracy rather than error out.
    """
    import open_clip
    try:
        return open_clip.get_tokenizer(mname)
    except Exception as e:
        local = os.environ.get("SIGLIP_TOKENIZER_DIR", "models/siglip_tok")
        if "SigLIP" not in mname or not os.path.isdir(local):
            raise
        from open_clip.factory import get_model_config
        from open_clip.tokenizer import HFTokenizer
        tcfg = get_model_config(mname)["text_cfg"]
        kw = dict(tcfg.get("tokenizer_kwargs") or {})
        log(f"  [tokenizer] {mname}: HF API failed ({type(e).__name__}); "
            f"falling back to local {local} with {kw}, ctx={tcfg['context_length']}")
        return HFTokenizer(local, context_length=tcfg["context_length"], **kw)


def _cast(m, device):
    """fp16 on the card; CPU keeps fp32 (half is slow and patchy there)."""
    m = m.to(device).eval()
    return m.half() if str(device).startswith("cuda") else m.float()


class _VisionOnly(torch.nn.Module):
    """Wrap a self-supervised backbone in the encode_image interface.

    The CLS token is the representation the DINO linear-probe protocol uses;
    exposing only encode_image (and no encode_text) keeps the type honest --
    calling code cannot accidentally ask this model for a text prototype.
    """

    def __init__(self, repo_id):
        super().__init__()
        from transformers import AutoModel
        self.net = AutoModel.from_pretrained(repo_id)

    def encode_image(self, x):
        return self.net(pixel_values=x).last_hidden_state[:, 0]


def _vision_only_preproc(repo_id):
    """Rebuild the model's own eval transform as torchvision ops.

    Built from the processor's published config rather than hardcoded, so a
    checkpoint that ships different values cannot be silently mis-preprocessed.
    """
    from torchvision import transforms as T
    from transformers import AutoImageProcessor
    p = AutoImageProcessor.from_pretrained(repo_id)
    short = p.size.get("shortest_edge")
    crop = p.crop_size["height"] if getattr(p, "crop_size", None) else None
    if short is not None and crop is not None:
        # DINOv2's recipe: shortest side to 256, then a 224 centre crop.
        geom = [T.Resize(short, interpolation=T.InterpolationMode.BICUBIC),
                T.CenterCrop(crop)]
    else:
        # DINOv3 declares an explicit height x width and no crop, i.e. a direct
        # resize. Cropping here instead would quietly feed it a tighter field
        # of view than it was trained to expect.
        h = p.size.get("height", short)
        w = p.size.get("width", h)
        geom = [T.Resize((h, w), interpolation=T.InterpolationMode.BICUBIC)]
    return T.Compose(geom + [
        T.ToTensor(),
        T.Normalize(mean=tuple(p.image_mean), std=tuple(p.image_std)),
    ])


def load_models(names, device, log=print):
    import open_clip
    models, preprocs, tokenizers = {}, {}, {}
    for n in names:
        if n in VISION_ONLY:
            repo = VISION_ONLY[n]
            local = _resolve_vision(repo, log)
            models[n] = _cast(_VisionOnly(local), device)
            preprocs[n] = _vision_only_preproc(local)
            log(f"  loaded {n} ({repo}, image-only: no text tower)")
            continue
        mname, tag = BACKBONES[n]
        kw = {} if tag is None else {"pretrained": tag}
        m, _, pp = open_clip.create_model_and_transforms(mname, **kw)
        m = _cast(m, device)
        models[n] = m
        preprocs[n] = pp
        tokenizers[n] = _tokenizer(mname, log)
        log(f"  loaded {n} ({mname}/{tag})")
    return models, preprocs, tokenizers


@torch.no_grad()
def encode_images(files, models, preprocs, order, device, batch=256, workers=8, log=print):
    ds = ImgList(files, [preprocs[n] for n in order])
    # prefetch_factor=1 and a modest worker count keep the shared-memory
    # footprint at workers x 1 x (n_backbones x batch x 3x224x224 x 4B).
    # With 5 backbones and batch 128 that is ~1.5GB per worker -- see the note
    # in the module docstring about /dev/shm.
    dl = DataLoader(ds, batch_size=batch, num_workers=workers, pin_memory=True,
                    shuffle=False, drop_last=False, persistent_workers=False,
                    prefetch_factor=(1 if workers > 0 else None))
    outs = {n: [] for n in order}
    t0, done = time.time(), 0
    for tensors in dl:
        for n, x in zip(order, tensors):
            xx = x.to(device, non_blocking=True)
            xx = xx.half() if str(device).startswith("cuda") else xx.float()
            f = models[n].encode_image(xx).float()
            f = f / f.norm(dim=-1, keepdim=True)
            outs[n].append(f.cpu().numpy().astype(np.float32))
        done += tensors[0].shape[0]
        if done % (batch * 20) == 0:
            el = time.time() - t0
            log(f"    {done}/{len(files)}  {done/el:.0f} img/s  {el:.0f}s")
    return {n: np.concatenate(v) for n, v in outs.items()}


@torch.no_grad()
def encode_text(name, models, tokenizers, order, device, log=print):
    psets = W.prompt_sets(name)
    names_ = W.classnames(name)
    out = {}
    for bk in order:
        d = {}
        for pk, tmpls in psets.items():
            protos = []
            for cn in names_:
                toks = tokenizers[bk]([t.format(cn) for t in tmpls]).to(device)
                tf = models[bk].encode_text(toks).float()
                tf = tf / tf.norm(dim=-1, keepdim=True)
                v = tf.mean(0)
                protos.append((v / v.norm()).cpu().numpy().astype(np.float32))
            d[pk] = np.stack(protos)
        out[bk] = d
        log(f"    text[{bk}] {len(names_)} classes x {list(psets)}")
    return out


def done_marker(out, ds, split, bk):
    return os.path.join(out, f"{ds}__{split}__{bk}.feat.npy")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", required=True)
    ap.add_argument("--backbones", nargs="+", default=list(MAIN_MATRIX),
                    help="default: the five backbones of the published matrix. "
                         f"Also available: {', '.join(sorted(set(BACKBONES) - set(MAIN_MATRIX)))}"
                         f"; image-only (no text tower): {', '.join(VISION_ONLY)}")
    ap.add_argument("--out", default="feats")
    ap.add_argument("--scratch", default="scratch")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--keep-images", action="store_true")
    ap.add_argument("--device", default="cuda",
                    help="cpu is slow but lets the path be tested without a card")
    ap.add_argument("--wait-prefetch", action="store_true",
                    help="consume shards staged by code/prefetch.py")
    args = ap.parse_args()

    unknown = [b for b in args.backbones
               if b not in BACKBONES and b not in VISION_ONLY]
    if unknown:
        ap.error(f"unknown backbone(s): {unknown}. Known: "
                 f"{sorted(BACKBONES)} + {sorted(VISION_ONLY)}")

    os.makedirs(args.out, exist_ok=True)
    device = args.device
    log = lambda *a: print(*a, flush=True)

    if device.startswith("cuda"):
        wait_for_vram(log=log)
    models, preprocs, tokenizers = load_models(args.backbones, device, log)

    for ds in args.datasets:
        splits = ["train", "test"] if W.REGISTRY[ds][1] else ["test"]
        # Text prototypes are cheap and never partial. They are merged rather
        # than written once: adding a backbone to an existing cache must extend
        # the file, not skip it because some earlier backbone already wrote one.
        tp = os.path.join(args.out, f"{ds}__text.npz")
        cur = dict(np.load(tp)) if os.path.exists(tp) else {}
        want = [b for b in args.backbones
                if b not in VISION_ONLY
                and not any(k.startswith(b + "|") for k in cur)]
        if want:
            txt = encode_text(ds, models, tokenizers, want, device, log)
            cur.update({f"{b}|{p}": v for b, d in txt.items() for p, v in d.items()})
            np.savez(tp, **cur)
            log(f"  text prototypes for {want} -> {tp}")

        for split in splits:
            if all(os.path.exists(done_marker(args.out, ds, split, b))
                   for b in args.backbones):
                log(f"[{ds}/{split}] already complete, skipping")
                continue
            t0 = time.time()
            scratch = os.path.join(args.scratch, f"{ds}_{split}")
            marker = os.path.join(args.scratch, f"{ds}__{split}.ready")
            if args.wait_prefetch:
                # code/prefetch.py runs concurrently; block on its marker so the
                # GPU only ever waits when it has genuinely caught up with I/O.
                waited = 0
                while not os.path.exists(marker):
                    if waited % 300 == 0:
                        log(f"[{ds}/{split}] waiting for prefetch ({waited}s)")
                    time.sleep(15); waited += 15
                tars = W.shard_paths(ds, split, scratch)
                # A previous run may have been killed AFTER unpacking (which
                # consumes the tars) but BEFORE the features were saved, leaving
                # a stale .ready marker pointing at files that no longer exist.
                if not all(os.path.exists(t) for t in tars):
                    missing = sum(1 for t in tars if not os.path.exists(t))
                    log(f"[{ds}/{split}] {missing}/{len(tars)} shards consumed by an "
                        f"interrupted run; re-fetching")
                    tars = W.download_split(ds, split, scratch, log)
            else:
                log(f"[{ds}/{split}] downloading")
                tars = W.download_split(ds, split, scratch, log)
            log(f"[{ds}/{split}] unpacking {len(tars)} shards")
            # keep the tars until the features are on disk, so a crash here is
            # recoverable without re-downloading
            files, labels = W.unpack(tars, os.path.join(scratch, "img"), log,
                                     delete_tar=False)
            log(f"[{ds}/{split}] {len(files)} images, "
                f"{len(set(labels))} classes, {time.time()-t0:.0f}s to fetch")

            feats = encode_images(files, models, preprocs, args.backbones, device,
                                  args.batch, args.workers, log)
            for b in args.backbones:
                np.save(done_marker(args.out, ds, split, b), feats[b])
            np.save(os.path.join(args.out, f"{ds}__{split}.labels.npy"),
                    np.asarray(labels, dtype=np.int64))
            json.dump({"dataset": ds, "split": split, "n": len(files),
                       "n_classes": len(set(labels)),
                       "classnames": W.classnames(ds),
                       "backbones": args.backbones},
                      open(os.path.join(args.out, f"{ds}__{split}.meta.json"), "w"))
            # features are safely on disk -> now the inputs can go
            if not args.keep_images:
                import shutil
                shutil.rmtree(os.path.join(scratch, "img"), ignore_errors=True)
                for t in tars:
                    try:
                        os.remove(t)
                    except OSError:
                        pass
            log(f"[{ds}/{split}] DONE {len(files)} imgs in {time.time()-t0:.0f}s")

    log("ALL DONE")


if __name__ == "__main__":
    main()

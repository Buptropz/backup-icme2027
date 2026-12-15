# Data availability and artefact hosting

This project's central claim — that a validation-free linear probe beats the
*test-set-oracle* blending ratio — is only as useful as the ease with which
someone else can re-check it. The design goal for the artefact drop is
therefore: **a reader with no GPU should reproduce every number in the paper in
minutes**, because all image encoding is already done and shipped.

## What lives where

| Tier | Contents | Size | Host |
|---|---|---|---|
| 1. Code + records | pipeline, baseline reproductions, paper sources, **per-cell records** (`results/formal_all_light.json.gz`, 4 800 cells × 15 methods, every fitted ratio and oracle value) | ~60 MB | **GitHub** (this repo) |
| 2. Feature caches | `feats/` (10 datasets × 5 backbones, clip-benchmark splits, plus the three modern encoders of Sec. 6.8 — SigLIP2-B/16, DINOv2-B/14, DINOv3-B/16) + `feats_coop/` (CoOp `split_zhou` splits) + text prototypes for all four prompt tiers | ~7.9 GB | [**Hugging Face**](https://huggingface.co/datasets/Liangzhi-Li/clipbench-blending) |
| 3. Augmented views | `supaug/*.npz`: 20 seeded RandomResizedCrop+flip views per support image, per backbone (arm (a)) | ~24 GB | [**Hugging Face**](https://huggingface.co/datasets/Liangzhi-Li/clipbench-blending) — all 50 caches, so the augmentation arm re-runs on a CPU; they are also seeded by `(dataset, image, view)` and `code/extract_aug.py` reproduces any of them bit-exactly if you would rather not download 24 GB |

**Which cells you can re-run**: every one of them. `release/COVERAGE.md` is
generated from the artefact repository and confirms it arm by arm — the main
matrix, the modern-encoder arm, the CoOp-split arm and the augmentation arm each
have a published feature cache behind every cell the records report. If that ever
stops being true, regenerating the file says so and prints the command that
closes the gap.

Tier 1 alone reproduces every **table and figure** in the paper
(`python code/paper_assets.py && python code/paper_figs_v2.py`).
Tier 2 additionally reproduces every **experiment** without touching an image.
Expect agreement to within a test image or so rather than to the last decimal:
re-running the published `dtd`/SigLIP2-B/16 cell at `K=4` from the published
caches moved six of its fifteen accuracies by exactly one test image out of
1 880 (5.3e-4) and left the other nine bit-identical, which is what a different
BLAS accumulation order does to an arg max with near-ties. `code/precision_check.py`
measures the same sensitivity deliberately, in float64 against float32.
Tier 3 matters only for re-running the augmentation arm, and it is large enough
(24 GB) to be worth fetching selectively — `allow_patterns=["supaug/dtd__*"]`
pulls one dataset. `python code/extract_aug.py --datasets <ds>` rebuilds any of
it from the images instead.

## Verifying a download

`release/MANIFEST.json` records the size and content hash of every published
file, read back out of the artefact repository rather than computed on the
machine that uploaded it, so it attests to what a download actually contains:

```bash
python code/manifest_from_hub.py                    # producer side, after any upload
python code/verify_release.py /path/to/download     # consumer side
python code/verify_release.py /path/to/download --groups feats results
```

`verify_release.py` exits non-zero on any missing or corrupted file, so a
partial download cannot masquerade as a reproduction failure. Pass `--groups`
when you deliberately fetched only part of the drop.

## Suggested citation of the artefacts

The paper's footnote points at the Hugging Face repository:

- Hugging Face: `Liangzhi-Li/clipbench-blending`

It carries a `code/` mirror and `release/MANIFEST.json`, so a single link
reproduces everything. A DOI-bearing archival copy is reserved and will be
listed here alongside the arXiv identifier once the preprint is posted.

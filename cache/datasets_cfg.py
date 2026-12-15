"""Dataset construction + prompt templates. Deterministic, resumable-friendly.

Protocol (fixed for the whole experiment):
  * POOL split  -> few-shot support sets are sampled from here, AND the "oracle"
                   population statistics mu*, Sigma* are estimated from here.
  * TEST split  -> accuracy is measured here, and NOTHING else uses it except
                   the explicitly-labelled test-set-oracle baselines.
This keeps the oracle honest: mu*/Sigma* never see the test set.
"""
from __future__ import annotations

import os
import numpy as np
import torchvision.datasets as D

import os as _os
# Images live OUTSIDE the repo: they are bulky and regenerable, and having them
# inside made `git add -A` walk 3.7GB. Override with CLIPBENCH_DATA_ROOT.
ROOT = _os.environ.get("CLIPBENCH_DATA_ROOT",
                      _os.path.expanduser("~/clipbench_data/raw"))

# CoOp / CLIP handcrafted templates
TEMPLATES = {
    "dtd": {
        "photo": ["a photo of a {}."],
        "ds": ["{} texture."],
        "ens": ["a photo of a {} texture.", "a photo of a {} pattern.",
                "a photo of a {} thing.", "a photo of a {} object.",
                "a photo of the {} texture.", "a photo of the {} pattern."],
    },
    "pets": {
        "photo": ["a photo of a {}."],
        "ds": ["a photo of a {}, a type of pet."],
        "ens": ["a photo of a {}, a type of pet.", "a photo of the {}, a type of pet.",
                "a close-up photo of a {}.", "a bright photo of a {}."],
    },
    "flowers": {
        "photo": ["a photo of a {}."],
        "ds": ["a photo of a {}, a type of flower."],
        "ens": ["a photo of a {}, a type of flower.",
                "a close-up photo of a {}, a type of flower.",
                "a photo of the {}, a type of flower.",
                "a bright photo of a {}, a type of flower."],
    },
    "eurosat": {
        "photo": ["a photo of a {}."],
        "ds": ["a centered satellite photo of {}."],
        "ens": ["a centered satellite photo of {}.",
                "a centered satellite photo of a {}.",
                "a centered satellite photo of the {}.",
                "a satellite image of {}."],
    },
}

EUROSAT_CLASSNAMES = {
    "AnnualCrop": "annual crop land", "Forest": "forest",
    "HerbaceousVegetation": "brushland or shrubland",
    "Highway": "highway or road", "Industrial": "industrial buildings or commercial buildings",
    "Pasture": "pasture land", "PermanentCrop": "permanent crop land",
    "Residential": "residential buildings or homes or apartments",
    "River": "river", "SeaLake": "lake or sea",
}


def _clean(names):
    return [str(n).replace("_", " ").replace("/", " or ").strip() for n in names]


def _stratified_split(labels, frac_pool, seed, cap_pool=None, cap_test=None):
    """Deterministic per-class split into (pool_idx, test_idx)."""
    labels = np.asarray(labels)
    rng = np.random.default_rng(seed)
    pool, test = [], []
    for c in np.unique(labels):
        idx = np.flatnonzero(labels == c)
        idx = idx[rng.permutation(idx.size)]
        n_pool = int(round(frac_pool * idx.size))
        p, t = idx[:n_pool], idx[n_pool:]
        if cap_pool:
            p = p[:cap_pool]
        if cap_test:
            t = t[:cap_test]
        pool.append(p)
        test.append(t)
    return np.sort(np.concatenate(pool)), np.sort(np.concatenate(test))


def build(name):
    """Return dict(items=[(loader_idx, label)], ds=<indexable>, classnames=[...]).

    `ds[i]` must return (PIL.Image, label).
    """
    if name == "dtd":
        parts = [D.DTD(ROOT, split=s, download=True) for s in ("train", "val", "test")]
        classnames = _clean(parts[0].classes)
        # official train+val = pool, official test = test
        pool = [(0, i) for i in range(len(parts[0]))] + [(1, i) for i in range(len(parts[1]))]
        test = [(2, i) for i in range(len(parts[2]))]
        return dict(parts=parts, pool=pool, test=test, classnames=classnames)

    if name == "pets":
        parts = [D.OxfordIIITPet(ROOT, split="trainval", download=True),
                 D.OxfordIIITPet(ROOT, split="test", download=True)]
        classnames = _clean(parts[0].classes)
        pool = [(0, i) for i in range(len(parts[0]))]
        test = [(1, i) for i in range(len(parts[1]))]
        return dict(parts=parts, pool=pool, test=test, classnames=classnames)

    if name == "flowers":
        parts = [D.Flowers102(ROOT, split=s, download=True) for s in ("train", "val", "test")]
        # torchvision Flowers102 exposes no .classes -> use the standard 102 names
        classnames = FLOWERS102_NAMES
        pool = [(0, i) for i in range(len(parts[0]))] + [(1, i) for i in range(len(parts[1]))]
        test = [(2, i) for i in range(len(parts[2]))]
        return dict(parts=parts, pool=pool, test=test, classnames=classnames)

    if name == "eurosat":
        ds = D.EuroSAT(ROOT, download=True)
        labels = np.asarray(ds.targets)
        # own deterministic split; cap to keep CPU cost bounded
        p, t = _stratified_split(labels, 0.7, seed=20260812, cap_pool=400, cap_test=250)
        classnames = [EUROSAT_CLASSNAMES[c] for c in ds.classes]
        return dict(parts=[ds], pool=[(0, int(i)) for i in p],
                    test=[(0, int(i)) for i in t], classnames=classnames)

    raise ValueError(f"unknown dataset {name!r}")


FLOWERS102_NAMES = [
    "pink primrose", "hard-leaved pocket orchid", "canterbury bells", "sweet pea",
    "english marigold", "tiger lily", "moon orchid", "bird of paradise", "monkshood",
    "globe thistle", "snapdragon", "colt's foot", "king protea", "spear thistle",
    "yellow iris", "globe-flower", "purple coneflower", "peruvian lily", "balloon flower",
    "giant white arum lily", "fire lily", "pincushion flower", "fritillary", "red ginger",
    "grape hyacinth", "corn poppy", "prince of wales feathers", "stemless gentian",
    "artichoke", "sweet william", "carnation", "garden phlox", "love in the mist",
    "mexican aster", "alpine sea holly", "ruby-lipped cattleya", "cape flower",
    "great masterwort", "siam tulip", "lenten rose", "barbeton daisy", "daffodil",
    "sword lily", "poinsettia", "bolero deep blue", "wallflower", "marigold", "buttercup",
    "oxeye daisy", "common dandelion", "petunia", "wild pansy", "primula", "sunflower",
    "pelargonium", "bishop of llandaff", "gaura", "geranium", "orange dahlia",
    "pink-yellow dahlia", "cautleya spicata", "japanese anemone", "black-eyed susan",
    "silverbush", "californian poppy", "osteospermum", "spring crocus", "bearded iris",
    "windflower", "tree poppy", "gazania", "azalea", "water lily", "rose",
    "thorn apple", "morning glory", "passion flower", "lotus", "toad lily", "anthurium",
    "frangipani", "clematis", "hibiscus", "columbine", "desert-rose", "tree mallow",
    "magnolia", "cyclamen", "watercress", "canna lily", "hippeastrum", "bee balm",
    "ball moss", "foxglove", "bougainvillea", "camellia", "mallow", "mexican petunia",
    "bromelia", "blanket flower", "trumpet creeper", "blackberry lily",
]

ALL = ["dtd", "pets", "flowers", "eurosat"]

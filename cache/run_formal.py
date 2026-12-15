"""Formal experiment runner: all methods incl. the four published baselines.

Feature layout produced by code/extract_gpu.py:
    <feat>/<ds>__<split>__<backbone>.feat.npy    (n, d) float32, L2-normalised
    <feat>/<ds>__<split>.labels.npy              (n,)   int64
    <feat>/<ds>__text.npz                        key "<backbone>|<prompt>" -> (C, d)

Protocol (unchanged from the minimal validation):
  * support sets come from POOL only;
  * MSE-oracle population stats come from POOL MINUS SUPPORT;
  * anything named *_oracle touches TEST and is reported as an unreachable
    upper bound, never as an achievable method;
  * every method records whether it is validation-free.

    python code/run_formal.py --feat feats --out results/formal.json
"""
from __future__ import annotations

import argparse, itertools, json, os, sys, time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from shrinkage import l2n
from estimators import (js_lambda, loo_lambda, k_correct, mse_oracle_lambda,
                        acc_oracle_global, tip_adapter_oracle)
import baselines as B

# Minimum pool samples that must remain per class after the support set is drawn.
# 10 was fine for the minimal validation's four datasets, but clip-benchmark's
# flowers train split has only 10 images/class, so 10 would drop that dataset
# ENTIRELY (and cost caltech101/cars their K=16 cells). 5 keeps all ten datasets
# under one uniform rule; n_rest_min is recorded per cell so the noisier oracle
# estimates stay auditable.
MIN_REST = 5

# method -> is it validation-free (no held-out labelled data beyond the K shots)?
VALFREE = {
    "zeroshot": True, "ncm": True,
    "js": True, "js_centered": True, "loo": True, "loo_kcorr": True,
    "clap": True, "lp++": True, "hoso": True,
    "gda_loo": True, "gda_a1": True,
    "gda_val": False,                       # official path: alpha on a val split
    "mse_oracle": False, "acc_oracle_global": False, "tip_oracle": False,
}


def load(feat, ds, backbone):
    f = lambda s: np.load(f"{feat}/{ds}__{s}__{backbone}.feat.npy").astype(np.float64)
    y = lambda s: np.load(f"{feat}/{ds}__{s}.labels.npy")
    T = np.load(f"{feat}/{ds}__text.npz")
    prompts = {k.split("|", 1)[1]: T[k].astype(np.float64)
               for k in T.files if k.startswith(backbone + "|")}
    has_train = os.path.exists(f"{feat}/{ds}__train__{backbone}.feat.npy")
    if has_train:
        return f("train"), y("train"), f("test"), y("test"), prompts
    # test-only dataset (sun397 / imagenet): deterministic self-split
    X, Y = f("test"), y("test")
    rng = np.random.default_rng(20260812)
    pool, test = [], []
    for c in np.unique(Y):
        idx = np.flatnonzero(Y == c)
        idx = idx[rng.permutation(idx.size)]
        cut = int(round(0.68 * idx.size))
        pool.append(idx[:cut]); test.append(idx[cut:])
    p = np.sort(np.concatenate(pool)); t = np.sort(np.concatenate(test))
    return X[p], Y[p], X[t], Y[t], prompts


def sample_support(yp, K, seed):
    rng = np.random.default_rng(seed)
    sup, rest = {}, {}
    for c in np.unique(yp):
        idx = np.flatnonzero(yp == c)
        perm = rng.permutation(idx)
        sup[int(c)] = perm[:K]; rest[int(c)] = perm[K:]
    return sup, rest


def run_cell(ds, backbone, prompt, K, seed, Xp, yp, Xt, yt, prompts, do_tip, do_base,
             skip=()):
    C = int(yp.max()) + 1
    mu_txt = l2n(prompts[prompt])
    sup, rest = sample_support(yp, K, seed)
    if min(len(rest[c]) for c in range(C)) < MIN_REST:
        return None

    Xs_by_class = [Xp[sup[c]] for c in range(C)]
    rest_by_class = [Xp[rest[c]] for c in range(C)]
    mu_img = np.stack([X.mean(axis=0) for X in Xs_by_class])
    Xs = np.concatenate(Xs_by_class)
    ys = np.concatenate([[c] * K for c in range(C)])
    Xn = l2n(Xt)

    rec = {"dataset": ds, "backbone": backbone, "prompt": prompt, "K": K,
           "seed": seed, "C": C, "n_test": int(yt.size),
           "n_rest_min": int(min(len(rest[c]) for c in range(C)))}

    lam_js, d2_js, v_js = js_lambda(mu_txt, Xs_by_class, K, centered=False)
    lam_sp, d2_sp, _ = js_lambda(mu_txt, Xs_by_class, K, centered=True)
    lam_loo, loo_acc = loo_lambda(mu_txt, Xs, ys, C, K)
    lam_kc = k_correct(lam_loo, K)
    lam_mse, g2_or, v_or = mse_oracle_lambda(mu_txt, rest_by_class, K)
    lam_acc, _ = acc_oracle_global(Xt, yt, mu_img, mu_txt)

    corr, accs, lam_rec = {}, {}, {}

    def add(name, correct):
        if correct is None:
            accs[name] = None
            return
        corr[name] = correct
        accs[name] = float(correct.mean())

    # Every lambda-method blends the SAME two prototype sets, so the two big
    # matmuls are shared and each method costs O(n*C) elementwise instead of
    # another (n x d) @ (d x C). On ImageNet (n=16k, d=768, C=1000) that turns
    # eight 1.2e10-flop matmuls into two -- this, not the baselines, was what
    # made the large datasets crawl. Exact, same algebra as estimators._blend_scan.
    _A = Xn @ mu_img.T
    _B = Xn @ mu_txt.T
    _aa = np.einsum("cd,cd->c", mu_img, mu_img)
    _bb = np.einsum("cd,cd->c", mu_img, mu_txt)
    _dd = np.einsum("cd,cd->c", mu_txt, mu_txt)

    def ev_lam(lam):
        arr = np.asarray(lam, dtype=float)
        if not np.all(np.isfinite(arr)):
            return None
        lam_ = arr.reshape(1, -1) if arr.ndim else float(arr)
        num = lam_ * _A + (1.0 - lam_) * _B
        den = np.sqrt(np.maximum(lam_ * lam_ * _aa
                                 + 2.0 * lam_ * (1.0 - lam_) * _bb
                                 + (1.0 - lam_) * (1.0 - lam_) * _dd, 1e-24))
        return (np.argmax(num / den, axis=1) == yt)

    for nm, lam in [("zeroshot", 0.0), ("ncm", 1.0), ("js", lam_js),
                    ("js_centered", lam_sp), ("loo", lam_loo),
                    ("loo_kcorr", lam_kc), ("mse_oracle", lam_mse),
                    ("acc_oracle_global", lam_acc)]:
        add(nm, ev_lam(lam))
    lam_rec.update({"js": lam_js.tolist(), "js_centered": lam_sp.tolist(),
                    "mse_oracle": lam_mse.tolist(),
                    "loo": None if not np.isfinite(lam_loo) else float(lam_loo),
                    "loo_kcorr": None if not np.isfinite(lam_kc) else float(lam_kc),
                    "acc_oracle_global": float(lam_acc)})

    # ---------------- published baselines
    if do_base:
        base_info = {}
        try:
            sc = B.clap(mu_txt, Xs, ys, C, K)
            add("clap", sc.predict(Xt) == yt)
            base_info["clap"] = {k: v for k, v in sc.info.items()
                                 if np.isscalar(v)}
        except Exception as e:
            accs["clap"] = None; base_info["clap"] = {"error": str(e)[:120]}
        try:
            sc = B.lp_plus_plus(mu_txt, Xs, ys, C, K)
            add("lp++", sc.predict(Xt) == yt)
        except Exception as e:
            accs["lp++"] = None; base_info["lp++"] = {"error": str(e)[:120]}
        try:
            if "hoso" in skip:
                raise B.NotApplicable("skipped by request")
            sc = B.hoso(mu_txt, Xs, ys, C, K)
            add("hoso", sc.predict(Xt) == yt)
            base_info["hoso"] = {k: v for k, v in sc.info.items() if np.isscalar(v)}
        except B.NotApplicable:
            accs["hoso"] = None
        except Exception as e:
            accs["hoso"] = None; base_info["hoso"] = {"error": str(e)[:120]}

        # GDA: three arms -- official(val), fixed alpha, and alpha from our LOO
        try:
            add("gda_a1", B.gda(mu_txt, Xs, ys, C, K, alpha=1.0).predict(Xt) == yt)
        except Exception as e:
            accs["gda_a1"] = None; base_info["gda_a1"] = {"error": str(e)[:120]}
        try:
            # validation-free alpha: pick it by leave-one-out on the SUPPORT set
            a_loo = B.gda_alpha_by_loo(mu_txt, Xs, ys, C, K) \
                if hasattr(B, "gda_alpha_by_loo") else 1.0
            add("gda_loo", B.gda(mu_txt, Xs, ys, C, K, alpha=a_loo).predict(Xt) == yt)
            base_info["gda_loo"] = {"alpha": float(a_loo)}
        except Exception as e:
            accs["gda_loo"] = None; base_info["gda_loo"] = {"error": str(e)[:120]}
        try:
            Xv = np.concatenate(rest_by_class)
            yv = np.concatenate([[c] * len(rest_by_class[c]) for c in range(C)])
            sc = B.gda(mu_txt, Xs, ys, C, K, alpha=None, val=(Xv, yv))
            add("gda_val", sc.predict(Xt) == yt)
            base_info["gda_val"] = {"alpha": float(sc.info.get("alpha", np.nan))}
        except Exception as e:
            accs["gda_val"] = None; base_info["gda_val"] = {"error": str(e)[:120]}
        rec["baseline_info"] = base_info

    # Tip-Adapter's oracle grid costs O(n_test * n_support) per (alpha,beta);
    # on ImageNet at K=16 that is 16k x 16k per beta. It is a secondary
    # reference, so it is skipped (and recorded as skipped) when too costly.
    if "tip" in skip:
        do_tip = False
    if do_tip and Xs.shape[0] * yt.size > 2e8:
        rec["tip_skipped"] = {"reason": "n_support*n_test too large",
                              "n_support": int(Xs.shape[0]), "n_test": int(yt.size)}
        do_tip = False
    if do_tip:
        F_sup = l2n(Xs)
        L_sup = np.zeros((F_sup.shape[0], C)); L_sup[np.arange(F_sup.shape[0]), ys] = 1.0
        a_t, al, be = tip_adapter_oracle(Xt, yt, F_sup, L_sup, mu_txt)
        rec["tip"] = {"acc": a_t, "alpha": al, "beta": be}
        accs["tip_oracle"] = a_t

    rec["acc"] = accs
    rec["lam"] = lam_rec
    rec["valfree"] = {k: VALFREE.get(k) for k in accs}
    rec["correct"] = {k: np.packbits(v).tolist() for k, v in corr.items()}
    rec["diag"] = {"d2_js": d2_js.tolist(), "v_js": v_js.tolist(),
                   "d2_centered": d2_sp.tolist(),
                   "g2_oracle": g2_or.tolist(), "v_oracle": v_or.tolist(),
                   "loo_support_acc": None if not np.isfinite(loo_acc) else float(loo_acc)}
    mu_star = np.stack([R.mean(axis=0) for R in rest_by_class])
    g2_tot = ((mu_txt - mu_star) ** 2).sum(axis=1)
    A = mu_txt - mu_txt.mean(axis=0); Bc = mu_star - mu_star.mean(axis=0)
    g2_spec = ((A - Bc) ** 2).sum(axis=1)
    rec["diag"].update({"g2_tot_mean": float(g2_tot.mean()),
                        "g2_spec_mean": float(g2_spec.mean()),
                        "spec_share": float(g2_spec.mean() / max(g2_tot.mean(), 1e-12))})
    return rec


def main():
    global MIN_REST
    ap = argparse.ArgumentParser()
    ap.add_argument("--feat", required=True)
    ap.add_argument("--datasets", nargs="+", required=True)
    ap.add_argument("--backbones", nargs="+", default=["ViT-B-16"])
    ap.add_argument("--prompts", nargs="+", default=["ds", "photo", "ens"])
    ap.add_argument("--shots", nargs="+", type=int, default=[1, 2, 4, 8, 16])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--no-baselines", action="store_true")
    ap.add_argument("--skip-methods", nargs="*", default=[],
                    choices=["hoso", "tip"],
                    help="drop secondary reference methods this run does not need. "
                         "Empty by default, so the published matrix is unaffected.")
    ap.add_argument("--baseline-prompts", nargs="+", default=["ds"],
                    help="prior levels on which to also run the published baselines")
    ap.add_argument("--min-rest", type=int, default=MIN_REST)
    ap.add_argument("--checkpoint-every", type=int, default=10)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    MIN_REST = args.min_rest

    recs, dropped, t0 = [], [], time.time()
    n_since_ckpt = 0
    # resume: keep finished cells
    if os.path.exists(args.out):
        old = json.load(open(args.out))
        recs = old.get("records", [])
        print(f"resuming: {len(recs)} cells already done", flush=True)
    done = {(r["dataset"], r["backbone"], r["prompt"], r["K"], r["seed"]) for r in recs}

    for ds, bk in itertools.product(args.datasets, args.backbones):
        try:
            Xp, yp, Xt, yt, prompts = load(args.feat, ds, bk)
        except FileNotFoundError as e:
            print(f"  skip {ds}/{bk}: {e}", flush=True)
            continue
        for prompt, K, seed in itertools.product(args.prompts, args.shots, args.seeds):
            if prompt not in prompts:
                continue
            if (ds, bk, prompt, K, seed) in done:
                continue
            r = run_cell(ds, bk, prompt, K, seed, Xp, yp, Xt, yt, prompts,
                         do_tip=(prompt == "ds"),
                         do_base=(not args.no_baselines) and prompt in args.baseline_prompts,
                         skip=set(args.skip_methods))
            if r is None:
                dropped.append({"dataset": ds, "backbone": bk, "prompt": prompt,
                                "K": K, "seed": seed})
                continue
            recs.append(r)
            n_since_ckpt += 1
            print(f"    [{len(recs):4d}] {ds}/{bk} {prompt} K={K} s={seed} "
                  f"({time.time()-t0:.0f}s)", flush=True)
            if n_since_ckpt >= args.checkpoint_every:
                json.dump({"records": recs, "dropped": dropped,
                           "min_rest": MIN_REST}, open(args.out + ".tmp", "w"))
                os.replace(args.out + ".tmp", args.out)
                n_since_ckpt = 0
        print(f"  {ds}/{bk}: {len(recs)} cells, {len(dropped)} dropped, "
              f"{time.time()-t0:.0f}s", flush=True)
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        json.dump({"records": recs, "dropped": dropped, "min_rest": MIN_REST},
                  open(args.out, "w"))

    json.dump({"records": recs, "dropped": dropped, "min_rest": MIN_REST},
              open(args.out, "w"))
    print(f"\nwrote {len(recs)} records ({len(dropped)} dropped) -> {args.out} "
          f"[{time.time()-t0:.0f}s]")


if __name__ == "__main__":
    main()

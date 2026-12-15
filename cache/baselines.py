"""Few-shot CLIP adaptation baselines, re-implemented on CACHED features.

Four published methods are re-implemented here from their official code
(HOSO: from the paper -- no code exists).  Nothing in this module touches
images or a CLIP model: every method sees only

  * ``mu_txt`` : (C, d) L2-normalised text prototypes,
  * ``Xs``     : (N, d) L2-normalised support image features, exactly K per class,
  * ``ys``     : (N,)   support labels in [0, C).

Sources checked line-by-line (paths as cloned locally):
  CLAP  (CVPR'24) official repo: trainers/adapters.py
                  + configs/trainers/SGD_lr1e-1_B256_ep300.yaml, scripts/adapt.sh
  LP++  (CVPR'24) official repo: FewShot-CLIP-Strong-Baseline/
                  methods/linear_probe_p2.py + methods/utils.py + configs/base.yaml
  GDA   (ICLR'24) official repo: main_few_shots.py (run())
  HOSO  (CVPR'26) arXiv:2603.04341, Eq.(4)-(5) + Sec.5.2 + Suppl. D
                  (no public code; re-implemented from the paper)


RETURN CONVENTION
-----------------
Methods differ in what they produce (CLAP produces prototypes, GDA produces a
zero-shot logit plus an affine term, LP++ an affine head, HOSO a feature-space
adapter).  Forcing them all into "a (C, d) prototype matrix" would be wrong, so
every function returns a :class:`Scorer`:

    scorer = clap(mu_txt, Xs, ys, C, K)
    logits = scorer(X_test)          # (n_test, C) float64, higher = more likely
    pred   = scorer.predict(X_test)  # (n_test,) argmax

``Scorer.kind`` says how the logits are produced ("prototype" / "affine" /
"adapter"), ``Scorer.info`` carries the fitted hyper-parameters and diagnostics
(e.g. ``info["alpha"]`` for GDA, ``info["lambda"]`` for CLAP), and
``Scorer.prototypes`` is the (C, d) weight matrix for the prototype-style
methods and ``None`` otherwise.  The scorer never stores test data.


VALIDATION-FREE STATUS  (read before using any of these as a baseline)
----------------------------------------------------------------------
  * ``clap``          : validation-free.  No held-out data, fixed hyper-parameters.
  * ``lp_plus_plus``  : the *algorithm* is validation-free (all step sizes come
                        from Lipschitz constants), but the official code selects
                        the training epoch on an extra K-shot validation split.
                        Default here = last epoch (validation-free).  Pass
                        ``val=(Xv, yv)`` to reproduce the official selection.
  * ``gda``           : NOT validation-free.  The official implementation grid
                        searches the blending weight alpha on a validation set
                        (main_few_shots.py, lines 67-75).  ``alpha=None``
                        requires ``val=(Xv, yv)`` and takes that official path;
                        passing ``alpha=<float>`` lets the caller supply the
                        value from anywhere else (fixed constant, LOO on the
                        support set, ...).
  * ``hoso``          : validation-free, but needs K >= 2 (one shot per class is
                        held out to fit the blending ratio).  Raises
                        :class:`NotApplicable` at K = 1.

No function accepts test features.  The only channel through which held-out
data can enter is the explicit ``val=`` argument of ``gda`` / ``lp_plus_plus``.
"""
from __future__ import annotations

import math, os
from typing import Callable, Optional

import numpy as np
import torch
import torch.nn.functional as F

from shrinkage import l2n

EPS = 1e-12
CLIP_LOGIT_SCALE = 100.0        # exp(clip_model.logit_scale) for every CLIP ckpt

__all__ = ["Scorer", "NotApplicable", "zero_shot", "gda", "clap",
           "lp_plus_plus", "hoso"]


# --------------------------------------------------------------------------
# Device
# --------------------------------------------------------------------------
# CLAP / LP++ / HOSO are a few hundred epochs of full-batch gradient descent.
# On a 1000-class dataset (ImageNet: N=16k, d=768, C=1000) one cell is ~1 hour
# on a single CPU core, which makes the large datasets infeasible. The same work
# on a 4090 is seconds. Set CLIPBENCH_BASELINE_DEVICE=cuda to move the solvers
# there; the maths is unchanged (float64 is kept -- CUDA supports it, just
# slowly, and these are small matmuls where correctness matters more).
def _device():
    d = os.environ.get("CLIPBENCH_BASELINE_DEVICE", "cpu")
    if d.startswith("cuda") and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(d)


def _dtype():
    """Working precision for the iterative solvers.

    On a consumer GPU float64 runs at ~1/60 of float32 (RTX 4090: 1.3 vs 82
    TFLOPS), so this is the expensive choice -- deliberately.

    DECISION (2026-08-13): float64 EVERYWHERE, including CUDA.

    float32 was evaluated: CLAP / LP++ / GDA came out numerically identical to
    the float64 CPU reference, but HOSO moved by up to 0.74 accuracy points on
    spot checks (200 epochs of adapter SGD accumulate differently). Since HOSO
    is a competitor baseline, and since six datasets had already been computed
    in float64, adopting float32 would have meant either mixed precision across
    datasets (a confound) or re-running everything. Neither is worth the speed.
    Set CLIPBENCH_BASELINE_DTYPE=float32 to opt in; re-run
    code/check_device_equiv.py if you do.
    """
    v = os.environ.get("CLIPBENCH_BASELINE_DTYPE")
    if v:
        return getattr(torch, v)
    return torch.float64


def _T(x, dtype=None):
    """as_tensor onto the configured device."""
    return torch.as_tensor(x, dtype=dtype, device=_device())


class NotApplicable(ValueError):
    """The method is undefined for this configuration (e.g. HOSO at K=1)."""


# --------------------------------------------------------------------------
# return convention
# --------------------------------------------------------------------------
class Scorer:
    """Callable classifier: ``scorer(X_test) -> (n_test, C)`` logit matrix.

    Parameters
    ----------
    fn   : callable mapping (n, d) float64 features to (n, C) logits
    C    : number of classes (used to validate the output shape)
    kind : "prototype" | "affine" | "adapter" -- how the logits are produced
    info : dict of fitted hyper-parameters / diagnostics
    prototypes : (C, d) weights for prototype-style methods, else None
    """

    def __init__(self, fn: Callable[[np.ndarray], np.ndarray], C: int,
                 kind: str, info: Optional[dict] = None,
                 prototypes: Optional[np.ndarray] = None):
        self._fn = fn
        self.C = int(C)
        self.kind = kind
        self.info = dict(info or {})
        self.prototypes = None if prototypes is None else np.asarray(prototypes)

    def __call__(self, X_test) -> np.ndarray:
        X = np.atleast_2d(np.asarray(X_test, dtype=np.float64))
        S = np.asarray(self._fn(X), dtype=np.float64)
        if S.shape != (X.shape[0], self.C):
            raise RuntimeError(f"scorer returned {S.shape}, expected "
                               f"{(X.shape[0], self.C)}")
        return S

    def predict(self, X_test) -> np.ndarray:
        return np.argmax(self(X_test), axis=1)

    def accuracy(self, X_test, y_test) -> float:
        return float((self.predict(X_test) == np.asarray(y_test)).mean())

    def __repr__(self):  # pragma: no cover - cosmetic
        return f"Scorer(kind={self.kind!r}, C={self.C}, info={self.info!r})"


# --------------------------------------------------------------------------
# shared input handling
# --------------------------------------------------------------------------
def _check_inputs(mu_txt, Xs, ys, C, K, name):
    mu_txt = np.asarray(mu_txt, dtype=np.float64)
    Xs = np.asarray(Xs, dtype=np.float64)
    ys = np.asarray(ys).astype(np.int64).ravel()
    if mu_txt.ndim != 2 or mu_txt.shape[0] != C:
        raise ValueError(f"{name}: mu_txt must be (C, d) with C={C}, "
                         f"got {mu_txt.shape}")
    if Xs.ndim != 2 or Xs.shape[1] != mu_txt.shape[1]:
        raise ValueError(f"{name}: Xs must be (N, d) with d={mu_txt.shape[1]}, "
                         f"got {Xs.shape}")
    if ys.shape[0] != Xs.shape[0]:
        raise ValueError(f"{name}: ys has {ys.shape[0]} labels for "
                         f"{Xs.shape[0]} features")
    counts = np.bincount(ys, minlength=C)
    if counts.size != C or not np.all(counts == K):
        raise ValueError(f"{name}: expected exactly K={K} shots for each of the "
                         f"C={C} classes, got counts "
                         f"min={counts.min()} max={counts.max()}")
    for tag, A in (("mu_txt", mu_txt), ("Xs", Xs)):
        n = np.linalg.norm(A, axis=1)
        if np.max(np.abs(n - 1.0)) > 1e-3:
            raise ValueError(f"{name}: {tag} must be L2-normalised "
                             f"(max |‖x‖-1| = {np.max(np.abs(n - 1.0)):.3g})")
    return mu_txt, Xs, ys


def _check_val(val, C, d, name):
    if val is None:
        return None
    Xv, yv = val
    Xv = np.asarray(Xv, dtype=np.float64)
    yv = np.asarray(yv).astype(np.int64).ravel()
    if Xv.ndim != 2 or Xv.shape[1] != d or Xv.shape[0] != yv.shape[0]:
        raise ValueError(f"{name}: val must be (X (n,d), y (n,))")
    if yv.min() < 0 or yv.max() >= C:
        raise ValueError(f"{name}: val labels outside [0, {C})")
    return Xv, yv


def _note_ignored(kw, info):
    if kw:
        info["ignored_kwargs"] = sorted(kw)


def _prototype_fn(P, scale=CLIP_LOGIT_SCALE):
    """logits = scale * l2n(X) @ l2n(P).T -- CLIP's cosine classifier."""
    Pn = l2n(P)

    def fn(X):
        return scale * (l2n(X) @ Pn.T)
    return fn


# --------------------------------------------------------------------------
# zero-shot reference
# --------------------------------------------------------------------------
def zero_shot(mu_txt, C=None, **kw) -> Scorer:
    """CLIP zero-shot classifier, logits = 100 * cos(f, t_c)."""
    mu_txt = np.asarray(mu_txt, dtype=np.float64)
    C = mu_txt.shape[0] if C is None else C
    return Scorer(_prototype_fn(mu_txt), C, "prototype", {"method": "zeroshot"},
                  prototypes=mu_txt)


# --------------------------------------------------------------------------
# GDA-CLIP (Wang et al., ICLR 2024)
# --------------------------------------------------------------------------
GDA_ALPHA_GRID = (0.0001, 0.001, 0.01, 0.1, 1.0, 10.0, 100.0)


def gda(mu_txt, Xs, ys, C, K, alpha=None, val=None,
        alpha_grid=GDA_ALPHA_GRID, priors=None, **kw) -> Scorer:
    """GDA-CLIP: Gaussian Discriminant Analysis + zero-shot logits.

    Faithful port of ``run()`` in ICLR24/main_few_shots.py::

        mus       = per-class mean of the support features
        center    = x - mu_{y(x)}                       (all N support samples)
        Sigma_hat = cov(center)                         (unbiased, ddof=1)
        cov_inv   = d * pinv((N-1) * Sigma_hat + tr(Sigma_hat) * I)   # KS estimator
        W         = mus @ cov_inv                        (C, d)
        b         = log(prior) - diag(mus @ cov_inv @ mus.T) / 2
        logits    = 100 * f @ mu_txt.T + alpha * (f @ W.T + b)

    ``pinv`` and the einsum orientation follow the official code exactly
    (``einsum('nd,dc->cn', mus, cov_inv)`` gives a (d, C) matrix, i.e. our
    ``W.T``).  ``prior`` is uniform 1/C in the official code.

    NOT VALIDATION-FREE in its official form
    ----------------------------------------
    alpha is grid-searched on a validation set (main_few_shots.py:67-75).
      * ``alpha=None``  -> official path, requires ``val=(Xv, yv)``; the grid is
        ``alpha_grid`` (the official list) and the winner is stored in
        ``info["alpha"]`` together with ``info["val_acc"]``.
      * ``alpha=<float>`` -> use the caller's value; nothing is held out.  This
        is the hook for validation-free selection (fixed constant, leave-one-out
        on the support set, ...) -- GDA itself provides none.

    K = 1 degeneracy
    ----------------
    With one shot per class every centred vector is exactly 0, so Sigma_hat = 0,
    the KS matrix is 0 and ``pinv(0) = 0``: W = 0 and b = log(1/C) is constant,
    i.e. GDA collapses to the zero-shot classifier.  That is the literal
    behaviour of the official formula on non-augmented features; we detect it
    and set ``info["degenerate"] = True``.  (The official pipeline hides this by
    extracting ``augment_epoch=10`` random augmentations per shot, which we
    cannot do from cached features.)
    """
    info = {"method": "gda"}
    _note_ignored(kw, info)
    mu_txt, Xs, ys = _check_inputs(mu_txt, Xs, ys, C, K, "gda")
    N, d = Xs.shape

    mus = np.stack([Xs[ys == c].mean(axis=0) for c in range(C)])       # (C, d)
    center = Xs - mus[ys]                                              # (N, d)

    # torch's `center_vecs.T.cov()` == numpy cov with ddof=1 over the N rows
    Z = center - center.mean(axis=0, keepdims=True)
    Sigma = (Z.T @ Z) / max(N - 1, 1)
    trS = float(np.trace(Sigma))
    degenerate = trS <= EPS
    if degenerate:                       # K == 1 (or identical shots)
        cov_inv = np.zeros((d, d))
    else:
        cov_inv = d * np.linalg.pinv((N - 1) * Sigma + trS * np.eye(d))
    info["degenerate"] = bool(degenerate)

    if priors is None:
        priors = np.full(C, 1.0 / C)
    priors = np.asarray(priors, dtype=np.float64)

    W = mus @ cov_inv                                                  # (C, d)
    b = np.log(priors) - np.einsum("cd,cd->c", W, mus) / 2.0           # (C,)

    def make_fn(a):
        def fn(X):
            return (CLIP_LOGIT_SCALE * (X @ mu_txt.T)) + a * (X @ W.T + b)
        return fn

    if alpha is None:
        v = _check_val(val, C, d, "gda")
        if v is None:
            raise ValueError(
                "gda(alpha=None) reproduces the OFFICIAL path, which grid "
                "searches alpha on a validation set: pass val=(Xv, yv). "
                "For a validation-free run pass an explicit alpha=<float> "
                "obtained without held-out data (see the docstring).")
        Xv, yv = v
        best = (-1.0, None)
        accs = {}
        for a in alpha_grid:
            acc = float((np.argmax(make_fn(float(a))(Xv), axis=1) == yv).mean())
            accs[float(a)] = acc
            if acc > best[0]:
                best = (acc, float(a))
        alpha = best[1]
        info.update(alpha=alpha, val_acc=best[0], val_grid=accs,
                    n_val=int(yv.size), validation_free=False)
    else:
        alpha = float(alpha)
        info.update(alpha=alpha, validation_free=True, alpha_source="caller")
        if val is not None:
            info["val_ignored"] = True      # an explicit alpha wins

    return Scorer(make_fn(alpha), C, "affine", info)


def gda_alpha_by_loo(mu_txt, Xs, ys, C, K, alpha_grid=GDA_ALPHA_GRID):
    """Pick GDA's alpha by leave-one-out on the SUPPORT set -- no held-out data.

    GDA as published is not validation-free (see ``gda``). This supplies the one
    missing hyper-parameter the same way this project's ``loo`` estimator picks
    the blending ratio, so GDA can be compared under a validation-free protocol
    instead of being disqualified from it.

    Approximation, stated plainly: only the held-out sample's own CLASS MEAN is
    refitted (mu_c^(-i) = (K*mu_c - x_i)/(K-1)); the shared covariance is left
    as fitted on all N samples. Refitting the d x d covariance N times would
    dominate the cost, and removing one of N samples moves it by O(1/N). At
    K = 1 there is nothing to hold out, so we fall back to alpha = 1.0.
    """
    mu_txt, Xs, ys = _check_inputs(mu_txt, Xs, ys, C, K, "gda_alpha_by_loo")
    if K < 2:
        return 1.0
    N, d = Xs.shape
    mus = np.stack([Xs[ys == c].mean(axis=0) for c in range(C)])
    center = Xs - mus[ys]
    Z = center - center.mean(axis=0, keepdims=True)
    Sigma = (Z.T @ Z) / max(N - 1, 1)
    trS = float(np.trace(Sigma))
    if trS <= EPS:
        return 1.0
    cov_inv = d * np.linalg.pinv((N - 1) * Sigma + trS * np.eye(d))
    priors = np.full(C, 1.0 / C)

    W = mus @ cov_inv                                        # (C, d)
    b = np.log(priors) - np.einsum("cd,cd->c", W, mus) / 2.0

    # leave-one-out own-class rows
    mus_loo = (K * mus[ys] - Xs) / (K - 1)                   # (N, d)
    W_loo = mus_loo @ cov_inv                                # (N, d)
    b_loo = np.log(priors[ys]) - np.einsum("nd,nd->n", W_loo, mus_loo) / 2.0

    zs = CLIP_LOGIT_SCALE * (Xs @ mu_txt.T)                  # (N, C)
    gda_full = Xs @ W.T + b                                  # (N, C)
    gda_own = np.einsum("nd,nd->n", Xs, W_loo) + b_loo       # (N,)
    rows = np.arange(N)

    best = (-1.0, 1.0)
    for a in alpha_grid:
        S = zs + float(a) * gda_full
        S[rows, ys] = zs[rows, ys] + float(a) * gda_own
        acc = float((np.argmax(S, axis=1) == ys).mean())
        if acc > best[0]:
            best = (acc, float(a))
    return best[1]


# --------------------------------------------------------------------------
# CLAP (Silva-Rodriguez et al., CVPR 2024)
# --------------------------------------------------------------------------
#: Norm of the *unnormalised* CLIP text embedding that CLAP uses as the anchor.
#: See the note in ``clap`` -- it cannot be recovered from L2-normalised caches.
CLAP_TEXT_SCALE = 10.0


def clap(mu_txt, Xs, ys, C, K, *, constraint=True, adaptive=False,
         text_scale=CLAP_TEXT_SCALE, epochs=300, lr=0.1, momentum=0.9,
         weight_decay=0.0, batch_size=256, warmup_epochs=1, warmup_lr=1e-5,
         logit_scale=CLIP_LOGIT_SCALE, seed=0, **kw) -> Scorer:
    """CLAP: zero-shot-initialised linear probe with a class-adaptive L2 anchor.

    Objective (Eq. 7/11-13 of the paper, ``zero_shot_constraint`` in the code)::

        min_W  CE(100 * cos(f, w_y))  +  mean_c  lambda_c * ||w_c - t_c||^2

    Hyper-parameters copied from the official config
    (configs/trainers/SGD_lr1e-1_B256_ep300.yaml + scripts/adapt.sh + dassl
    defaults), all fixed across datasets/shots/backbones by design:
        init         : W = t (zero-shot prototypes)     [INIT=ZS]
        constraint   : l2                               [CONSTRAINT=l2]
        optimiser    : SGD, momentum 0.9, weight decay 0
        lr           : 0.1, cosine decay over 300 epochs,
                       1 warm-up epoch at a constant 1e-5
        epochs       : 300, batch size 256
        temperature  : CLIP's, i.e. logits = 100 * cosine

    Lagrange multipliers.  ``init_lagrangian_multipliers`` sets

        lambda_c = mean over support samples of class c of the ZERO-SHOT softmax
                   probability of class c

    and the paper (Sec. 4.3, "performing only one iteration of the lambda
    update") keeps them fixed: ``outer_step`` is only called when the constraint
    string contains "adaptative", while every CLAP experiment in
    experiments/experiment_CLAP.txt uses ``CONSTRAINT=l2``.  So the default here
    is ``adaptive=False``.  ``adaptive=True`` enables the repo's PHR outer step
    after every epoch: ``x = lambda + rho * h``, ``lambda <- max(x, 0)``,
    ``rho <- h`` with ``h_c = ||w_c - t_c||^2`` (rho starts at 0, so the first
    outer step leaves lambda unchanged -- as in the code).

    ``constraint=False`` gives the paper's ZS-LP ablation (same schedule, no
    penalty).

    KNOWN DEVIATIONS (see also the module docstring)
    ------------------------------------------------
    1. ``text_scale``.  The official anchors ``t_c`` are *unnormalised* CLIP text
       embeddings (‖t_c‖ = s ~ 10); the probe is trained in that space and only
       normalised inside the forward pass.  Writing w = s*v, the dynamics are
       equivalent to a normalised-space probe with learning rate eta/s^2 and a
       penalty weighted by s^2 -- so s controls the CE/penalty balance and
       cannot be dropped.  Cached features only give us t_c/‖t_c‖, so we rebuild
       the anchor as ``text_scale * mu_txt`` and expose the scale.  s = 1 makes
       the penalty ~100x weaker than official (CLAP -> ZS-LP).
    2. No data augmentation.  The official run extracts 20 augmented views per
       shot and each epoch consumes ``len(train_loader)`` batches of 256 drawn
       from that pool; here one epoch is one shuffled pass over the K*C clean
       features with the same batch size and the same number of steps
       (``N // 256`` batches, or 1 batch when N < 256, matching dassl's
       ``drop_last``).
    3. The paper also states the prototypes are re-normalised after every update;
       the released code does not do this (it normalises only in the forward),
       and we follow the code.
    """
    info = {"method": "clap"}
    _note_ignored(kw, info)
    mu_txt, Xs, ys = _check_inputs(mu_txt, Xs, ys, C, K, "clap")
    N, d = Xs.shape
    s = float(text_scale)

    dt = _dtype()
    Xt = _T(Xs, dtype=dt)
    yt = _T(ys, dtype=torch.long)
    T = _T(s * mu_txt, dtype=dt)          # anchors, ‖t_c‖ = s

    # ---- lambda_c: per-class mean zero-shot softmax score on the support set
    zs_logits = logit_scale * (Xt @ F.normalize(T, dim=-1).t())
    p = torch.softmax(zs_logits, dim=-1)
    onehot = F.one_hot(yt, C).to(dt)
    lam = (torch.diag(p.t() @ onehot) / onehot.sum(0)).detach()        # (C,)
    rho = torch.zeros_like(lam)
    info["lambda_init"] = lam.cpu().numpy().copy()

    W = torch.nn.Parameter(T.clone())
    loss = torch.zeros(())                   # epochs=0 -> report the init
    opt = torch.optim.SGD([W], lr=lr, momentum=momentum,
                          weight_decay=weight_decay)
    rng = np.random.default_rng(seed)
    n_batches = N // batch_size if N >= batch_size else 1

    for ep in range(epochs):
        cur_lr = (warmup_lr if ep < warmup_epochs
                  else lr * (1.0 + math.cos(math.pi * ep / epochs)) / 2.0)
        for g in opt.param_groups:
            g["lr"] = cur_lr

        perm = torch.as_tensor(rng.permutation(N))
        for b in range(n_batches):
            idx = perm[b * batch_size:(b + 1) * batch_size]
            logits = logit_scale * (Xt[idx] @ F.normalize(W, dim=-1).t())
            loss = F.cross_entropy(logits, yt[idx])
            if constraint:
                loss = loss + torch.mean(lam * (W - T).pow(2).sum(-1))
            opt.zero_grad()
            loss.backward()
            opt.step()

        if constraint and adaptive:      # repo's "l2_adaptative" outer step
            with torch.no_grad():
                h = (W - T).pow(2).sum(-1)
                x = lam + rho * h
                lam = torch.where(x >= 0, x, torch.zeros_like(x)).clone()
                rho = h.clone()

    P = W.detach().cpu().numpy()
    info.update(text_scale=s, epochs=epochs, lr=lr, batch_size=batch_size,
                n_batches_per_epoch=n_batches, constraint=bool(constraint),
                adaptive=bool(adaptive), validation_free=True,
                lambda_final=lam.cpu().numpy().copy(),
                final_loss=float(loss.detach()))
    return Scorer(_prototype_fn(P, logit_scale), C, "prototype", info,
                  prototypes=P)


# --------------------------------------------------------------------------
# LP++ (Huang et al., CVPR 2024)
# --------------------------------------------------------------------------
def lp_plus_plus(mu_txt, Xs, ys, C, K, *, epochs=300, val=None,
                 accumulate_alpha_grad=True, alpha_update_every=10,
                 momentum=0.9, seed=0, **kw) -> Scorer:
    """LP++: linear probe + per-class text blending, all step sizes from
    Lipschitz constants (no hyper-parameter search).

    Faithful port of ``LinearProbe_P2.forward`` in
    FewShot-CLIP-Strong-Baseline/methods/linear_probe_p2.py::

        logits = X @ W.T + b  +  alpha_c * (X @ t_c)

    Block-coordinate majorise-minimise step sizes (their Eqs. / helper fns):
        lr_w     = 4 * N / lambda_max(F^T F)                [calculate_lr_w]
        lr_alpha = N / (4 * max_c sum_i (f_i . t_c)^2)      [calculate_lr_alpha]
    Initialisation:
        W  = per-class SUM of the support features -- ``compute_centroids``
             returns ``one_hot.bmm(z_s)`` with the ``/ counts`` line commented
             out in the official code, so it is K * class-mean, not the mean.
        b  = PyTorch's nn.Linear default, U(-1/sqrt(d), +1/sqrt(d)) -- the
             official code never overwrites it, so it is *random*; we reproduce
             it with a seeded generator (``seed``).
        alpha = mean_c [ 250/K * (K * mean_{i in c} f_i . t_c) ]
              = 250 * mean_c mean_{i in c} (f_i . t_c)      [calculate_init_alpha]
              (the K's cancel; a single scalar broadcast to all classes)
    Optimisation: full-batch, ``epochs=300`` (configs/base.yaml train_epoch),
    SGD(momentum=0.9, lr=lr_w) on (W, b); alpha updated by plain gradient
    descent every 10 epochs with ``alpha -= lr_alpha * alpha.grad``.

    Two faithful-but-surprising details, both kept:
      * ``optimizer.zero_grad()`` only covers (W, b), so ``alpha.grad``
        ACCUMULATES over all epochs and the 10-epoch update applies the running
        sum of gradients.  Set ``accumulate_alpha_grad=False`` to zero it.
      * alpha is a single shared scalar at initialisation but is updated as a
        (1, C) vector, so the classes drift apart during training.

    Validation
    ----------
    The algorithm needs no validation set, but the official code evaluates a
    separate K-shot validation split every epoch and reports the test accuracy
    of the best-validation epoch.  Default here: ``val=None`` -> the model after
    the last epoch (fully validation-free).  Passing ``val=(Xv, yv)`` reproduces
    the official epoch selection (``info["best_epoch"]``).

    Other deviations: the official features are one random augmentation per shot
    and the head is trained in fp16; we use the clean cached features in float64.
    """
    info = {"method": "lp++"}
    _note_ignored(kw, info)
    mu_txt, Xs, ys = _check_inputs(mu_txt, Xs, ys, C, K, "lp_plus_plus")
    N, d = Xs.shape
    v = _check_val(val, C, d, "lp_plus_plus")

    dt = _dtype()
    Xt = _T(Xs, dtype=dt)
    yt = _T(ys, dtype=torch.long)
    T = _T(mu_txt.T.copy(), dtype=dt)          # (d, C), normalised

    # ---- step sizes from the Lipschitz constants
    ff_t = (Xt.t() @ Xt).cpu().numpy()
    max_eigen = float(np.linalg.eigvalsh(ff_t)[-1])
    lr_w = 4.0 * N / max_eigen

    ftT = Xt @ T                                            # (N, C)
    max_sum = float(torch.max(torch.sum(ftT ** 2, dim=0)))
    lr_alpha = N / (max_sum * 4.0)

    # ---- initialisation
    onehot = F.one_hot(yt, C).to(dt)                        # (N, C)
    alpha_tilde = (onehot * ftT).sum(0) / onehot.sum(0)     # mean_{i in c} f_i.t_c
    alpha_init = float(torch.mean(250.0 / K * (alpha_tilde * K)))

    W = torch.nn.Parameter((onehot.t() @ Xt).clone())       # (C, d) = SUM, not mean
    g = torch.Generator().manual_seed(int(seed))
    bound = 1.0 / math.sqrt(d)
    b = torch.nn.Parameter(
        torch.empty(C, dtype=dt).uniform_(-bound, bound, generator=g)
        .to(_device()))
    info["b_init"] = b.detach().cpu().numpy().copy()
    alpha = torch.full((1, C), alpha_init, dtype=dt,
                       device=_device(), requires_grad=True)

    opt = torch.optim.SGD([W, b], lr=lr_w, momentum=momentum)

    def logits_of(X, W_, b_, a_):
        return X @ W_.t() + b_ + a_ * (X @ T)

    Xv = _T(v[0], dtype=dt) if v is not None else None
    loss = torch.zeros(())                   # epochs=0 -> report the init
    best = (-1.0, -1, (W.detach().clone(), b.detach().clone(),
                       alpha.detach().clone()))
    for ep in range(epochs):
        logits = logits_of(Xt, W, b, alpha)
        loss = F.cross_entropy(logits, yt)
        opt.zero_grad()                       # NOTE: does not touch alpha.grad
        loss.backward()
        opt.step()
        if (ep + 1) % alpha_update_every == 0:
            with torch.no_grad():
                alpha -= lr_alpha * alpha.grad
            if not accumulate_alpha_grad:
                alpha.grad = None

        if Xv is not None:
            with torch.no_grad():
                acc_val = float((torch.argmax(logits_of(Xv, W, b, alpha),
                                              dim=1).cpu().numpy() == v[1]).mean())
            if acc_val >= best[0]:            # ">=" as in the official code
                best = (acc_val, ep, (W.detach().clone(), b.detach().clone(),
                                      alpha.detach().clone()))

    if Xv is not None:
        Wf, bf, af = best[2]
        info.update(best_epoch=best[1], val_acc=best[0], n_val=int(v[1].size),
                    validation_free=False, epoch_selection="official-val")
    else:
        Wf, bf, af = W.detach(), b.detach(), alpha.detach()
        info.update(validation_free=True, epoch_selection="last")

    Wn, bn, an = Wf.cpu().numpy(), bf.cpu().numpy(), af.cpu().numpy().ravel()
    Tn = mu_txt.copy()

    def fn(X):
        return X @ Wn.T + bn + an * (X @ Tn.T)

    info.update(lr_w=lr_w, lr_alpha=lr_alpha, alpha_init=alpha_init,
                alpha_final=an.copy(), epochs=epochs,
                final_loss=float(loss.detach()))
    return Scorer(fn, C, "affine", info)


# --------------------------------------------------------------------------
# HOSO-Adapter (Vorster et al., CVPR 2026, arXiv:2603.04341) -- no public code
# --------------------------------------------------------------------------
def hoso(mu_txt, Xs, ys, C, K, *, epochs=200, lr=0.002, momentum=0.9,
         weight_decay=5e-4, batch_size=32, alpha_lr=0.1, alpha_momentum=0.0,
         reduction=4, logit_scale=CLIP_LOGIT_SCALE, seed=0,
         aug_views=None, **kw) -> Scorer:
    """HOSO-Adapter: CLIP-Adapter whose blending ratio is fitted on a
    hold-one-shot-out cache.

    Re-implemented from arXiv:2603.04341 (no code released).  Model, Eq. (4)-(5)::

        v_hat = (1 - a) * v + a * g_psi(v),   a = sigmoid(a_logit) * 0.8 + 0.1
        logits = 100 * cos(v_hat, t_c)

    ``g_psi`` is CLIP-Adapter's bottleneck MLP (Sec. 5.2: "reduction factor of 4
    and ReLU activations"), i.e. Linear(d, d/4, bias=False) - ReLU -
    Linear(d/4, d, bias=False) - ReLU, matching Gao et al.'s released module.

    Decoupled optimisation (Sec. 4 + Suppl. D):
      * one shot per class is moved into a hold-out cache C and REMOVED from the
        training set (Suppl. Table S2: "remove cached samples" is the best
        configuration); the adapter trains on the remaining (K-1) shots,
      * adapter: SGD(lr=0.002, momentum=0.9, weight_decay=5e-4), cosine
        annealing, 200 epochs, batch size 32,
      * a_logit: separate SGD(lr=0.1), initialised so that a = 0.5, updated once
        per epoch on the cache ("Updating the ratio at each epoch", Suppl. D).
    The two objectives never share gradients: the adapter step uses a detached
    ratio and the ratio step uses the adapter's current (frozen) parameters.

    K = 1 raises :class:`NotApplicable` -- holding one shot out leaves nothing
    to train the adapter on (the paper only evaluates K in {2, 4, 8, 16}).

    DEVIATIONS: no data augmentation (the paper uses random resized crops and
    flips, which need images); the paper does not state a momentum for the ratio
    optimiser, so we use plain SGD (``alpha_momentum=0.0``); the adapter runs on
    the L2-normalised cached features, consistent with the paper's Eq. (2)
    ("all embeddings are l2-normalised") though CLIP-Adapter itself adapts the
    unnormalised feature.
    """
    info = {"method": "hoso"}
    _note_ignored(kw, info)
    mu_txt, Xs, ys = _check_inputs(mu_txt, Xs, ys, C, K, "hoso")
    if K < 2:
        raise NotApplicable(
            "HOSO holds one shot per class out to fit the blending ratio and "
            "trains the adapter on the remaining K-1 shots: it is undefined at "
            "K=1 (the paper evaluates K in {2,4,8,16}).")
    N, d = Xs.shape

    # ---- hold-one-shot-out split
    rng = np.random.default_rng(seed)
    cache_idx = np.array([rng.choice(np.flatnonzero(ys == c)) for c in range(C)])
    mask = np.ones(N, dtype=bool)
    mask[cache_idx] = False
    Xtr, ytr = Xs[mask], ys[mask]
    Xca, yca = Xs[cache_idx], ys[cache_idx]

    dt = _dtype()
    # Optional augmentation (the paper trains on random resized crops + flips):
    # aug_views is (N, V, d) aligned with Xs rows; each epoch every training
    # sample is replaced by one of its V augmented views (fresh draw per
    # epoch). The hold-one-shot-out cache keeps the un-augmented features, as
    # evaluation-time features are un-augmented too.
    Xtr_views_t = None
    if aug_views is not None:
        av = np.asarray(aug_views)
        assert av.shape[0] == N and av.ndim == 3, av.shape
        Xtr_views_t = _T(av[mask], dtype=dt)          # (n_tr, V, d)
        info["aug_views"] = int(av.shape[1])
    Xtr_t = _T(Xtr, dtype=dt)
    ytr_t = _T(ytr, dtype=torch.long)
    Xca_t = _T(Xca, dtype=dt)
    yca_t = _T(yca, dtype=torch.long)
    T = _T(mu_txt, dtype=dt)

    # ---- CLIP-Adapter bottleneck MLP, PyTorch default init with a seeded rng
    hidden = max(1, d // reduction)
    adapter = torch.nn.Sequential(
        torch.nn.Linear(d, hidden, bias=False),
        torch.nn.ReLU(),
        torch.nn.Linear(hidden, d, bias=False),
        torch.nn.ReLU(),
    ).to(dt)
    g = torch.Generator().manual_seed(int(seed))
    with torch.no_grad():
        for m in adapter:
            if isinstance(m, torch.nn.Linear):
                bnd = 1.0 / math.sqrt(m.weight.shape[1])
                m.weight.uniform_(-bnd, bnd, generator=g)
    # seed the init on CPU (so the draw is device-independent), then move
    adapter = adapter.to(_device())

    a_logit = torch.zeros(1, dtype=dt, requires_grad=True,
                          device=_device())            # -> alpha = 0.5

    def ratio(x):
        return torch.sigmoid(x) * 0.8 + 0.1

    def forward(X, a):
        v = (1.0 - a) * X + a * adapter(X)
        return logit_scale * (F.normalize(v, dim=-1) @ T.t())

    opt_psi = torch.optim.SGD(adapter.parameters(), lr=lr, momentum=momentum,
                              weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt_psi, T_max=epochs)
    opt_a = torch.optim.SGD([a_logit], lr=alpha_lr, momentum=alpha_momentum)

    n_tr = Xtr_t.shape[0]
    loss = loss_a = torch.zeros(())          # epochs=0 -> report the init
    alpha_trace = []
    for ep in range(epochs):
        perm = torch.as_tensor(rng.permutation(n_tr))
        if Xtr_views_t is not None:
            vsel = torch.as_tensor(
                rng.integers(0, Xtr_views_t.shape[1], n_tr))
            Xep = Xtr_views_t[torch.arange(n_tr), vsel]
        else:
            Xep = Xtr_t
        for b in range(math.ceil(n_tr / batch_size)):
            idx = perm[b * batch_size:(b + 1) * batch_size]
            loss = F.cross_entropy(forward(Xep[idx], ratio(a_logit).detach()),
                                   ytr_t[idx])
            opt_psi.zero_grad()
            loss.backward()
            opt_psi.step()
        sched.step()

        # ---- ratio step on the hold-one-shot-out cache (adapter frozen)
        loss_a = F.cross_entropy(forward(Xca_t, ratio(a_logit)), yca_t)
        opt_a.zero_grad()
        opt_psi.zero_grad()
        loss_a.backward()
        opt_a.step()
        opt_psi.zero_grad()              # discard grads leaked into the adapter
        alpha_trace.append(float(ratio(a_logit.detach())))

    a_final = float(ratio(a_logit.detach()))
    Tn = mu_txt.copy()

    def fn(X):
        with torch.no_grad():
            Xb = _T(X, dtype=dt)
            v = (1.0 - a_final) * Xb + a_final * adapter(Xb)
            v = F.normalize(v, dim=-1).cpu().numpy()
        return logit_scale * (v @ Tn.T)

    info.update(alpha=a_final, alpha_trace=np.asarray(alpha_trace),
                cache_idx=cache_idx, n_train=int(n_tr), epochs=epochs,
                validation_free=True, final_loss=float(loss.detach()),
                cache_loss=float(loss_a.detach()))
    return Scorer(fn, C, "adapter", info)

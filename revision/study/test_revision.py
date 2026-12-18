"""Exact checks for the inverse frontier, policy budgets and chronology."""

import itertools
import unittest

import numpy as np
import torch
from contrasts import labels, limit_changes, panel_rows, retain_low_margin
from dated import draws, query_weights, summarize
from frontier import histogram, intercept, lower_from_intercept, needed
from fixed_threshold import lower_limit, sufficient
from measure import lower


def primal_inverse(p, mass, budget):
    # Spend a budget of negative flips on the lowest-cost mistakes.
    left = float(budget)
    error = 0
    for price, size in sorted(zip(p, mass)):
        if price == 0:
            error += size
        else:
            use = min(size, left / price)
            error += use
            left = max(0.0, left - price * use)
    return max(0.0, 1 - error)


class RevisionChecks(unittest.TestCase):
    def test_fixed_threshold_counts_and_concavity(self):
        rng = np.random.default_rng(28)
        bits = rng.integers(2, size=(33, 47)).astype(bool)
        full, clipped, lost = sufficient(bits, 47)
        self.assertEqual(full, int(bits[16].sum()))
        self.assertEqual(clipped, sum(min(7, col[:16].sum()) for col in bits.T))
        self.assertEqual(lost, sum((x & ~y).sum() for x, y in zip(bits[:16], bits[17:])))
        # Every row represents one possible pair of complementary histories.
        p = np.arange(5) / 4
        options = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
        for t in p:
            for subset in itertools.combinations_with_replacement(range(4), 3):
                means = options[list(subset)].mean(1)
                self.assertLessEqual(
                    np.minimum(means, t).mean(), min(means.mean(), t) + 1e-13
                )

    def test_product_bound(self):
        # Unequal independent two-point laws. Enumerate every sample.
        probs = np.array([0.1, 0.32, 0.44, 0.67, 0.85, 0.91])
        outcomes = np.array(list(itertools.product([0, 1], repeat=6)))
        mass = np.where(outcomes == 1, probs, 1 - probs).prod(1)
        z = np.where(outcomes == 1, 1.0, -16 / 7)
        mu = mass @ z.mean(1)
        for alpha in (0.05, 0.25, 0.5):
            values = np.array([lower_limit(row, alpha=alpha) for row in z])
            self.assertLessEqual(mass[values > mu].sum(), alpha + 1e-13)
            reference = (np.prod(1 + 0.3 * z, axis=1) * alpha) ** (1 / 6)
            np.testing.assert_allclose(values, (reference - 1) / 0.3, atol=2e-13)

    def test_all_panels_inverse(self):
        # All four-image panels on the 1/3 grid, including p=0 and 1.
        f = np.array(list(itertools.product(range(4), repeat=4)))
        c = intercept(histogram(f, 3) / 4)
        for n in np.arange(25) / 24:
            truth = [primal_inverse(row / 3, [0.25] * 4, n) for row in f]
            np.testing.assert_allclose(needed(c, n), truth, atol=2e-13)
        for a in np.arange(17) / 16:
            actual = lower_from_intercept(c, a)
            truth = lower(f, 3, np.full(len(f), a))
            np.testing.assert_allclose(actual, truth, atol=2e-13)

    def test_weighted_pooled_inverse(self):
        rng = np.random.default_rng(137)
        for h in [2, 4, 8, 16, 64]:
            grid = np.arange(h + 1) / h
            for _ in range(30):
                mass = rng.dirichlet(np.ones(h + 1))
                for n in [0, 0.012, 0.164, 0.5, 1]:
                    a = needed(intercept(mass), n)[0]
                    self.assertAlmostEqual(primal_inverse(grid, mass, n), a)
                    self.assertLessEqual(
                        lower_from_intercept(intercept(mass), a)[0], n + 1.0e-12
                    )
        # The pooled lower bound and mean of per-union bounds can differ.
        c = intercept(np.array([[0, 0, 1], [1, 0, 0]]))
        self.assertEqual(lower_from_intercept(c.mean(0), 0.5), 0)
        self.assertEqual(lower_from_intercept(c, 0.5).mean(), 0.25)

    def test_monotonicity_and_edit_budget(self):
        rng = np.random.default_rng(5)
        for ints in [False, True]:
            w = rng.normal(size=(65, 5, 13))
            z = rng.normal(size=(27, 13))
            if ints:
                w = np.rint(w)
                z = np.rint(z)
            x, y = torch.tensor(w), torch.tensor(z)
            b, f, m, margin, gaps = labels(y, x, 13)
            s = w @ z.T
            np.testing.assert_array_equal(s[:-1].argmax(1), b)
            np.testing.assert_array_equal(s[-1].argmax(0), f)
            np.testing.assert_array_equal((3 * s[-1] + s[:-1]).argmax(1), m)
            edited = limit_changes(b[:16], f, m[:16], gaps)
            np.testing.assert_array_equal(
                (edited != b[:16]).sum(1), (m[:16] != b[:16]).sum(1)
            )
            np.testing.assert_array_equal((edited == f) | (edited == b[:16]), True)
            for j in range(16):
                idx = b[j] != f
                retained = gaps[j, idx & (edited[j] == b[j])]
                changed = gaps[j, idx & (edited[j] != b[j])]
                if len(retained) and len(changed):
                    self.assertLessEqual(retained.max(), changed.min())
            idx = retain_low_margin(margin, 25)
            self.assertEqual(idx.sum(), 6)
            self.assertLessEqual(margin[idx].max(), margin[~idx].min())
            # This is the pointwise property behind monotone negative flips.
            previous = f == b
            for i in range(1, 17):
                pred = (i * s[:-1] + (16 - i) * s[-1]).argmax(1)
                ok = pred == b
                self.assertFalse((previous & ~ok).any())
                previous = ok

    def test_panel(self):
        g = np.random.default_rng(78)
        old, mix = g.integers(2, size=(2, 64, 23)).astype(bool)
        for h, _o, _a, n, swap, bound, i, b, v in panel_rows(old, mix):
            h = int(h)
            brute = np.mean([(x & ~y).mean() for x in old[:h] for y in mix[:h]])
            self.assertAlmostEqual(100 * brute, swap)
            self.assertAlmostEqual(n, 100 * (old[:h] & ~mix[:h]).mean())
            self.assertAlmostEqual(i, swap - n)
            self.assertAlmostEqual(b, bound - n)
            self.assertLessEqual(i, v + 1.0e-10)
        copy = panel_rows(old, old)
        np.testing.assert_allclose(copy[:, 6], copy[:, 8], atol=1.0e-12)
        self.assertTrue((copy[:, 3] == 0).all())

    def test_temporal_sample_and_metrics(self):
        y = np.tile(np.repeat(np.arange(3), 6), 3)
        time = np.repeat([2010, 2011, 2012], 18)
        train = time > 2010
        u, r = draws(train, time, y, [2011, 2012], 4, 42)
        self.assertTrue(np.all(time[u[:, :, :4]] == 2011))
        self.assertTrue(np.all(time[u[:, :, 4:]] == 2012))
        self.assertTrue((r[:, :, :, None] == u[:, :, None, :]).any(-1).all())
        q = np.array([0, 1, 1])
        mask = query_weights(q, np.array([1, 1, 2]), 1)
        np.testing.assert_allclose(mask["balanced"], [0.5, 0.25, 0.25])
        np.testing.assert_allclose(mask["past"], [0.5, 0.5, 0])
        pred = {k: np.array([[1, 1, 1]]) for k in ["refit", "mix10", "mix25", "mix50"]}
        pred["old"] = np.array([[0, 0, 1]])
        result = summarize(pred, q, mask["archive"])
        self.assertAlmostEqual(result["negative_mix25"][0], 100 / 3)
        self.assertAlmostEqual(result["positive_refit"][0], 100 / 3)


if __name__ == "__main__":
    unittest.main()

"""Small exact tests. Does not require cached features or a GPU."""

import itertools
import unittest

import numpy as np
import torch
from experiment import compress, gda, predict, ridge, sample
from measure import lower


class Checks(unittest.TestCase):
    def test_all_small_panels(self):
        # All p vectors on a 4-image, 3-history grid and all integer budgets.
        f = np.array(list(itertools.product(range(4), repeat=4)))
        p = f / 3
        for b in range(5):
            losses = np.array(
                [
                    p[:, where].sum(1) / 4
                    for where in itertools.combinations(range(4), b)
                ]
            )
            expected = losses.min(0)
            actual = lower(f, 3, np.full(len(f), 1 - b / 4))
            dual = np.max(
                [
                    np.minimum(p, t).mean(1) - t * (1 - b / 4)
                    for t in [0, 1 / 3, 2 / 3, 1]
                ],
                0,
            )
            np.testing.assert_allclose(actual, expected, atol=1e-12)
            np.testing.assert_allclose(actual, dual, atol=1e-12)
        # Fractional expected accuracy is allowed.
        np.testing.assert_allclose(
            lower(np.array([[0, 1, 2, 3]]), 3, np.array([0.375])), [1 / 6]
        )

    def test_split(self):
        pool = [np.arange(c * 11, (c + 1) * 11) for c in range(4)]
        u, j = sample(pool, 4, 16, 987)
        self.assertEqual(len(set(u.ravel())), 32)
        for h in range(0, 16, 2):
            for c in range(len(pool)):
                self.assertEqual(sorted(j[h : h + 2, c].ravel()), list(range(8)))

    def test_covariance(self):
        g = np.random.default_rng(44)
        for h in [2, 4, 16]:
            old, new = g.integers(2, size=(2, h, 55))
            mat = (old * (1 - new)).mean()
            p = old.mean(0)
            q = new.mean(0)
            brute = np.mean([np.mean(a * (1 - b)) for a in old for b in new])
            self.assertAlmostEqual(brute, np.mean(p * (1 - q)))
            self.assertAlmostEqual(brute - mat, np.mean((old - p) * (new - q)))
            self.assertGreaterEqual(
                brute + 1e-10, lower(old.sum(0)[None], h, np.array([q.mean()]))[0]
            )
            self.assertLessEqual(brute - mat, np.mean(p * (1 - p)) + 1e-10)

    def test_fits(self):
        rng = np.random.default_rng(62)
        for c, k, d in [(5, 2, 16), (4, 6, 9)]:
            t = rng.normal(size=(c, d))
            y = np.eye(c).repeat(k, 0)
            s = rng.normal(size=(2, c, k, d))
            w = ridge(torch.tensor(s), torch.tensor(t)).numpy()
            a, b = gda(torch.tensor(s), torch.tensor(t))
            for j in range(2):
                x = s[j].reshape(-1, d)
                expected = np.linalg.solve(x.T @ x + np.eye(d), x.T @ y + t.T)
                np.testing.assert_allclose(w[j], expected.T, atol=1e-10)
                mu = s[j].mean(1)
                cov = np.cov((x - y @ mu).T)
                iv = d * np.linalg.pinv((len(x) - 1) * cov + np.trace(cov) * np.eye(d))
                np.testing.assert_allclose(a[j], mu @ iv + 100 * t, atol=1e-10)
                np.testing.assert_allclose(
                    b[j, :, 0], -0.5 * np.sum(mu * (mu @ iv), 1), atol=1e-10
                )

    def test_bits(self):
        rng = np.random.default_rng(34)
        w, z = rng.normal(size=(5, 4, 7)), rng.normal(size=(27, 7))
        y = rng.integers(4, size=27)
        result = predict(
            torch.tensor(z), torch.tensor(y), torch.tensor(w), [10, 25, 50], chunk=6
        )
        rows, names = compress(result, 4, [10, 25, 50])
        counts = dict(zip(names, rows))
        old = (z @ w[:-1].transpose(0, 2, 1)).argmax(-1) == y
        np.testing.assert_array_equal(counts["old"], old.sum(0))
        for a in [10, 25, 50]:
            new = np.stack(
                [
                    (z @ ((a * x + (100 - a) * w[-1]) / 100).T).argmax(-1) == y
                    for x in w[:-1]
                ]
            )
            np.testing.assert_array_equal(counts["correct" + str(a)], new.sum(0))
            np.testing.assert_array_equal(counts["lost" + str(a)], (old & ~new).sum(0))


if __name__ == "__main__":
    unittest.main()

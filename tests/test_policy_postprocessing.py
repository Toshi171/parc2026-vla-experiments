"""CPU-only behavior checks with a deterministic fake policy; no model loading."""
import importlib.util
from pathlib import Path
import unittest
import numpy as np
import torch

spec = importlib.util.spec_from_file_location("portfolio_policy", Path(__file__).resolve().parents[1] / "inference/policy.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
MyPolicy = module.MyPolicy


class FakeModel:
    class config:
        chunk_size = 50
        max_action_dim = 7

    def __init__(self):
        self.calls = 0

    def reset(self):
        pass

    def predict_action_chunk(self, batch, noise=None):
        self.calls += 1
        action = torch.full((1, 50, 7), -.4 if self.calls == 1 else .4)
        action[0, :, 6] = torch.tensor([-1., 1.] * 25)
        return action


def fake_policy():
    p = MyPolicy.__new__(MyPolicy)
    p._torch = torch
    p.policy = FakeModel()
    p.EXEC_N, p.SAVGOL_W = 10, 11
    p.NOISE_PRIOR_W = p.TEMPORAL_ENSEMBLE_M = 0
    p._buffer, p._chunk_history = [], []
    p._savgol_H = p._savgol_coeffs(11, 2)
    p.pre = p.post = lambda x: x
    p._make_batch = lambda obs: {}
    p.reset()
    return p


class PostprocessingTests(unittest.TestCase):
    def test_replanning_context_and_gripper(self):
        p = fake_policy()
        first = np.stack([p.get_action({}) for _ in range(10)])
        self.assertEqual(p.policy.calls, 1)
        # First 10 samples are shorter than window 11: no filtering occurs.
        np.testing.assert_allclose(first[:, :6], -.4)
        p.get_action({})
        self.assertEqual(p.policy.calls, 2)
        second = np.stack([p._last_action] + [p.get_action({}) for _ in range(9)])
        self.assertFalse(np.allclose(second[:, :6], .4))
        np.testing.assert_array_equal(second[:, 6], [-1, 1] * 5)
        self.assertTrue(np.isfinite(second).all())
        self.assertLessEqual(abs(second).max(), 1)

    def test_reset_clears_context_and_fallback(self):
        p = fake_policy()
        p.get_action({})
        p._buffer = [np.full(7, np.nan)]
        previous = p._last_action.copy()
        np.testing.assert_array_equal(p.get_action({}), previous)
        p.reset("new instruction")
        self.assertEqual(p._buffer, [])
        self.assertEqual(p._savgol_ctx.shape, (0, 6))
        self.assertEqual(p._step, 0)

    def test_polynomial_preservation(self):
        p = fake_policy()
        x = np.arange(30, dtype=float)
        y = 2 + .2 * x + .03 * x*x
        np.testing.assert_allclose(p._savgol_filter_1d(y), y, atol=1e-10)


if __name__ == "__main__":
    unittest.main()

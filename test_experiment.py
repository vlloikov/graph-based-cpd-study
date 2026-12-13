import unittest
import numpy as np
from experiment import stream, scores, trajectory, first_alarms, ENDPOINTS, HALF, T

class ExperimentTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(42)

    def test_stream_shape(self):
        self.assertEqual(stream(self.rng, "null").shape, (T, 2))

    def test_scores_invariant_to_window_half_swap(self):
        w = stream(self.rng, "mixture_pm0.95")[:2 * HALF]
        np.testing.assert_allclose(scores(w), scores(np.concatenate((w[HALF:], w[:HALF]))))

    def test_no_future_information(self):
        x = stream(self.rng, "rho_0.9")
        t = 260
        y = np.vstack((x[:t], self.rng.normal(size=(T-t, 2))))
        np.testing.assert_allclose(trajectory(x)[ENDPOINTS <= t], trajectory(y)[ENDPOINTS <= t])

    def test_first_alarm_and_strict_threshold(self):
        v = np.zeros((len(ENDPOINTS), 3))
        v[0, 0] = 0.5
        v[1, 0] = 0.6
        v[2, 1] = 0.7
        np.testing.assert_array_equal(first_alarms(v, np.array([0.5]*3)), [ENDPOINTS[1], ENDPOINTS[2], -1])

if __name__ == "__main__":
    unittest.main()

import unittest

from aimegenbench.reward_search import average_precision, random_box_search


class RewardSearchTests(unittest.TestCase):
    def test_tied_scores(self):
        self.assertAlmostEqual(average_precision([3, 3, 1], [1, 0, 1]), 7 / 12)

    def test_seeded_search(self):
        args = ([[0], [1], [2]], [0, 0, 1], [(-1, 1)])
        weights, score = random_box_search(*args, trials=20, seed=9)
        self.assertGreater(weights[0], 0)
        self.assertEqual(score, 1)
        self.assertEqual(random_box_search(*args, trials=20, seed=9), (weights, score))

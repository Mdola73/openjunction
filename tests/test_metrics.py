import numpy as np
from openjunction.metrics import clip_level, evaluate


def test_clip_vote_averages_probabilities():
    clips = ["a", "a", "a", "b"]
    probs = [[0.6, 0.3, 0.1], [0.1, 0.8, 0.1], [0.1, 0.8, 0.1], [0, 0, 1]]
    ids, pred, truth = clip_level(clips, probs, [1, 1, 1, 2])
    assert ids == ["a", "b"] and pred == [1, 2] and truth == [1, 2]


def test_perfect_scores():
    r = evaluate(["a", "b", "c"], np.eye(3).tolist(), [0, 1, 2])
    assert r["clip"]["macro_f1"] == 1.0 and r["clip"]["light_heavy_swaps"] == 0


def test_light_heavy_swap_counted():
    r = evaluate(["a", "b"], [[0, 0, 1], [1, 0, 0]], [0, 2])
    assert r["clip"]["light_heavy_swaps"] == 2

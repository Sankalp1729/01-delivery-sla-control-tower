import numpy as np

from tower.review_quotas import queue


def test_review_queue_is_exact_with_stable_ties():
    result = queue(np.array([1, 0, 1, 0, 0]), np.array([.5, .5, .5, .1, .2]), .4)
    assert result["reviews"] == 2
    assert result["captured_late"] == 1
    assert result["recall"] == result["precision"] == .5

import numpy as np

from rag.search import VectorIndex, fuse


def test_vector_index_sums_the_best_match_of_each_word():
    # Page 7 matches both words; page 3 matches one of them twice.
    index = VectorIndex(np.array([7, 3, 7, 3]), np.array([[1, 0], [1, 0], [0, 1], [1, 0]], dtype=float))
    assert index.top(np.array([[1, 0], [0, 1]]), 2) == [7, 3]
    assert index.top(np.array([[1, 0]]), 1) == [3]  # a tie goes to the earlier page


def test_fuse_rewards_agreement():
    assert fuse([[1, 2], [3, 2]], [1, 1])[0] == 2
    assert fuse([[1, 2], [2, 1]], [2, 1])[0] == 1

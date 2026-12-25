import math

import pandas as pd

from experiments.quality.scoring import found, ndcg, recall, summary
from experiments.quality.search_settings import order


def test_ndcg_by_hand():
    relevance = {1: 2, 2: 1}
    assert ndcg([1, 2, 9], relevance) == 1
    ideal = 2 + 1 / math.log2(3)
    assert math.isclose(ndcg([9, 1], relevance), (2 / math.log2(3)) / ideal)
    assert ndcg([9, 8], relevance) == 0


def test_found_and_recall():
    assert found([9, 1], {1: 1, 2: 1}, 1) == 0
    assert found([9, 1], {1: 1, 2: 1}, 2) == 1
    assert recall([9, 1], {1: 1, 2: 1}, 2) == 0.5


def test_summary_separates_visual_questions():
    questions = pd.DataFrame({"relevant_pages": [[1], [2]], "relevance": [[1], [1]], "visual": [True, False]})
    result = summary(questions, [[1], [3]])
    assert (result["ndcg@10"], result["ndcg@10 visual"], result["ndcg@10 text"]) == (50, 100, 0)


def test_order_applies_the_weights():
    ranks, scores = {"text": [1, 2, 3], "picture": [3, 9]}, {"1": 0.1, "2": 5, "3": 1, "9": 9}
    assert order(ranks, scores, 0, 0) == [1, 2, 3]
    assert order(ranks, scores, 0, None) == [2, 3, 1]
    assert order(ranks, scores, 1, 0) == [3, 1, 2, 9]
    assert order(ranks, scores, 1, None) == [9, 2, 3, 1]

"""Keep the frozen editorial replay in the normal CI test suite."""

import json

from evals.ai_daily_replay import CORPUS, evaluate
from lastweekintech.config import get_config


def test_ai_daily_editorial_replay_matches_the_reviewed_baseline():
    corpus = json.loads(CORPUS.read_bytes())
    assert evaluate(corpus, get_config()) == corpus["expected"]


def test_ai_daily_editorial_replay_detects_a_ranking_change():
    corpus = json.loads(CORPUS.read_bytes())
    config = get_config()
    config.ai_daily.weights.hn = 0
    actual = evaluate(corpus, config)["selection"]["2026-12-02"]["ranked_picks"]
    expected = corpus["expected"]["selection"]["2026-12-02"]["ranked_picks"]
    assert actual != expected

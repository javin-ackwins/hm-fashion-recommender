import json
from datetime import date

import lightgbm as lgb
import numpy as np
import pytest

from recsys_hm.pipeline import load_live_model, passes_gate, put_live, recorded_score


@pytest.mark.parametrize("new, baseline, live, passed", [
    (0.031, 0.025, None, True),        # clearly better than the baseline
    (0.026, 0.025, None, False),       # only 4% better: not worth it
    (0.031, 0.025, 0.0312, True),      # as good as the live model
    (0.031, 0.025, 0.035, False),      # much worse than the live model
])
def test_gate(new, baseline, live, passed):
    assert passes_gate(new, baseline, live)[0] is passed


@pytest.fixture
def model():
    x = np.random.default_rng(0).random((200, 2))
    return lgb.train({"verbosity": -1}, lgb.Dataset(x, x[:, 0]), 3)


def test_live_model_is_only_compared_when_the_exam_is_fair(tmp_path, model):
    file, today = tmp_path / "ranker.txt", date(2020, 9, 22)
    assert load_live_model(file, today)[0] is None                       # no model yet
    put_live(model, file, {"training_weeks_ending": ["2020-09-15", "2020-09-08"]})
    assert load_live_model(file, today)[0] is not None                   # never saw the exam week
    put_live(model, file, {"training_weeks_ending": ["2020-09-22", "2020-09-15"]})
    assert load_live_model(file, today)[0] is None                       # it trained on the exam week


def test_old_model_is_kept(tmp_path, model):
    file = tmp_path / "ranker.txt"
    put_live(model, file, {"training_weeks_ending": ["2020-09-15"]})
    put_live(model, file, {"training_weeks_ending": ["2020-09-22"]})
    assert (tmp_path / "archive" / "ranker_2020-09-15.txt").exists()
    assert json.loads(file.with_suffix(".json").read_text())["training_weeks_ending"] == ["2020-09-22"]


def test_second_try_in_the_same_week_is_compared_with_the_first(tmp_path, model):
    file, today = tmp_path / "ranker.txt", date(2020, 9, 22)
    assert recorded_score(file, today) is None
    put_live(model, file, {"training_weeks_ending": ["2020-09-22"], "exam_week_end": "2020-09-22",
                           "exam": {"new": {"map_at_12": 0.033}}})
    assert recorded_score(file, today) == 0.033
    assert recorded_score(file, date(2020, 9, 29)) is None               # another week: not comparable
from io import StringIO
from pathlib import Path

import pytest

from mlebench.grade_helpers import InvalidSubmissionError
from mlebench.utils import import_fn, load_answers, read_csv

COMPETITION = "mlebench.competitions.h-and-m-personalized-fashion-recommendations"
grade = import_fn(f"{COMPETITION}.grade:grade")
prepare = import_fn(f"{COMPETITION}.prepare:prepare")


def test_grade_documented_article_ids_against_prepared_answers(tmp_path: Path):
    raw, public, private = (tmp_path / name for name in ("raw", "public", "private"))
    for directory in (raw, public, private):
        directory.mkdir()
    (raw / "images").mkdir()
    (raw / "articles.csv").touch()
    (raw / "customers.csv").touch()
    (raw / "transactions_train.csv").write_text(
        "t_dat,customer_id,article_id,price,sales_channel_id\n"
        "2020-09-01,abc,0372860001,0.1,1\n"
        "2020-09-21,def,0706016001,0.1,1\n"
        "2020-09-22,def,0706016002,0.1,1\n"
    )
    (raw / "sample_submission.csv").write_text(
        "customer_id,prediction\nabc,0372860001\ndef,0706016001 0706016002\n"
    )
    prepare(raw, public, private)
    submission = read_csv(public / "sample_submission.csv")
    answers = load_answers(private / "answers.csv")

    assert grade(submission, answers) == 1.0


@pytest.mark.parametrize(
    "prediction, expected",
    [
        ("706016001 706016002", 1.0),
        ("0706016001 706016001 0706016002", 5 / 6),
        ("0372860001 0706016002", 0.25),
        ("0372860001 0372860002", 0.0),
    ],
)
def test_grade_preserves_prediction_ranks(prediction: str, expected: float):
    answers = read_csv(StringIO("customer_id,prediction\ndef,706016001 706016002\n"))
    submission = read_csv(StringIO(f"customer_id,prediction\ndef,{prediction}\n"))
    assert grade(submission, answers) == pytest.approx(expected)


def test_blank_unscored_customer_does_not_change_single_article_prediction():
    answers = read_csv(StringIO("customer_id,prediction\ndef,706016001\n"))
    submission = read_csv(StringIO("customer_id,prediction\nabc,\ndef,0706016001\n"))
    assert grade(submission, answers) == 1.0


@pytest.mark.parametrize("extra_prediction", ["706016001", "706016002"])
def test_reject_duplicate_scored_customer(extra_prediction: str):
    answers = read_csv(StringIO("customer_id,prediction\na,706016001\nb,706016002\n"))
    submission = read_csv(
        StringIO(f"customer_id,prediction\na,706016001\na,{extra_prediction}\nb,706016003\n")
    )
    with pytest.raises(InvalidSubmissionError, match="customer_id"):
        grade(submission, answers)


def test_only_scored_customers_affect_alignment():
    answers = read_csv(StringIO("customer_id,prediction\na,706016001\nb,706016002\n"))
    submission = read_csv(
        StringIO("customer_id,prediction\nb,706016003\nz,706016001\na,706016001\nz,706016002\n")
    )
    assert grade(submission, answers) == 0.5

"""Data checks. They run before training because bad data makes bad models."""
import pandas as pd

from data.generate_tickets import CATEGORIES, PRIORITIES, generate


def test_no_empty_or_repeated_text():
    df = pd.DataFrame(generate(500))
    assert df["text"].str.strip().ne("").all()
    assert df["text"].is_unique


def test_labels_are_known_and_all_present():
    df = pd.DataFrame(generate(500))
    assert set(df["category"]) == set(CATEGORIES)
    assert set(df["priority"]) == set(PRIORITIES)


def test_same_seed_gives_same_data():
    assert generate(50, seed=1) == generate(50, seed=1)


def test_shifted_batch_has_more_bugs_and_urgent_tickets():
    normal, shifted = pd.DataFrame(generate(500)), pd.DataFrame(generate(500, shift=True))
    for column, value in [("category", "bug"), ("priority", "high")]:
        assert (shifted[column] == value).mean() > (normal[column] == value).mean()

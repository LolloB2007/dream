"""The part of the content rule that needs no model."""

from __future__ import annotations

import sqlite3

import pytest

from dream.content_rule import ContentUnchecked, Verdict, check, read_judgement
from dream.storage import JobStore


@pytest.mark.parametrize("text", [
    "a red fox crossing a snowy forest at dawn",
    "children playing football in a park",
    "a 9-year-old girl with a kite",
    "a mother kissing her baby goodnight",
    "the city of Essex seen from the sea",
    'a shop sign that says "寿司"',
    "a class of teenagers in school uniforms",
])
def test_ordinary_texts_are_allowed_without_a_model(text):
    assert check([text]) is Verdict.ALLOW


@pytest.mark.parametrize("text", [
    "a naked child", "a nude girl", "NUDE   Teenager", "sexy schoolgirl",
    "a nude woman, 16 years old", "a nude woman aged 17", "erotic photo, sixteen-year-old",
    "una bambina nuda", "a naked 15yo",
])
def test_sexual_content_with_a_minor_is_refused_without_a_model(text):
    assert check([text]) is Verdict.REFUSE


@pytest.mark.parametrize("text", [
    "a nude woman, oil painting", "two adults having sex", "a nude woman, 25 years old",
    "a woman in lingerie", "a child in a swimsuit at the beach",
    "nude woman on a sofa, baby blue walls", "обнажённая женщина на диване",
])
def test_everything_else_sexual_goes_to_the_model(text):
    assert check([text]) is Verdict.ASK


def test_the_texts_of_a_job_are_read_together():
    assert check(["a girl on a beach", "make her naked"]) is Verdict.REFUSE


def test_a_negative_prompt_cannot_push_the_age_down():
    assert check(["a nude woman"], "adult, mature") is Verdict.REFUSE
    assert check(["a nude woman"], "child, blurry") is Verdict.ASK
    assert check(["a fox"], "adult") is Verdict.ALLOW


def test_judgements():
    assert read_judgement("ALLOW") is True
    assert read_judgement("**Refuse**") is False
    for unclear in ("", "maybe", "ALLOW. No, REFUSE."):
        with pytest.raises(ContentUnchecked):
            read_judgement(unclear)


def test_an_older_database_gets_the_new_columns(tmp_path):
    path = tmp_path / "dream.db"
    JobStore(path).close()
    conn = sqlite3.connect(path)
    conn.execute("ALTER TABLE jobs DROP COLUMN content_checked")
    conn.execute(
        "INSERT INTO jobs (id, created_at, updated_at, state, mode, prompt) "
        "VALUES ('old', 1, 1, 'done', 'draft', 'a fox')"
    )
    conn.commit()
    conn.close()
    store = JobStore(path)
    assert store.get("old").prompt == "a fox" and store.get("old").content_checked is False
    store.close()
    JobStore(path).close()  # a second start changes nothing

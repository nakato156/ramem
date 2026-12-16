import json

from topic_retrieval import SOURCE, cases, user_pool


def test_twins_only_change_one_eligible_message():
    stories = json.loads(SOURCE.read_text())
    assert len({s["id"] for s in stories}) == 12
    for story in stories:
        data = list(cases(story))
        assert len({c["id"] for c in data}) == 20
        for row in data[:15]:
            control = next(c for c in data[15:] if c["query"] == row["query"])
            assert control["need"] == "absence" and control["evidence"] == []
            assert [
                a["id"] for a, b in zip(row["history"], control["history"], strict=True) if a != b
            ] == row["evidence"]
            ids = user_pool(row)
            assert len(ids) == 18 and row["evidence"][0] in ids
            assert row["distractor"] in ids and row["assistant"] not in ids


def test_cutoff_uses_other_families_only():
    from analyze_topics import calibrate

    rows = []
    for family, positive, negative in (("a", 0.7, 0.6), ("b", 0.4, 0.3)):
        for value, evidence in [(positive, [1]), (negative, [])]:
            rows.append(
                dict(
                    family=family,
                    maximum=value,
                    evidence=evidence,
                    visible={"dense": [1]},
                    ranks={"dense": [1], "scores": {"1": value}},
                )
            )
    assert calibrate(rows, "maximum") == {"a": 0.4, "b": 0.7}
    assert rows[1]["visible"]["maximum"] == [1]
    assert rows[2]["visible"]["maximum"] == []


def test_maximum_cutoff_uses_evidence_score():
    from analyze_topics import calibrate, evidence_score

    rows = [
        dict(
            family=family,
            maximum=top,
            evidence=evidence,
            visible={"dense": [1, 2]},
            ranks={"dense": [1, 2], "scores": {"1": top, "2": second}},
        )
        for family in ("a", "b")
        for top, second, evidence in [(0.9, 0.4, [2]), (0.3, 0.2, [])]
    ]
    assert calibrate(rows, "maximum") == {"a": 0.4, "b": 0.4}
    assert rows[0]["visible"]["maximum"] == [1, 2]
    assert evidence_score(rows[0] | {"evidence": [9]}) == -float("inf")


def test_paired_rejects_mismatched_rows():
    import numpy as np
    import pytest
    from pilot2_run import paired

    row = {"id": "x", "family": "a", "recall": 1.0}
    null = row | {"recall": None}
    rng = np.random.default_rng(0)
    assert paired([null], [null], "recall", rng) is None
    for left, right in [(row, row | {"family": "b"}), (row, null), (null, row)]:
        with pytest.raises(ValueError):
            paired([left], [right], "recall", rng)


def test_competition_uses_same_history_and_correct_speakers():
    from itertools import batched

    from competing_memories import competing_cases

    for group in batched(competing_cases(), 5):
        current, original, other, suggestion, absent = group
        assert all(row["history"] == current["history"] for row in group)
        assert current["evidence"][0] > original["evidence"][0]
        ids = {r["evidence"][0] for r in (current, original, other)}
        assert len(ids) == 3 and ids <= set(user_pool(current))
        assert not suggestion["evidence"] and not absent["evidence"]
        assert current["history"][suggestion["assistant"]]["role"] == "assistant"

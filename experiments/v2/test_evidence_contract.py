import pytest
from evidence_contract import Decision, audit


def test_synthetic_splits():
    for group in audit()["splits"].values():
        assert [group[k] for k in ("answer", "insufficient", "clarify", "multiple")] == [
            12,
            8,
            4,
            4,
        ]


def test_decision_requires_exact_support():
    ref = {"message": 1, "quote": "una bici"}
    with pytest.raises(ValueError):
        Decision.model_validate({"action": "insufficient", "evidence": [ref]})
    with pytest.raises(ValueError):
        Decision.model_validate({"action": "answer", "evidence": []})
    answer = Decision.model_validate({"action": "answer", "evidence": [ref]})
    answer.validate_sources([("user", "Tengo una bici")])
    with pytest.raises(ValueError):
        answer.validate_sources([("user", "una moto"), ("user", "una bici")])

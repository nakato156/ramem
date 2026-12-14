import pytest
from evidence_contract import Decision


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

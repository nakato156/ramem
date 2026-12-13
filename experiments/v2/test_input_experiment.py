from input_experiment import HERE, VARIANTS, Planner, prompt
from pilot import messages
from pilot2_corpus import load
from retrieval_pilot import before_query


def test_only_targeted_prompt_components_change():
    for case in load(HERE / "pilot2_corpus_revised", "development"):
        turn = Planner.input_turn(case, before_query(case))
        variants = {v: prompt("FunctionGemma", turn, v) for v in VARIANTS}
        base = messages("FunctionGemma", turn)
        assert variants["original"] == base
        assert variants["unica"][1] == base[1]
        assert variants["restricciones"][1] == variants["separado"][1]
        assert variants["sin_contexto"][0] == variants["separado"][0] == base[0]
        assert variants["sin_contexto"][1]["content"] == f"Hoy es {turn['today']}. {case['query']}"
        for item in turn["history"]:
            assert item["content"] in variants["separado"][1]["content"]
        assert all(v[1]["content"].endswith(case["query"]) for v in variants.values())

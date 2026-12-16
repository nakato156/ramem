from answer_pairs import CITATION_PATTERN
from evidence_probe import bind, documents, probes, sources


def test_rotation_preserves_documents_and_mapping():
    for row in sources():
        base, rotated, short, plain, *_ = probes([row])
        original = base["prompt"][1]["content"]
        changed = rotated["prompt"][1]["content"]
        assert CITATION_PATTERN.sub("", original) == CITATION_PATTERN.sub("", changed)
        for before, after in zip(
            CITATION_PATTERN.findall(original), CITATION_PATTERN.findall(changed), strict=True
        ):
            assert before != after
            assert base["citations"][before] == rotated["citations"][after]
        assert documents(base) == documents(short)
        assert all(text in plain["prompt"] for _, text in documents(base).values())


def test_bind_requires_unique_complete_span():
    docs = {"D1": ("Usuario", "Antes 142 soles."), "D2": ("Usuario", "Ahora 124 soles.")}

    def match(text, cut=False):
        return bind(dict(raw_answer=text, truncated=cut), docs)

    assert match("124 soles. [D1]") == "D2"
    assert not any(match(x) for x in ("soles", "24", "no consta", "[D2]", "Antes 124"))
    assert match("124", True) is None

# ruff: noqa: E501
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[2] / "experiments/slm-finetune"))
import stories

from ramem.conversation.timeline import structured_answer, training_prompt

SPEC = dict(
    id="t-0-0000", phenomenon="multi_session", language="es", messages=8, evidence=1, role="user",
    sessions=["2026-03-01T10:00:00+00:00", "2026-03-08T18:30:00+00:00"], long=False, rival=True, recent=True,
)  # fmt: skip


def story():
    texts = [
        (1, "user", "estoy viendo como bañar a mi perra en casa"),
        (1, "assistant", "Puedes usar agua tibia y un champú suave."),
        (1, "user", "ok. por cierto Canela pesa 12 kilos segun el veterinario"),
        (1, "assistant", "Anotado, con eso ajustamos la ración."),
        (2, "user", "hoy quiero ver recetas para la semana"),
        (2, "assistant", "Claro, ¿cuántas comidas necesitas?"),
        (2, "user", "cinco almuerzos nada mas"),
        (2, "assistant", "Perfecto, te propongo cinco."),
    ]
    return dict(
        messages=[dict(session=s, role=r, content=c) for s, r, c in texts],
        question="cuanto pesaba mi perra?",
        answer="Canela pesa 12 kilos.",
        evidence=[dict(message=3, quote="Canela pesa 12 kilos", value="12 kilos")],
        absent_answer="No me has dicho cuánto pesa tu perra.",
        rival=dict(after=4, content="mi otra perra, Luna, anda por los 8 kg", reply="Entendido."),
        clarify_answer="¿Hablas de Canela o de Luna?",
    )


def test_variants_share_shape_and_keep_literal_quotes():
    checked = stories.check(SPEC, story())
    assert stories.supported(checked, "es")
    rows = {r["category"]: r for r in stories.variants(SPEC, checked)}
    assert set(rows) == {"answer", "insufficient", "clarify"}
    assert len({len(r["messages"]) for r in rows.values()}) == 1
    for row in rows.values():
        training_prompt(row["question"], row["messages"])
        structured_answer(json.dumps(row["target"]), tuple(m["content"] for m in row["messages"]))
    cited = rows["answer"]["target"]["evidence"][0]
    assert cited["quote"] in rows["answer"]["messages"][cited["message"] - 1]["content"]
    assert all("12 kilos" not in m["content"] for m in rows["insufficient"]["messages"])
    assert any("Luna" in m["content"] for m in rows["clarify"]["messages"])
    assert any(m["recent"] for m in rows["answer"]["messages"])
    # Turnos completos: ninguna respuesta queda sin el mensaje al que contesta.
    for row in rows.values():
        assert [m["role"] for m in row["messages"]] == ["user", "assistant"] * 3


@pytest.mark.parametrize(
    "change",
    [
        lambda s: s["evidence"][0].update(quote="Canela pesa doce kilos"),  # cita no literal
        lambda s: s["messages"][3].update(content="Anotado: 12 kilos."),  # dato repetido fuera
        lambda s: s["messages"].pop(),  # número de mensajes
        lambda s: s["messages"][1].update(role="user"),  # no alternan
        lambda s: s.update(rival=None),  # falta el rival pedido
        lambda s: s.update(answer="Canela pesa 12 kilos y mide 47 cm."),  # cifra sin cita
        lambda s: s.update(absent_answer="No sé el peso; pregunta a Rocío."),  # nombre no mostrado
    ],
)
def test_check_rejects_broken_labels(change):
    broken = story()
    change(broken)
    with pytest.raises(ValueError):
        stories.check(SPEC, broken)


def test_scrub_and_typed():
    assert stories.scrub("mi token es sk-abcdefghijklmnop1234") is None
    clean = stories.scrub(
        "escribe a ana@example.org o entra por ssh a 10.0.0.7 en /home/ana/proyecto"
    )
    assert "ana@" not in clean and "10.0.0.7" not in clean and "/home/ana" not in clean
    assert not stories.typed("continue")
    assert not stories.typed("<system-reminder>" + "x" * 100)
    assert stories.typed(
        "al final mejor usa la tabla de ventas de marzo y no la de abril, que esta incompleta todavia"
    )

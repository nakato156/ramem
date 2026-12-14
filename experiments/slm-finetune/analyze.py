"""Las mismas tablas de la comparación base para los modelos ajustados.

Uso: python experiments/slm-finetune/analyze.py data/processed/contexts.jsonl artifacts/slm-finetune
"""

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "slm-comparison"))
import analyze  # el de la comparación base

names = sorted(p.name[:-6] for p in Path(sys.argv[2]).glob("*_ft*.jsonl"))
analyze.MODELS = tuple(n for n in names if not n.endswith(".dev"))
summary = analyze.summarize(Path(sys.argv[1]), Path(sys.argv[2]))

# Needle solo responde las pruebas estructuradas; se puntúan con la misma función.
rows = {(r["id"], r["method"]): r for r in analyze.read(Path(sys.argv[1]))}
for path in sorted((Path(sys.argv[2]) / "needle").glob("*.jsonl")):
    if path.name.endswith(".dev.jsonl"):
        continue
    groups = defaultdict(Counter)
    for answer in analyze.read(path):
        row = rows[answer["id"], answer["method"]]
        counts = groups[f"structured/{row['suite']}/{answer['method']}"]
        counts["n"] += 1
        analyze.structured_metrics(counts, row, answer["answer"], not answer["error"])
    summary[path.stem] = {k: dict(v) for k, v in sorted(groups.items())}
print(json.dumps(summary, ensure_ascii=False, indent=2))

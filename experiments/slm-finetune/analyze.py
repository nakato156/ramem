"""Las mismas tablas de la comparación base para los modelos ajustados.

Uso: python experiments/slm-finetune/analyze.py data/processed/contexts.jsonl artifacts/slm-finetune
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "slm-comparison"))
import analyze  # el de la comparación base

names = sorted(p.name[:-6] for p in Path(sys.argv[2]).glob("*_ft*.jsonl"))
analyze.MODELS = tuple(n for n in names if not n.endswith(".dev"))
summary = analyze.summarize(Path(sys.argv[1]), Path(sys.argv[2]))
print(json.dumps(summary, ensure_ascii=False, indent=2))

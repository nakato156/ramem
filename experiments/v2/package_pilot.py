"""Empaqueta exclusivamente materiales reproducibles del piloto."""

import subprocess
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


def package(destination):
    root = Path(__file__).resolve().parents[2]
    paths = [
        "src/ramem/**/*.py",
        "experiments/v2/*.py",
        "experiments/v2/tests/*.py",
        "experiments/v2/reports/*/scripts/*.py",
        "experiments/v2/scripts/architecture/*.py",
        "experiments/v2/topic_stories.json",
        "experiments/v2/reports/pilot-02/revised/audit.json",
        "experiments/v2/corpus/*",
        "experiments/v2/pilot2_corpus/*",
        "experiments/v2/pilot2_corpus_revised/*",
        "data/datasets_manifest.yaml",
        "data/benchmarks/ramem-memory-es-dev.jsonl",
    ]
    with ZipFile(destination, "x", compression=ZIP_DEFLATED) as file:
        for pattern in paths:
            for path in sorted(root.glob(pattern)):
                if path.is_file() and not path.is_symlink():
                    file.write(path, path.relative_to(root))
        file.writestr(
            "revision.txt", subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root)
        )


if __name__ == "__main__":
    package("ramem-pilot.zip")

import runpy
import subprocess
from pathlib import Path

import pytest

COMMAND = Path(__file__).resolve().parents[2] / "scripts/evaluate/evaluation_backlog.py"


@pytest.fixture
def backlog(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    module = runpy.run_path(str(COMMAND))
    path = module["BACKLOG"]
    path.parent.mkdir(parents=True)
    path.write_text("tasks: [{id: example, title: Example, status: draft}]\n")
    return module, path


@pytest.mark.parametrize(
    "raw",
    [
        "tasks: [",
        "tasks: [{id: one, title: One, status: consolidated}]",
        """tasks:
  - {id: one, title: One, status: consolidated, issue: 1}
  - {id: two, title: Two, status: consolidated, issue: 1}
""",
        "tasks: [{id: one, title: One, status: consolidated, issue: true}]",
    ],
)
def test_invalid_backlog(backlog, raw):
    module, _ = backlog
    with pytest.raises((ValueError, module["yaml"].YAMLError)):
        module["validate"](raw)


def test_publish_confirms_and_records_issue(backlog, monkeypatch):
    module, path = backlog
    calls = []

    def gh(args, **kwargs):
        calls.append(args)
        return module["ISSUE_PREFIX"] + "42\n"

    monkeypatch.setattr(subprocess, "check_output", gh)
    monkeypatch.setattr("builtins.input", lambda _: "n")
    module["publish"]("example")
    assert calls == []
    monkeypatch.setattr("builtins.input", lambda _: "y")
    module["publish"]("example")
    module["publish"]("example")
    assert len(calls) == 1
    assert module["validate"](path.read_text())["tasks"][0]["issue"] == 42


def test_publish_recovers_from_local_write_failure(backlog, monkeypatch):
    module, path = backlog
    monkeypatch.setattr("builtins.input", lambda _: "y")
    monkeypatch.setattr(
        subprocess, "check_output", lambda *args, **kwargs: module["ISSUE_PREFIX"] + "42"
    )

    def fail(*args):
        raise OSError("write failed")

    monkeypatch.setattr(Path, "replace", fail)
    with pytest.raises(ValueError, match="Record issue #42 manually"):
        module["publish"]("example")
    assert "issue" not in path.read_text()


def test_publish_leaves_backlog_intact_when_gh_fails(backlog, monkeypatch):
    module, path = backlog
    monkeypatch.setattr("builtins.input", lambda _: "y")

    def fail(args, **kwargs):
        raise subprocess.CalledProcessError(1, args)

    monkeypatch.setattr(subprocess, "check_output", fail)
    before = path.read_bytes()
    with pytest.raises(subprocess.CalledProcessError):
        module["publish"]("example")
    assert path.read_bytes() == before

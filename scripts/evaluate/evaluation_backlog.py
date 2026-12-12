"""Validate the V1 evaluation backlog or publish one task as a GitHub issue."""

import argparse
import os
import re
import subprocess
import tempfile
from pathlib import Path

import yaml

BACKLOG = Path("docs/planning/ramem-v1-evaluation-backlog.yaml")
REPO = "nakato156/ramem"
ISSUE_PREFIX = f"https://github.com/{REPO}/issues/"


def validate(raw):
    backlog = yaml.safe_load(raw)
    if not isinstance(backlog, dict) or not isinstance(backlog.get("tasks"), list):
        raise ValueError("Expected a YAML mapping with a tasks list")
    ids = set()
    issues = set()
    for task in backlog["tasks"]:
        if not isinstance(task, dict):
            raise ValueError("Each task must be a mapping")
        key = task.get("id")
        if not isinstance(key, str) or not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", key):
            raise ValueError(f"Invalid task ID: {key!r}")
        if key in ids:
            raise ValueError(f"{key}: duplicate task ID")
        ids.add(key)
        if not isinstance(task.get("title"), str) or not task["title"].strip():
            raise ValueError(f"{key}: missing title")
        status = task.get("status")
        if status not in ("draft", "consolidated"):
            raise ValueError(f"{key}: expected draft or consolidated")
        if "issue" not in task and status == "draft":
            continue
        issue = task.get("issue")
        if type(issue) is not int or issue <= 0:
            raise ValueError(f"{key}: provide a positive issue number or run publish {key}")
        if issue in issues:
            raise ValueError(f"{key}: duplicate issue number #{issue}")
        issues.add(issue)
    return backlog


def publish(key):
    original = BACKLOG.read_text()
    backlog = validate(original)
    task = next((item for item in backlog["tasks"] if item["id"] == key), None)
    if task is None:
        raise ValueError(f"Unknown task: {key}")
    if "issue" in task:
        print(ISSUE_PREFIX + str(task["issue"]))
        return
    body = (
        f"Evaluation task: `{key}`\n\n"
        f"[RAMEM V1 evaluation protocol](https://github.com/{REPO}/blob/main/"
        "docs/experiment_protocol.md)\n"
    )
    print(f"{task['title']}\n\n{body}")
    if input(f"Publish to {REPO}? [y/N] ").strip().lower() != "y":
        return
    result = subprocess.check_output(
        ["gh", "issue", "create", "--repo", REPO, "--title", task["title"], "--body", body],
        text=True,
    ).strip()
    match = re.fullmatch(re.escape(ISSUE_PREFIX) + r"([1-9][0-9]*)", result)
    if not match:
        raise ValueError(f"Unexpected GitHub response. Check the issue before retrying: {result}")
    print(f"Issue created: {result}")
    task.update(status="consolidated", issue=int(match[1]))
    temp_path = None
    try:
        if BACKLOG.read_text() != original:
            raise OSError("The backlog changed during publication")
        with tempfile.NamedTemporaryFile(mode="w", dir=BACKLOG.parent, delete=False) as stream:
            temp_path = Path(stream.name)
            yaml.safe_dump(backlog, stream, sort_keys=False)
        temp_path.replace(BACKLOG)
    except (OSError, yaml.YAMLError) as exc:
        raise ValueError(f"Record issue #{match[1]} manually before retrying: {exc}") from exc
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("check")
    check.add_argument("--ref")
    commands.add_parser("publish").add_argument("task")
    args = parser.parse_args()
    try:
        if args.command == "publish":
            publish(args.task)
        else:
            ref = args.ref or os.environ.get("PRE_COMMIT_TO_REF")
            raw = (
                subprocess.check_output(["git", "show", f"{ref}:{BACKLOG}"], text=True)
                if ref
                else BACKLOG.read_text()
            )
            validate(raw)
    except (OSError, ValueError, yaml.YAMLError, subprocess.CalledProcessError, EOFError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()

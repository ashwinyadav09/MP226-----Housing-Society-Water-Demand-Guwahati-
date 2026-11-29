"""Tests for the findings.yaml writer. Uses a temporary file, never the real report."""

import yaml

from mp226.findings import read_findings, update_findings


def _write(path, data):
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")


def test_update_merges_into_existing_section_and_keeps_the_rest(tmp_path):
    path = tmp_path / "findings.yaml"
    _write(path, {
        "group_id": "G226",
        "tracking": {"champion_version": 1, "best_run_id": "abc"},
        "monitoring": {"decision": "keep"},
    })

    update_findings({"tracking": {"champion_version": 2}}, path=path)

    result = read_findings(path)
    assert result["tracking"] == {"champion_version": 2, "best_run_id": "abc"}
    assert result["monitoring"] == {"decision": "keep"}
    assert result["group_id"] == "G226"


def test_update_creates_missing_or_empty_section(tmp_path):
    path = tmp_path / "findings.yaml"
    _write(path, {"group_id": "G226", "monitoring": None})

    update_findings({"monitoring": {"decision": "promote"}, "tracking": {"champion_version": 2}}, path=path)

    result = read_findings(path)
    assert result["monitoring"] == {"decision": "promote"}
    assert result["tracking"] == {"champion_version": 2}


def test_update_preserves_key_order(tmp_path):
    path = tmp_path / "findings.yaml"
    _write(path, {"group_id": "G226", "problem_id": "MP226", "tracking": {"a": 1}})

    update_findings({"tracking": {"b": 2}}, path=path)

    assert list(read_findings(path)) == ["group_id", "problem_id", "tracking"]
    assert list(read_findings(path)["tracking"]) == ["a", "b"]

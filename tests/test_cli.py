"""M5 统一 CLI 入口测试。"""

from __future__ import annotations

import pytest

from textbench.cli import COMMANDS, _render_list, run_command, show_status


def test_cli_list_covers_all_modules():
    text = _render_list()
    assert len(COMMANDS) == 30
    for name in COMMANDS:
        assert name in text
    assert "list" in text and "status" in text


def test_cli_unknown_command_fails_closed():
    with pytest.raises(ValueError, match="未知命令"):
        run_command("not-a-command")


def test_cli_forwards_subcommand_args(monkeypatch):
    import textbench.cli as cli

    captured = {}

    def fake_run(cmd, cwd=None, check=False):
        captured["cmd"] = cmd
        captured["cwd"] = cwd
        captured["check"] = check
        return type("P", (), {"returncode": 0})()

    monkeypatch.setattr(cli.subprocess, "run", fake_run)
    assert run_command("review", ["checklist"]) == 0
    assert captured["cmd"][1:3] == ["-m", "textbench.human_review"]
    assert captured["cmd"][3:] == ["checklist"]
    assert captured["check"] is False


def test_cli_status_reads_frozen_artifacts():
    st = show_status()
    assert st["project"] == "TextBench-CN"
    assert st["accepted_versions"]["v1"] == 751
    assert st["accepted_versions"]["v2"] == 1701
    assert st["external_gate"]["status"] == "PASS"
    assert st["contains_text"] is False

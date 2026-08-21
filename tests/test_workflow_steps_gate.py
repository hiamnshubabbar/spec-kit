"""Unit tests for the interactive gate step.

``GateStep`` only prompts when stdin is a TTY, so these tests fake the
TTY check and feed answers through ``input()``.
"""

from __future__ import annotations

from unittest.mock import patch

import pytest

from specify_cli.workflows.base import StepContext, StepStatus
from specify_cli.workflows.steps.gate import GateStep


@pytest.fixture
def interactive(monkeypatch):
    """Make ``sys.stdin.isatty()`` report an interactive terminal."""
    monkeypatch.setattr("sys.stdin.isatty", lambda: True, raising=False)


def _answers(*responses):
    return patch("builtins.input", side_effect=list(responses))


class TestNonInteractive:
    def test_pauses_when_stdin_is_not_a_tty(self, monkeypatch):
        monkeypatch.setattr("sys.stdin.isatty", lambda: False, raising=False)
        result = GateStep().execute({"id": "review", "message": "Check"}, StepContext())
        assert result.status == StepStatus.PAUSED
        assert result.output["choice"] is None
        assert result.output["options"] == ["approve", "reject"]
        assert result.output["on_reject"] == "abort"

    def test_expands_expressions_in_message_and_show_file(self, monkeypatch):
        monkeypatch.setattr("sys.stdin.isatty", lambda: False, raising=False)
        ctx = StepContext(inputs={"feature": "auth"}, steps={"plan": {"output": {"file": "plan.md"}}})
        config = {
            "id": "review",
            "message": "Review {{ inputs.feature }}",
            "show_file": "{{ steps.plan.output.file }}",
        }
        result = GateStep().execute(config, ctx)
        assert result.output["message"] == "Review auth"
        assert result.output["show_file"] == "plan.md"

    def test_literal_show_file_is_untouched(self, monkeypatch):
        monkeypatch.setattr("sys.stdin.isatty", lambda: False, raising=False)
        config = {"id": "review", "message": "Check", "show_file": "spec.md"}
        result = GateStep().execute(config, StepContext())
        assert result.output["show_file"] == "spec.md"


class TestInteractiveChoice:
    def test_numeric_choice_approves(self, interactive):
        with _answers("1"):
            result = GateStep().execute({"id": "review", "message": "Check"}, StepContext())
        assert result.status == StepStatus.COMPLETED
        assert result.output["choice"] == "approve"
        assert "aborted" not in result.output

    def test_option_name_is_accepted_case_insensitively(self, interactive):
        with _answers("APPROVE"):
            result = GateStep().execute({"id": "review", "message": "Check"}, StepContext())
        assert result.output["choice"] == "approve"

    def test_invalid_input_reprompts(self, interactive, capsys):
        with _answers("9", "banana", "1"):
            result = GateStep().execute({"id": "review", "message": "Check"}, StepContext())
        assert result.output["choice"] == "approve"
        assert capsys.readouterr().out.count("Invalid choice.") == 2

    def test_eof_defaults_to_last_option(self, interactive):
        with _answers(EOFError()):
            result = GateStep().execute(
                {"id": "review", "message": "Check", "on_reject": "skip"}, StepContext()
            )
        assert result.output["choice"] == "reject"
        assert result.status == StepStatus.COMPLETED

    def test_keyboard_interrupt_defaults_to_last_option(self, interactive):
        with _answers(KeyboardInterrupt()):
            result = GateStep().execute(
                {"id": "review", "message": "Check", "on_reject": "skip"}, StepContext()
            )
        assert result.output["choice"] == "reject"

    def test_prompt_lists_every_option(self, interactive, capsys):
        config = {"id": "review", "message": "Ship it?", "options": ["approve", "reject", "defer"]}
        with _answers("3"):
            GateStep().execute(config, StepContext())
        out = capsys.readouterr().out
        assert "Ship it?" in out
        assert "[1] approve" in out
        assert "[3] defer" in out


class TestOnRejectBehaviour:
    def test_abort_fails_the_step(self, interactive):
        with _answers("reject"):
            result = GateStep().execute(
                {"id": "review", "message": "Check", "on_reject": "abort"}, StepContext()
            )
        assert result.status == StepStatus.FAILED
        assert result.output["aborted"] is True
        assert "'review'" in result.error

    def test_retry_pauses_for_resume(self, interactive):
        with _answers("reject"):
            result = GateStep().execute(
                {"id": "review", "message": "Check", "on_reject": "retry"}, StepContext()
            )
        assert result.status == StepStatus.PAUSED
        assert result.output["choice"] == "reject"

    def test_skip_completes_and_records_choice(self, interactive):
        with _answers("reject"):
            result = GateStep().execute(
                {"id": "review", "message": "Check", "on_reject": "skip"}, StepContext()
            )
        assert result.status == StepStatus.COMPLETED
        assert result.output["choice"] == "reject"

    def test_abort_option_is_treated_as_rejection(self, interactive):
        config = {"id": "review", "message": "Check", "options": ["continue", "abort"]}
        with _answers("abort"):
            result = GateStep().execute(config, StepContext())
        assert result.status == StepStatus.FAILED


class TestValidate:
    def test_valid_config_has_no_errors(self):
        assert GateStep().validate({"id": "review", "message": "Check"}) == []

    def test_missing_id_reported_by_base(self):
        errors = GateStep().validate({"message": "Check"})
        assert any("'id'" in e for e in errors)

    @pytest.mark.parametrize("options", [[], "approve", {}])
    def test_options_must_be_a_non_empty_list(self, options):
        errors = GateStep().validate({"id": "review", "message": "Check", "options": options})
        assert any("non-empty list" in e for e in errors)

    def test_options_must_be_strings(self):
        errors = GateStep().validate({"id": "review", "message": "Check", "options": [1, 2]})
        assert any("must be strings" in e for e in errors)

    @pytest.mark.parametrize("on_reject", ["abort", "retry"])
    def test_reject_choice_required_for_abort_and_retry(self, on_reject):
        errors = GateStep().validate(
            {
                "id": "review",
                "message": "Check",
                "options": ["yes", "no"],
                "on_reject": on_reject,
            }
        )
        assert any("no 'reject' or 'abort' choice" in e for e in errors)

    def test_skip_does_not_require_reject_choice(self):
        errors = GateStep().validate(
            {"id": "review", "message": "Check", "options": ["yes", "no"], "on_reject": "skip"}
        )
        assert errors == []


class TestCanResume:
    def test_gate_is_resumable(self):
        assert GateStep().can_resume({}) is True

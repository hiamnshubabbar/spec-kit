"""Unit tests for the Rich/Typer console layer in ``specify_cli._console``.

Keyboard input is driven through a fake ``readchar`` so the interactive
selector and ``get_key()`` can be tested without a TTY.
"""

import io
from typing import ClassVar
from unittest.mock import MagicMock, patch

import pytest
import readchar
import typer
from rich.console import Console

from specify_cli._console import (
    BANNER,
    TAGLINE,
    BannerGroup,
    StepTracker,
    get_key,
    select_with_arrows,
    show_banner,
)
from tests.conftest import strip_ansi


def _keys(*presses):
    """Patch get_key() to yield *presses* in order."""
    return patch("specify_cli._console.get_key", side_effect=list(presses))


def _render(renderable) -> str:
    """Render a Rich renderable to plain text."""
    console = Console(width=100, record=True, file=io.StringIO())
    console.print(renderable)
    return console.export_text()


class TestStepTracker:
    def test_add_is_idempotent(self):
        tracker = StepTracker("Setup")
        tracker.add("fetch", "Fetch template")
        tracker.add("fetch", "Fetch template again")
        assert len(tracker.steps) == 1
        assert tracker.steps[0]["label"] == "Fetch template"

    @pytest.mark.parametrize(
        "method,status",
        [("start", "running"), ("complete", "done"), ("error", "error"), ("skip", "skipped")],
    )
    def test_status_transitions(self, method, status):
        tracker = StepTracker("Setup")
        tracker.add("fetch", "Fetch template")
        getattr(tracker, method)("fetch", "detail")
        assert tracker.steps[0]["status"] == status
        assert tracker.steps[0]["detail"] == "detail"

    def test_update_preserves_previous_detail_when_empty(self):
        tracker = StepTracker("Setup")
        tracker.add("fetch", "Fetch template")
        tracker.start("fetch", "downloading")
        tracker.complete("fetch")
        assert tracker.steps[0]["detail"] == "downloading"

    def test_update_of_unknown_key_appends_step(self):
        tracker = StepTracker("Setup")
        tracker.complete("surprise", "done late")
        assert tracker.steps == [
            {"key": "surprise", "label": "surprise", "status": "done", "detail": "done late"}
        ]

    def test_refresh_callback_invoked(self):
        tracker = StepTracker("Setup")
        callback = MagicMock()
        tracker.attach_refresh(callback)
        tracker.add("fetch", "Fetch template")
        tracker.complete("fetch")
        assert callback.call_count == 2

    def test_refresh_callback_errors_are_swallowed(self):
        tracker = StepTracker("Setup")
        tracker.attach_refresh(MagicMock(side_effect=RuntimeError("live is closed")))
        tracker.add("fetch", "Fetch template")  # must not raise
        assert tracker.steps[0]["status"] == "pending"

    def test_render_covers_every_status(self):
        tracker = StepTracker("Setup")
        for key, status in [
            ("a", "done"),
            ("b", "pending"),
            ("c", "running"),
            ("d", "error"),
            ("e", "skipped"),
            ("f", "bogus"),
        ]:
            tracker.steps.append({"key": key, "label": key, "status": status, "detail": ""})
        rendered = tracker.render()
        assert len(rendered.children) == 6

    def test_render_includes_detail_in_parentheses(self):
        tracker = StepTracker("Setup")
        tracker.add("pending-step", "Pending step")
        tracker.steps[0]["detail"] = "waiting"
        tracker.add("done-step", "Done step")
        tracker.complete("done-step", "0.2s")
        labels = [child.label for child in tracker.render().children]
        assert "(waiting)" in labels[0]
        assert "(0.2s)" in labels[1]


class TestGetKey:
    @pytest.mark.parametrize(
        "raw,expected",
        [
            (readchar.key.UP, "up"),
            (readchar.key.CTRL_P, "up"),
            (readchar.key.DOWN, "down"),
            (readchar.key.CTRL_N, "down"),
            (readchar.key.ENTER, "enter"),
            (readchar.key.ESC, "escape"),
            ("q", "q"),
        ],
    )
    def test_key_mapping(self, raw, expected):
        with patch("readchar.readkey", return_value=raw):
            assert get_key() == expected

    def test_ctrl_c_raises_keyboard_interrupt(self):
        with patch("readchar.readkey", return_value=readchar.key.CTRL_C), pytest.raises(KeyboardInterrupt):
            get_key()


class TestSelectWithArrows:
    OPTIONS: ClassVar[dict[str, str]] = {
        "claude": "Claude Code",
        "copilot": "GitHub Copilot",
        "gemini": "Gemini CLI",
    }

    def test_empty_options_rejected(self):
        with pytest.raises(ValueError, match="at least one option"):
            select_with_arrows({})

    def test_enter_selects_first_option_by_default(self):
        with _keys("enter"):
            assert select_with_arrows(self.OPTIONS) == "claude"

    def test_default_key_sets_initial_selection(self):
        with _keys("enter"):
            assert select_with_arrows(self.OPTIONS, default_key="gemini") == "gemini"

    def test_unknown_default_key_falls_back_to_first(self):
        with _keys("enter"):
            assert select_with_arrows(self.OPTIONS, default_key="nope") == "claude"

    def test_down_arrow_advances_selection(self):
        with _keys("down", "enter"):
            assert select_with_arrows(self.OPTIONS) == "copilot"

    def test_up_arrow_wraps_to_last_option(self):
        with _keys("up", "enter"):
            assert select_with_arrows(self.OPTIONS) == "gemini"

    def test_down_arrow_wraps_to_first_option(self):
        with _keys("down", "down", "down", "enter"):
            assert select_with_arrows(self.OPTIONS) == "claude"

    def test_unrecognised_key_is_ignored(self):
        with _keys("x", "enter"):
            assert select_with_arrows(self.OPTIONS) == "claude"

    def test_escape_cancels_with_exit_code_1(self, capsys):
        with _keys("escape"), pytest.raises(typer.Exit) as exc:
            select_with_arrows(self.OPTIONS)
        assert exc.value.exit_code == 1
        assert "Selection cancelled" in strip_ansi(capsys.readouterr().out)

    def test_keyboard_interrupt_cancels_with_exit_code_1(self):
        with _keys(KeyboardInterrupt()), pytest.raises(typer.Exit) as exc:
            select_with_arrows(self.OPTIONS)
        assert exc.value.exit_code == 1

    def test_panel_shows_prompt_options_and_selection_marker(self):
        with patch("specify_cli._console.Live") as live, _keys("down", "enter"):
            select_with_arrows(self.OPTIONS, prompt_text="Choose your agent")
        panel = live.call_args.args[0]
        rendered = strip_ansi(_render(panel))
        assert "Choose your agent" in rendered
        assert "GitHub Copilot" in rendered
        assert "▶" in rendered
        assert "Use" in rendered  # navigation hint


class TestBanner:
    def test_show_banner_prints_art_and_tagline(self, capsys):
        show_banner()
        out = strip_ansi(capsys.readouterr().out)
        assert BANNER.strip().split("\n")[0].strip() in out
        assert TAGLINE in out

    def test_banner_group_shows_banner_before_help(self):
        group = BannerGroup(name="specify")
        formatter = MagicMock()
        with patch("specify_cli._console.show_banner") as banner, patch(
            "typer.core.TyperGroup.format_help"
        ) as parent_help:
            group.format_help(MagicMock(), formatter)
        banner.assert_called_once()
        parent_help.assert_called_once()

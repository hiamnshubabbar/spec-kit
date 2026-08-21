"""Unit tests for the system utilities in ``specify_cli._utils``.

Covers subprocess wrappers, tool detection, git helpers, and the
.vscode/settings.json merge path — the parts of the module that the
rest of the suite only exercises indirectly.
"""

import json
import os
import stat
import subprocess
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from specify_cli._utils import (
    _display_project_path,
    check_tool,
    handle_vscode_settings,
    init_git_repo,
    is_git_repo,
    merge_json_files,
    run_command,
)


class TestRunCommand:
    """run_command() output capture and error propagation."""

    def test_capture_returns_stripped_stdout(self):
        completed = subprocess.CompletedProcess(["echo"], 0, stdout="  hello\n", stderr="")
        with patch("subprocess.run", return_value=completed) as run:
            assert run_command(["echo", "hello"], capture=True) == "hello"
        assert run.call_args.kwargs["capture_output"] is True

    def test_without_capture_returns_none(self):
        with patch("subprocess.run", return_value=MagicMock()) as run:
            assert run_command(["true"]) is None
        assert "capture_output" not in run.call_args.kwargs

    def test_shell_flag_is_forwarded(self):
        with patch("subprocess.run", return_value=MagicMock()) as run:
            run_command(["ls"], shell=True)
        assert run.call_args.kwargs["shell"] is True

    def test_check_return_reraises_and_reports(self):
        error = subprocess.CalledProcessError(2, ["git", "status"], stderr="boom")
        with patch("subprocess.run", side_effect=error), pytest.raises(subprocess.CalledProcessError):
            run_command(["git", "status"], capture=True)

    def test_check_return_false_swallows_error(self):
        error = subprocess.CalledProcessError(2, ["git", "status"])
        with patch("subprocess.run", side_effect=error):
            assert run_command(["git", "status"], check_return=False) is None


class TestCheckToolTracker:
    """check_tool() tracker notifications and kiro-cli fallback."""

    def test_tracker_completed_when_found(self):
        tracker = MagicMock()
        with patch("shutil.which", return_value="/usr/bin/ripgrep"):
            assert check_tool("ripgrep", tracker) is True
        tracker.complete.assert_called_once_with("ripgrep", "available")

    def test_tracker_errored_when_missing(self):
        tracker = MagicMock()
        with patch("shutil.which", return_value=None):
            assert check_tool("ripgrep", tracker) is False
        tracker.error.assert_called_once_with("ripgrep", "not found")

    def test_kiro_cli_accepts_kiro_fallback(self):
        def which(name):
            return "/usr/bin/kiro" if name == "kiro" else None

        with patch("shutil.which", side_effect=which):
            assert check_tool("kiro-cli") is True

    def test_kiro_cli_missing_both_names(self):
        with patch("shutil.which", return_value=None):
            assert check_tool("kiro-cli") is False


class TestIsGitRepo:
    """is_git_repo() path and subprocess handling."""

    def test_non_directory_returns_false(self, tmp_path):
        target = tmp_path / "file.txt"
        target.write_text("x")
        assert is_git_repo(target) is False

    def test_missing_path_returns_false(self, tmp_path):
        assert is_git_repo(tmp_path / "nope") is False

    def test_defaults_to_cwd(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        with patch("subprocess.run", return_value=MagicMock()) as run:
            assert is_git_repo() is True
        assert run.call_args.kwargs["cwd"] == tmp_path

    def test_git_missing_returns_false(self, tmp_path):
        with patch("subprocess.run", side_effect=FileNotFoundError):
            assert is_git_repo(tmp_path) is False

    def test_non_repo_returns_false(self, tmp_path):
        error = subprocess.CalledProcessError(128, ["git"])
        with patch("subprocess.run", side_effect=error):
            assert is_git_repo(tmp_path) is False


class TestInitGitRepo:
    """init_git_repo() success, failure, and cwd restoration."""

    def test_success_restores_cwd(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        project = tmp_path / "project"
        project.mkdir()
        with patch("subprocess.run", return_value=MagicMock()) as run:
            ok, err = init_git_repo(project)
        assert (ok, err) == (True, None)
        assert run.call_count == 3
        assert Path.cwd() == tmp_path

    def test_quiet_suppresses_console_output(self, tmp_path, monkeypatch, capsys):
        monkeypatch.chdir(tmp_path)
        with patch("subprocess.run", return_value=MagicMock()):
            assert init_git_repo(tmp_path, quiet=True)[0] is True
        assert capsys.readouterr().out == ""

    def test_failure_reports_stderr(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        error = subprocess.CalledProcessError(1, ["git", "init"], stderr="fatal: nope\n")
        with patch("subprocess.run", side_effect=error):
            ok, err = init_git_repo(tmp_path, quiet=True)
        assert ok is False
        assert "Exit code: 1" in err
        assert "Error: fatal: nope" in err
        assert Path.cwd() == tmp_path

    def test_failure_falls_back_to_stdout(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        error = subprocess.CalledProcessError(1, ["git", "commit"], output="nothing to commit\n")
        error.stderr = ""
        with patch("subprocess.run", side_effect=error):
            ok, err = init_git_repo(tmp_path, quiet=True)
        assert ok is False
        assert "Output: nothing to commit" in err


class TestHandleVscodeSettings:
    """handle_vscode_settings() copy / merge / recovery behaviour."""

    def _source(self, tmp_path, payload='{"a": 1}'):
        src = tmp_path / "source.json"
        src.write_text(payload, encoding="utf-8")
        return src

    def test_copies_when_destination_missing(self, tmp_path):
        src = self._source(tmp_path)
        dest = tmp_path / "settings.json"
        handle_vscode_settings(src, dest, ".vscode/settings.json")
        assert json.loads(dest.read_text()) == {"a": 1}

    def test_merges_into_existing_destination(self, tmp_path):
        src = self._source(tmp_path, '{"b": 2}')
        dest = tmp_path / "settings.json"
        dest.write_text('{"a": 1}', encoding="utf-8")
        handle_vscode_settings(src, dest, ".vscode/settings.json")
        assert json.loads(dest.read_text()) == {"a": 1, "b": 2}

    def test_merge_reads_jsonc_source(self, tmp_path):
        src = self._source(tmp_path, '{\n  // comment\n  "b": 2,\n}')
        dest = tmp_path / "settings.json"
        dest.write_text('{"a": 1}', encoding="utf-8")
        handle_vscode_settings(src, dest, ".vscode/settings.json")
        assert json.loads(dest.read_text()) == {"a": 1, "b": 2}

    def test_no_op_merge_leaves_file_untouched(self, tmp_path):
        src = self._source(tmp_path)
        dest = tmp_path / "settings.json"
        original = '{\n  // keep me\n  "a": 1\n}'
        dest.write_text(original, encoding="utf-8")
        handle_vscode_settings(src, dest, ".vscode/settings.json")
        assert dest.read_text() == original

    @pytest.mark.skipif(os.name == "nt", reason="POSIX mode bits")
    def test_merge_preserves_destination_mode(self, tmp_path):
        src = self._source(tmp_path, '{"b": 2}')
        dest = tmp_path / "settings.json"
        dest.write_text('{"a": 1}', encoding="utf-8")
        dest.chmod(0o640)
        handle_vscode_settings(src, dest, ".vscode/settings.json")
        assert stat.S_IMODE(dest.stat().st_mode) == 0o640

    def test_verbose_logs_merge(self, tmp_path, capsys):
        src = self._source(tmp_path, '{"b": 2}')
        dest = tmp_path / "settings.json"
        dest.write_text('{"a": 1}', encoding="utf-8")
        handle_vscode_settings(src, dest, ".vscode/settings.json", verbose=True)
        assert "Merged:" in capsys.readouterr().out

    def test_tracker_suppresses_logging(self, tmp_path, capsys):
        src = self._source(tmp_path, '{"b": 2}')
        dest = tmp_path / "settings.json"
        dest.write_text('{"a": 1}', encoding="utf-8")
        handle_vscode_settings(
            src, dest, ".vscode/settings.json", verbose=True, tracker=MagicMock()
        )
        assert capsys.readouterr().out == ""

    def test_unreadable_source_falls_back_to_copy(self, tmp_path):
        src = self._source(tmp_path, "{ not json at all ")
        dest = tmp_path / "settings.json"
        handle_vscode_settings(src, dest, ".vscode/settings.json")
        assert dest.read_text() == "{ not json at all "

    def test_write_failure_removes_temp_file(self, tmp_path):
        src = self._source(tmp_path, '{"b": 2}')
        dest = tmp_path / "settings.json"
        dest.write_text('{"a": 1}', encoding="utf-8")
        with patch("specify_cli._utils.os.replace", side_effect=OSError("disk full")):
            handle_vscode_settings(src, dest, ".vscode/settings.json")
        # Existing settings survive and no temp file is left behind.
        assert json.loads(dest.read_text()) == {"a": 1}
        assert list(tmp_path.glob("*.tmp")) == []


class TestMergeJsonFiles:
    """merge_json_files() guard rails and verbose diagnostics."""

    def test_missing_file_returns_new_content(self, tmp_path):
        assert merge_json_files(tmp_path / "absent.json", {"a": 1}) == {"a": 1}

    def test_non_dict_template_is_rejected(self, tmp_path):
        existing = tmp_path / "settings.json"
        existing.write_text('{"a": 1}')
        assert merge_json_files(existing, ["a"], verbose=True) is None

    def test_unparseable_existing_file_skips_merge(self, tmp_path, capsys):
        existing = tmp_path / "settings.json"
        existing.write_text("{ broken ")
        assert merge_json_files(existing, {"a": 1}, verbose=True) is None
        assert "Could not read or parse" in capsys.readouterr().out

    def test_non_object_existing_file_skips_merge(self, tmp_path, capsys):
        existing = tmp_path / "settings.json"
        existing.write_text("[1, 2, 3]")
        assert merge_json_files(existing, {"a": 1}, verbose=True) is None
        assert "not an object" in capsys.readouterr().out

    def test_race_deleted_after_exists_check(self, tmp_path):
        existing = tmp_path / "settings.json"
        existing.write_text('{"a": 1}')
        with patch("builtins.open", side_effect=FileNotFoundError):
            assert merge_json_files(existing, {"a": 1}) == {"a": 1}

    def test_verbose_reports_successful_merge(self, tmp_path, capsys):
        existing = tmp_path / "settings.json"
        existing.write_text('{"a": 1}')
        assert merge_json_files(existing, {"b": 2}, verbose=True) == {"a": 1, "b": 2}
        assert "Merged JSON file:" in capsys.readouterr().out


class TestDisplayProjectPath:
    """_display_project_path() normalisation rules."""

    def test_relative_path_is_returned_as_posix(self, tmp_path):
        assert _display_project_path(tmp_path, Path("a/b.md")) == "a/b.md"

    def test_absolute_path_under_root_is_relativized(self, tmp_path):
        assert _display_project_path(tmp_path, tmp_path / "a" / "b.md") == "a/b.md"

    def test_absolute_path_outside_root_is_returned_as_is(self, tmp_path):
        outside = (tmp_path.parent / "elsewhere" / "b.md").resolve()
        assert _display_project_path(tmp_path, outside) == outside.as_posix()

    def test_resolves_symlinked_root(self, tmp_path):
        real = tmp_path / "real"
        (real / "docs").mkdir(parents=True)
        target = real / "docs" / "spec.md"
        target.write_text("x")
        link = tmp_path / "link"
        try:
            link.symlink_to(real, target_is_directory=True)
        except (OSError, NotImplementedError):
            pytest.skip("symlinks unavailable")
        assert _display_project_path(link, target) == "docs/spec.md"

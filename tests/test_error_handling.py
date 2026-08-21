import importlib.metadata
import warnings

import pytest

from specify_cli._assets import get_speckit_version
from specify_cli._console import StepTracker
from specify_cli._utils import merge_json_files
from specify_cli.extensions import HookExecutor


def test_should_execute_hook_warns_and_skips_when_condition_evaluation_fails(
    tmp_path, monkeypatch
):
    executor = HookExecutor(tmp_path)

    def raise_on_evaluation(condition, extension_id):
        raise OSError("configuration unavailable")

    monkeypatch.setattr(executor, "_evaluate_condition", raise_on_evaluation)

    with pytest.warns(UserWarning, match="configuration unavailable") as caught:
        assert not executor.should_execute_hook(
            {
                "condition": "config.enabled is set",
                "extension": "example-extension",
            }
        )

    assert "example-extension" in str(caught[0].message)
    assert "config.enabled is set" in str(caught[0].message)


def test_merge_json_files_warns_for_unparseable_existing_file_with_verbose_false(
    tmp_path, capsys
):
    existing_file = tmp_path / "settings.json"
    existing_file.write_text('{"invalid"}', encoding="utf-8")

    assert merge_json_files(existing_file, {"enabled": True}, verbose=False) is None

    output = capsys.readouterr().out
    assert "Could not read or parse existing JSON" in output
    assert "settings.json" in output


def test_step_tracker_warns_once_and_detaches_failing_refresh_callback():
    tracker = StepTracker("test")

    def failing_refresh():
        raise RuntimeError("refresh unavailable")

    tracker.attach_refresh(failing_refresh)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        tracker._maybe_refresh()
        tracker._maybe_refresh()

    assert len(caught) == 1
    assert "refresh unavailable" in str(caught[0].message)
    assert tracker._refresh_cb is None


def test_get_speckit_version_returns_string_when_distribution_lookup_fails(
    monkeypatch,
):
    def distribution_not_found(distribution):
        raise importlib.metadata.PackageNotFoundError(distribution)

    monkeypatch.setattr(importlib.metadata, "version", distribution_not_found)

    version = get_speckit_version()

    assert isinstance(version, str)

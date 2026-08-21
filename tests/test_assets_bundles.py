"""Unit tests for bundle path resolution in ``specify_cli._assets``.

The module resolves bundled extensions / workflows / presets from either a
wheel's ``core_pack/`` directory or the source checkout, so both branches
are exercised here by pointing the module at temporary directories.
"""

import pytest

from specify_cli import _assets


@pytest.fixture
def fake_module_dir(tmp_path, monkeypatch):
    """Point ``_assets`` at a temporary package directory.

    ``_locate_core_pack()`` and ``_repo_root()`` are both derived from
    ``_assets.__file__``, so overriding it relocates the whole search.
    """
    pkg_dir = tmp_path / "site-packages" / "specify_cli"
    pkg_dir.mkdir(parents=True)
    monkeypatch.setattr(_assets, "__file__", str(pkg_dir / "_assets.py"))
    return pkg_dir


def _make_bundle(root: str, kind: str, bundle_id: str, marker: str, base):
    bundle = base / root / kind / bundle_id if root else base / kind / bundle_id
    bundle.mkdir(parents=True)
    (bundle / marker).write_text("id: x\n", encoding="utf-8")
    return bundle


class TestLocateCorePack:
    def test_returns_none_without_core_pack(self, fake_module_dir):
        assert _assets._locate_core_pack() is None

    def test_returns_core_pack_directory(self, fake_module_dir):
        core = fake_module_dir / "core_pack"
        core.mkdir()
        assert _assets._locate_core_pack() == core

    def test_ignores_non_directory_core_pack(self, fake_module_dir):
        (fake_module_dir / "core_pack").write_text("not a dir", encoding="utf-8")
        assert _assets._locate_core_pack() is None


class TestRepoRoot:
    def test_is_two_levels_above_package(self, fake_module_dir):
        assert _assets._repo_root() == fake_module_dir.parent.parent


@pytest.mark.parametrize(
    "locator,kind,marker",
    [
        ("_locate_bundled_extension", "extensions", "extension.yml"),
        ("_locate_bundled_workflow", "workflows", "workflow.yml"),
        ("_locate_bundled_preset", "presets", "preset.yml"),
    ],
)
class TestLocateBundled:
    """The three locators share resolution order and validation rules."""

    def test_found_in_core_pack(self, fake_module_dir, locator, kind, marker):
        expected = _make_bundle("core_pack", kind, "git", marker, fake_module_dir)
        assert getattr(_assets, locator)("git") == expected

    def test_falls_back_to_repo_root(self, fake_module_dir, locator, kind, marker):
        repo_root = fake_module_dir.parent.parent
        expected = _make_bundle("", kind, "git", marker, repo_root)
        assert getattr(_assets, locator)("git") == expected

    def test_core_pack_takes_precedence(self, fake_module_dir, locator, kind, marker):
        expected = _make_bundle("core_pack", kind, "git", marker, fake_module_dir)
        _make_bundle("", kind, "git", marker, fake_module_dir.parent.parent)
        assert getattr(_assets, locator)("git") == expected

    def test_missing_marker_file_is_not_a_bundle(self, fake_module_dir, locator, kind, marker):
        (fake_module_dir / "core_pack" / kind / "git").mkdir(parents=True)
        assert getattr(_assets, locator)("git") is None

    def test_unknown_id_returns_none(self, fake_module_dir, locator, kind, marker):
        assert getattr(_assets, locator)("nope") is None

    @pytest.mark.parametrize("bad_id", ["../escape", "Git", "git/../..", "", "git extension"])
    def test_invalid_ids_are_rejected(self, fake_module_dir, locator, kind, marker, bad_id):
        assert getattr(_assets, locator)(bad_id) is None


class TestWorkflowIdValidation:
    """Workflow IDs additionally forbid leading/trailing hyphens."""

    @pytest.mark.parametrize("bad_id", ["-git", "git-"])
    def test_hyphen_boundaries_rejected(self, fake_module_dir, bad_id):
        assert _assets._locate_bundled_workflow(bad_id) is None

    def test_inner_hyphen_allowed(self, fake_module_dir):
        expected = _make_bundle("core_pack", "workflows", "spec-kit", "workflow.yml", fake_module_dir)
        assert _assets._locate_bundled_workflow("spec-kit") == expected


class TestGetSpeckitVersion:
    def test_uses_installed_distribution_metadata(self, monkeypatch):
        monkeypatch.setattr(_assets.importlib.metadata, "version", lambda name: "9.9.9")
        assert _assets.get_speckit_version() == "9.9.9"

    def test_falls_back_to_pyproject(self, fake_module_dir, monkeypatch):
        def boom(name):
            raise _assets.importlib.metadata.PackageNotFoundError(name)

        monkeypatch.setattr(_assets.importlib.metadata, "version", boom)
        pyproject = fake_module_dir.parent.parent / "pyproject.toml"
        pyproject.write_text('[project]\nversion = "1.2.3"\n', encoding="utf-8")
        assert _assets.get_speckit_version() == "1.2.3"

    def test_unknown_when_pyproject_missing(self, fake_module_dir, monkeypatch):
        def boom(name):
            raise _assets.importlib.metadata.PackageNotFoundError(name)

        monkeypatch.setattr(_assets.importlib.metadata, "version", boom)
        assert _assets.get_speckit_version() == "unknown"

    def test_unknown_when_pyproject_unparseable(self, fake_module_dir, monkeypatch):
        def boom(name):
            raise _assets.importlib.metadata.PackageNotFoundError(name)

        monkeypatch.setattr(_assets.importlib.metadata, "version", boom)
        pyproject = fake_module_dir.parent.parent / "pyproject.toml"
        pyproject.write_text("this is not toml =", encoding="utf-8")
        assert _assets.get_speckit_version() == "unknown"

    def test_unknown_when_version_key_absent(self, fake_module_dir, monkeypatch):
        def boom(name):
            raise _assets.importlib.metadata.PackageNotFoundError(name)

        monkeypatch.setattr(_assets.importlib.metadata, "version", boom)
        pyproject = fake_module_dir.parent.parent / "pyproject.toml"
        pyproject.write_text('[project]\nname = "specify-cli"\n', encoding="utf-8")
        assert _assets.get_speckit_version() == "unknown"

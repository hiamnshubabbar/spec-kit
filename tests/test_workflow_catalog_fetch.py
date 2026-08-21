"""Unit tests for workflow catalog fetching, caching, and searching.

``test_workflows.py`` covers catalog *resolution*; this module covers the
network-facing half — per-URL caching, merge precedence, search, and the
registry — with ``open_url`` stubbed out so no requests are made.
"""

from __future__ import annotations

import io
import json
import time
from pathlib import Path

import pytest
import yaml

from specify_cli.authentication import http as auth_http
from specify_cli.workflows.catalog import (
    WorkflowCatalog,
    WorkflowCatalogEntry,
    WorkflowCatalogError,
    WorkflowRegistry,
    WorkflowValidationError,
)


@pytest.fixture
def project_dir(tmp_path):
    (tmp_path / ".specify").mkdir()
    return tmp_path


@pytest.fixture
def catalog(project_dir):
    return WorkflowCatalog(project_dir)


class _FakeResponse(io.BytesIO):
    def __init__(self, payload, url="https://example.com/catalog.json"):
        super().__init__(json.dumps(payload).encode("utf-8"))
        self._url = url

    def geturl(self):
        return self._url

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False


@pytest.fixture
def fake_open_url(monkeypatch):
    """Stub ``authentication.http.open_url`` with a scripted response list."""

    calls: list[str] = []
    responses: list = []

    def _open_url(url, timeout=None):
        calls.append(url)
        response = responses.pop(0) if responses else _FakeResponse({"workflows": {}})
        if isinstance(response, Exception):
            raise response
        return response

    monkeypatch.setattr(auth_http, "open_url", _open_url)

    class Controller:
        calls = None

        def queue(self, *items):
            responses.extend(items)

    controller = Controller()
    controller.calls = calls
    return controller


def _entry(url="https://example.com/catalog.json", name="test", install_allowed=True):
    return WorkflowCatalogEntry(url=url, name=name, priority=1, install_allowed=install_allowed)


class TestWorkflowRegistry:
    def test_defaults_when_no_file(self, project_dir):
        registry = WorkflowRegistry(project_dir)
        assert registry.list() == {}
        assert registry.data["schema_version"] == WorkflowRegistry.SCHEMA_VERSION

    def test_corrupted_registry_resets_to_default(self, project_dir):
        path = project_dir / ".specify" / "workflows" / WorkflowRegistry.REGISTRY_FILE
        path.parent.mkdir(parents=True)
        path.write_text("{ not json", encoding="utf-8")
        assert WorkflowRegistry(project_dir).list() == {}

    def test_add_persists_and_stamps_timestamps(self, project_dir):
        registry = WorkflowRegistry(project_dir)
        registry.add("speckit", {"version": "1.0"})
        stored = WorkflowRegistry(project_dir).get("speckit")
        assert stored["version"] == "1.0"
        assert stored["installed_at"] and stored["updated_at"]

    def test_update_preserves_installed_at(self, project_dir):
        registry = WorkflowRegistry(project_dir)
        registry.add("speckit", {"version": "1.0"})
        installed_at = registry.get("speckit")["installed_at"]
        registry.add("speckit", {"version": "2.0"})
        updated = registry.get("speckit")
        assert updated["installed_at"] == installed_at
        assert updated["version"] == "2.0"

    def test_is_installed_and_remove(self, project_dir):
        registry = WorkflowRegistry(project_dir)
        registry.add("speckit", {})
        assert registry.is_installed("speckit") is True
        assert registry.remove("speckit") is True
        assert registry.is_installed("speckit") is False

    def test_remove_unknown_returns_false(self, project_dir):
        assert WorkflowRegistry(project_dir).remove("nope") is False

    def test_get_unknown_returns_none(self, project_dir):
        assert WorkflowRegistry(project_dir).get("nope") is None

    def test_list_returns_a_copy(self, project_dir):
        registry = WorkflowRegistry(project_dir)
        registry.add("speckit", {})
        registry.list()["injected"] = {}
        assert "injected" not in registry.data["workflows"]


class TestCachePaths:
    def test_paths_are_hash_derived_and_stable(self, catalog):
        first = catalog._get_cache_paths("https://example.com/a.json")
        second = catalog._get_cache_paths("https://example.com/a.json")
        assert first == second

    def test_distinct_urls_get_distinct_paths(self, catalog):
        a, _ = catalog._get_cache_paths("https://example.com/a.json")
        b, _ = catalog._get_cache_paths("https://example.com/b.json")
        assert a != b

    def test_cache_invalid_without_meta(self, catalog):
        assert catalog._is_url_cache_valid("https://example.com/a.json") is False

    def test_cache_valid_within_ttl(self, catalog):
        url = "https://example.com/a.json"
        _, meta = catalog._get_cache_paths(url)
        meta.parent.mkdir(parents=True)
        meta.write_text(json.dumps({"fetched_at": time.time()}), encoding="utf-8")
        assert catalog._is_url_cache_valid(url) is True

    def test_cache_expired_beyond_ttl(self, catalog):
        url = "https://example.com/a.json"
        _, meta = catalog._get_cache_paths(url)
        meta.parent.mkdir(parents=True)
        stale = time.time() - WorkflowCatalog.CACHE_DURATION - 1
        meta.write_text(json.dumps({"fetched_at": stale}), encoding="utf-8")
        assert catalog._is_url_cache_valid(url) is False

    def test_corrupted_meta_is_invalid(self, catalog):
        url = "https://example.com/a.json"
        _, meta = catalog._get_cache_paths(url)
        meta.parent.mkdir(parents=True)
        meta.write_text("{ broken", encoding="utf-8")
        assert catalog._is_url_cache_valid(url) is False


class TestFetchSingleCatalog:
    def test_fetches_and_writes_cache(self, catalog, fake_open_url):
        payload = {"workflows": {"speckit": {"name": "Spec Kit"}}}
        fake_open_url.queue(_FakeResponse(payload))
        assert catalog._fetch_single_catalog(_entry()) == payload

        cache_file, meta_file = catalog._get_cache_paths(_entry().url)
        assert json.loads(cache_file.read_text()) == payload
        assert json.loads(meta_file.read_text())["url"] == _entry().url

    def test_second_call_uses_cache(self, catalog, fake_open_url):
        payload = {"workflows": {}}
        fake_open_url.queue(_FakeResponse(payload))
        catalog._fetch_single_catalog(_entry())
        catalog._fetch_single_catalog(_entry())
        assert len(fake_open_url.calls) == 1

    def test_force_refresh_bypasses_cache(self, catalog, fake_open_url):
        fake_open_url.queue(_FakeResponse({"workflows": {}}), _FakeResponse({"workflows": {"a": {}}}))
        catalog._fetch_single_catalog(_entry())
        data = catalog._fetch_single_catalog(_entry(), force_refresh=True)
        assert len(fake_open_url.calls) == 2
        assert "a" in data["workflows"]

    def test_corrupted_cache_falls_through_to_fetch(self, catalog, fake_open_url):
        url = _entry().url
        cache_file, meta_file = catalog._get_cache_paths(url)
        cache_file.parent.mkdir(parents=True)
        cache_file.write_text("{ broken", encoding="utf-8")
        meta_file.write_text(json.dumps({"fetched_at": time.time()}), encoding="utf-8")

        fake_open_url.queue(_FakeResponse({"workflows": {"a": {}}}))
        assert catalog._fetch_single_catalog(_entry()) == {"workflows": {"a": {}}}

    def test_network_failure_falls_back_to_stale_cache(self, catalog, fake_open_url):
        fake_open_url.queue(_FakeResponse({"workflows": {"cached": {}}}))
        catalog._fetch_single_catalog(_entry())

        fake_open_url.queue(OSError("network down"))
        data = catalog._fetch_single_catalog(_entry(), force_refresh=True)
        assert "cached" in data["workflows"]

    def test_network_failure_without_cache_raises(self, catalog, fake_open_url):
        fake_open_url.queue(OSError("network down"))
        with pytest.raises(WorkflowCatalogError, match="Failed to fetch catalog"):
            catalog._fetch_single_catalog(_entry())

    def test_unreadable_fallback_cache_raises(self, catalog, fake_open_url):
        url = _entry().url
        cache_file, _ = catalog._get_cache_paths(url)
        cache_file.parent.mkdir(parents=True)
        cache_file.write_text("{ broken", encoding="utf-8")

        fake_open_url.queue(OSError("network down"))
        with pytest.raises(WorkflowCatalogError, match="Failed to fetch catalog"):
            catalog._fetch_single_catalog(_entry())

    def test_non_object_payload_rejected(self, catalog, fake_open_url):
        fake_open_url.queue(_FakeResponse([1, 2, 3]))
        with pytest.raises(WorkflowCatalogError, match="not a valid JSON object"):
            catalog._fetch_single_catalog(_entry())

    def test_non_https_entry_rejected_before_request(self, catalog, fake_open_url):
        entry = _entry(url="http://evil.com/catalog.json")
        with pytest.raises(WorkflowCatalogError, match="non-HTTPS"):
            catalog._fetch_single_catalog(entry)
        assert fake_open_url.calls == []

    def test_redirect_to_non_https_rejected(self, catalog, fake_open_url):
        fake_open_url.queue(_FakeResponse({"workflows": {}}, url="http://evil.com/catalog.json"))
        with pytest.raises(WorkflowCatalogError, match="Failed to fetch catalog"):
            catalog._fetch_single_catalog(_entry())


class TestMergedWorkflows:
    def _write_stack(self, project_dir, *urls):
        config = {
            "catalogs": [
                {"url": url, "name": f"cat{i}", "priority": i + 1, "install_allowed": True}
                for i, url in enumerate(urls)
            ]
        }
        (project_dir / ".specify" / "workflow-catalogs.yml").write_text(yaml.dump(config))

    def test_lower_priority_number_wins(self, project_dir, fake_open_url):
        self._write_stack(project_dir, "https://a.example/c.json", "https://b.example/c.json")
        catalog = WorkflowCatalog(project_dir)
        # Fetch order is reversed (lowest priority first), so queue accordingly.
        fake_open_url.queue(
            _FakeResponse({"workflows": {"wf": {"name": "from-b"}}}, url="https://b.example/c.json"),
            _FakeResponse({"workflows": {"wf": {"name": "from-a"}}}, url="https://a.example/c.json"),
        )
        merged = catalog._get_merged_workflows()
        assert merged["wf"]["name"] == "from-a"
        assert merged["wf"]["_catalog_name"] == "cat0"

    def test_list_format_is_supported(self, project_dir, fake_open_url):
        self._write_stack(project_dir, "https://a.example/c.json")
        catalog = WorkflowCatalog(project_dir)
        fake_open_url.queue(
            _FakeResponse(
                {"workflows": [{"id": "wf", "name": "Listed"}, {"name": "no-id"}, "bogus"]},
                url="https://a.example/c.json",
            )
        )
        merged = catalog._get_merged_workflows()
        assert list(merged) == ["wf"]
        assert merged["wf"]["_install_allowed"] is True

    def test_non_dict_entries_are_skipped(self, project_dir, fake_open_url):
        self._write_stack(project_dir, "https://a.example/c.json")
        fake_open_url.queue(
            _FakeResponse({"workflows": {"wf": "bogus", "ok": {"name": "Ok"}}}, url="https://a.example/c.json")
        )
        assert list(WorkflowCatalog(project_dir)._get_merged_workflows()) == ["ok"]

    def test_partial_failure_still_returns_results(self, project_dir, fake_open_url):
        self._write_stack(project_dir, "https://a.example/c.json", "https://b.example/c.json")
        catalog = WorkflowCatalog(project_dir)
        fake_open_url.queue(
            OSError("b is down"),
            _FakeResponse({"workflows": {"wf": {"name": "from-a"}}}, url="https://a.example/c.json"),
        )
        assert list(catalog._get_merged_workflows()) == ["wf"]

    def test_all_failures_raise(self, project_dir, fake_open_url):
        self._write_stack(project_dir, "https://a.example/c.json")
        catalog = WorkflowCatalog(project_dir)
        fake_open_url.queue(OSError("down"))
        with pytest.raises(WorkflowCatalogError, match="All configured catalogs failed"):
            catalog._get_merged_workflows()


class TestSearch:
    @pytest.fixture
    def stocked(self, project_dir, fake_open_url):
        (project_dir / ".specify" / "workflow-catalogs.yml").write_text(
            yaml.dump({"catalogs": [{"url": "https://a.example/c.json", "name": "cat"}]})
        )
        fake_open_url.queue(
            _FakeResponse(
                {
                    "workflows": {
                        "speckit": {
                            "name": "Spec Kit",
                            "description": "Full SDD flow",
                            "tags": ["Official", "sdd"],
                        },
                        "review": {"name": "Review", "description": "Code review", "tags": "not-a-list"},
                    }
                },
                url="https://a.example/c.json",
            )
        )
        return WorkflowCatalog(project_dir)

    def test_search_all(self, stocked):
        assert {wf["id"] for wf in stocked.search()} == {"speckit", "review"}

    def test_search_by_query_is_case_insensitive(self, stocked):
        assert [wf["id"] for wf in stocked.search(query="SPEC KIT")] == ["speckit"]

    def test_search_matches_description(self, stocked):
        assert [wf["id"] for wf in stocked.search(query="code review")] == ["review"]

    def test_search_no_match(self, stocked):
        assert stocked.search(query="nonexistent") == []

    def test_search_by_tag_is_case_insensitive(self, stocked):
        assert [wf["id"] for wf in stocked.search(tag="official")] == ["speckit"]

    def test_non_list_tags_are_ignored(self, stocked):
        assert [wf["id"] for wf in stocked.search(tag="not-a-list")] == []

    def test_get_workflow_info(self, stocked):
        info = stocked.get_workflow_info("speckit")
        assert info["id"] == "speckit"
        assert info["name"] == "Spec Kit"

    def test_get_workflow_info_unknown(self, stocked):
        assert stocked.get_workflow_info("nope") is None


class TestCatalogConfigErrors:
    def test_unreadable_config_raises(self, project_dir):
        (project_dir / ".specify" / "workflow-catalogs.yml").write_text("catalogs: [oops: :", encoding="utf-8")
        with pytest.raises(WorkflowValidationError, match="Failed to read catalog config"):
            WorkflowCatalog(project_dir).get_active_catalogs()

    def test_non_list_catalogs_raises(self, project_dir):
        (project_dir / ".specify" / "workflow-catalogs.yml").write_text(
            yaml.dump({"catalogs": {"url": "https://a.example/c.json"}})
        )
        with pytest.raises(WorkflowValidationError, match="must be a list"):
            WorkflowCatalog(project_dir).get_active_catalogs()

    def test_non_mapping_entry_raises(self, project_dir):
        (project_dir / ".specify" / "workflow-catalogs.yml").write_text(
            yaml.dump({"catalogs": ["https://a.example/c.json"]})
        )
        with pytest.raises(WorkflowValidationError, match="expected a mapping"):
            WorkflowCatalog(project_dir).get_active_catalogs()

    def test_non_integer_priority_raises(self, project_dir):
        (project_dir / ".specify" / "workflow-catalogs.yml").write_text(
            yaml.dump({"catalogs": [{"url": "https://a.example/c.json", "priority": "high"}]})
        )
        with pytest.raises(WorkflowValidationError, match="expected integer"):
            WorkflowCatalog(project_dir).get_active_catalogs()

    def test_entries_without_urls_raise(self, project_dir):
        (project_dir / ".specify" / "workflow-catalogs.yml").write_text(
            yaml.dump({"catalogs": [{"name": "no-url"}]})
        )
        with pytest.raises(WorkflowValidationError, match="none have valid URLs"):
            WorkflowCatalog(project_dir).get_active_catalogs()

    def test_empty_catalogs_falls_back_to_defaults(self, project_dir):
        (project_dir / ".specify" / "workflow-catalogs.yml").write_text(yaml.dump({"catalogs": []}))
        names = [e.name for e in WorkflowCatalog(project_dir).get_active_catalogs()]
        assert names == ["default", "community"]

    def test_entries_are_sorted_by_priority(self, project_dir):
        (project_dir / ".specify" / "workflow-catalogs.yml").write_text(
            yaml.dump(
                {
                    "catalogs": [
                        {"url": "https://b.example/c.json", "name": "second", "priority": 5},
                        {"url": "https://a.example/c.json", "name": "first", "priority": 1},
                    ]
                }
            )
        )
        names = [e.name for e in WorkflowCatalog(project_dir).get_active_catalogs()]
        assert names == ["first", "second"]

    @pytest.mark.parametrize("raw,expected", [("yes", True), ("TRUE", True), ("1", True), ("no", False)])
    def test_string_install_allowed_is_coerced(self, project_dir, raw, expected):
        (project_dir / ".specify" / "workflow-catalogs.yml").write_text(
            yaml.dump({"catalogs": [{"url": "https://a.example/c.json", "install_allowed": raw}]})
        )
        entries = WorkflowCatalog(project_dir).get_active_catalogs()
        assert entries[0].install_allowed is expected

    def test_default_entry_name_is_generated(self, project_dir):
        (project_dir / ".specify" / "workflow-catalogs.yml").write_text(
            yaml.dump({"catalogs": [{"url": "https://a.example/c.json"}]})
        )
        assert WorkflowCatalog(project_dir).get_active_catalogs()[0].name == "catalog-1"

    def test_user_level_config_used_when_project_config_absent(self, project_dir, tmp_path, monkeypatch):
        home = tmp_path / "home"
        (home / ".specify").mkdir(parents=True)
        (home / ".specify" / "workflow-catalogs.yml").write_text(
            yaml.dump({"catalogs": [{"url": "https://user.example/c.json", "name": "user"}]})
        )
        monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
        assert WorkflowCatalog(project_dir).get_active_catalogs()[0].name == "user"

    def test_url_without_host_rejected(self, catalog):
        with pytest.raises(WorkflowValidationError):
            catalog._validate_catalog_url("https:///catalog.json")


class TestAddRemoveCatalogGuards:
    def test_add_rejects_corrupted_config(self, project_dir):
        (project_dir / ".specify" / "workflow-catalogs.yml").write_text("- just\n- a\n- list\n")
        with pytest.raises(WorkflowValidationError, match="corrupted"):
            WorkflowCatalog(project_dir).add_catalog("https://a.example/c.json")

    def test_add_rejects_non_list_catalogs(self, project_dir):
        (project_dir / ".specify" / "workflow-catalogs.yml").write_text(
            yaml.dump({"catalogs": {"url": "x"}})
        )
        with pytest.raises(WorkflowValidationError, match="must be a list"):
            WorkflowCatalog(project_dir).add_catalog("https://a.example/c.json")

    def test_add_rejects_non_https(self, catalog):
        with pytest.raises(WorkflowValidationError, match="HTTPS"):
            catalog.add_catalog("http://evil.com/c.json")

    def test_add_derives_priority_from_maximum(self, catalog, project_dir):
        (project_dir / ".specify" / "workflow-catalogs.yml").write_text(
            yaml.dump({"catalogs": [{"url": "https://a.example/c.json", "priority": 9}, "bogus"]})
        )
        catalog.add_catalog("https://b.example/c.json", "second")
        data = yaml.safe_load((project_dir / ".specify" / "workflow-catalogs.yml").read_text())
        assert data["catalogs"][-1]["priority"] == 10

    def test_remove_without_config_raises(self, catalog):
        with pytest.raises(WorkflowValidationError, match="No catalog config file found"):
            catalog.remove_catalog(0)

    def test_remove_rejects_corrupted_config(self, project_dir):
        (project_dir / ".specify" / "workflow-catalogs.yml").write_text("- a\n- b\n")
        with pytest.raises(WorkflowValidationError, match="corrupted"):
            WorkflowCatalog(project_dir).remove_catalog(0)

    def test_remove_rejects_non_list_catalogs(self, project_dir):
        (project_dir / ".specify" / "workflow-catalogs.yml").write_text(
            yaml.dump({"catalogs": {"url": "x"}})
        )
        with pytest.raises(WorkflowValidationError, match="must be a list"):
            WorkflowCatalog(project_dir).remove_catalog(0)

    def test_remove_negative_index_rejected(self, catalog):
        catalog.add_catalog("https://a.example/c.json")
        with pytest.raises(WorkflowValidationError, match="out of range"):
            catalog.remove_catalog(-1)

    def test_remove_non_dict_entry_returns_generated_name(self, project_dir):
        (project_dir / ".specify" / "workflow-catalogs.yml").write_text(
            yaml.dump({"catalogs": ["bogus"]})
        )
        assert WorkflowCatalog(project_dir).remove_catalog(0) == "catalog-1"

    def test_remove_unnamed_entry_returns_generated_name(self, project_dir):
        (project_dir / ".specify" / "workflow-catalogs.yml").write_text(
            yaml.dump({"catalogs": [{"url": "https://a.example/c.json"}]})
        )
        assert WorkflowCatalog(project_dir).remove_catalog(0) == "catalog-1"

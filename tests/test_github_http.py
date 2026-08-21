"""Tests for GitHub-authenticated HTTP request helpers."""

import os
import urllib.request
from unittest.mock import MagicMock, patch

import pytest

from specify_cli._github_http import (
    _StripAuthOnRedirect,
    build_github_request,
    open_github_url,
)


class TestBuildGitHubRequest:
    """Tests for build_github_request() URL validation and auth handling."""

    # --- URL Validation Tests ---

    def test_empty_url_raises_value_error(self):
        """build_github_request() must reject an empty string URL."""
        with pytest.raises(ValueError, match="url must not be empty"):
            build_github_request("")

    def test_whitespace_url_raises_value_error(self):
        """build_github_request() must reject a whitespace-only URL."""
        with pytest.raises(ValueError, match="url must not be empty"):
            build_github_request("   ")

    def test_non_http_url_raises_value_error(self):
        """build_github_request() must reject URLs without http/https scheme."""
        with pytest.raises(ValueError, match="url must start with http"):
            build_github_request("not-a-url")

    def test_ftp_url_raises_value_error(self):
        """build_github_request() must reject ftp:// URLs."""
        with pytest.raises(ValueError, match="url must start with http"):
            build_github_request("ftp://github.com/file.zip")

    # --- Valid URL Tests ---

    def test_valid_https_url_returns_request(self):
        """build_github_request() must return a Request for a valid https URL."""
        req = build_github_request("https://github.com/github/spec-kit")
        assert req.full_url == "https://github.com/github/spec-kit"

    def test_valid_http_url_returns_request(self):
        """build_github_request() must accept http:// URLs."""
        req = build_github_request("http://example.com/file")
        assert req.full_url == "http://example.com/file"

    # --- Auth Header Tests ---

    def test_github_token_added_for_github_host(self):
        """Authorization header is set when GITHUB_TOKEN is present."""
        with patch.dict(os.environ, {"GITHUB_TOKEN": "test-token", "GH_TOKEN": ""}):
            req = build_github_request("https://github.com/github/spec-kit")
        assert req.get_header("Authorization") == "Bearer test-token"

    def test_gh_token_used_as_fallback(self):
        """GH_TOKEN is used when GITHUB_TOKEN is absent."""
        with patch.dict(os.environ, {"GITHUB_TOKEN": "", "GH_TOKEN": "fallback-token"}):
            req = build_github_request("https://github.com/github/spec-kit")
        assert req.get_header("Authorization") == "Bearer fallback-token"

    def test_no_auth_header_for_non_github_host(self):
        """Authorization header must NOT be set for non-GitHub URLs."""
        with patch.dict(os.environ, {"GITHUB_TOKEN": "test-token"}):
            req = build_github_request("https://example.com/file")
        assert req.get_header("Authorization") is None

    def test_no_auth_header_when_no_token(self):
        """No Authorization header when no token is set in environment."""
        with patch.dict(os.environ, {}, clear=True):
            req = build_github_request("https://github.com/github/spec-kit")
        assert req.get_header("Authorization") is None

    def test_missing_hostname_raises_value_error(self):
        """build_github_request() must reject URLs with valid scheme but no hostname."""
        with pytest.raises(ValueError, match="url must include a hostname"):
            build_github_request("http://")

class TestStripAuthOnRedirect:
    """Authorization must survive GitHub→GitHub hops and be dropped otherwise."""

    def _redirect(self, from_url, to_url, auth="Bearer test-token"):
        handler = _StripAuthOnRedirect()
        req = urllib.request.Request(from_url)
        if auth:
            req.add_header("Authorization", auth)
        return handler.redirect_request(req, MagicMock(), 302, "Found", {}, to_url)

    def test_auth_preserved_within_github_hosts(self):
        new_req = self._redirect(
            "https://github.com/o/r/archive/refs/tags/v1.zip",
            "https://codeload.github.com/o/r/zip/v1",
        )
        assert new_req.get_header("Authorization") == "Bearer test-token"

    def test_auth_stripped_for_third_party_host(self):
        new_req = self._redirect(
            "https://github.com/o/r/releases/download/v1/a.zip",
            "https://objects.githubusercontent.com/a.zip",
        )
        assert new_req.get_header("Authorization") is None

    def test_no_auth_header_stays_absent(self):
        new_req = self._redirect(
            "https://github.com/o/r", "https://api.github.com/repos/o/r", auth=None
        )
        assert new_req.get_header("Authorization") is None

    def test_host_matching_is_case_insensitive(self):
        new_req = self._redirect(
            "https://github.com/o/r", "https://API.GitHub.com/repos/o/r"
        )
        assert new_req.get_header("Authorization") == "Bearer test-token"

    def test_unsupported_redirect_returns_none(self):
        handler = _StripAuthOnRedirect()
        req = urllib.request.Request("https://github.com/o/r")
        with patch.object(
            urllib.request.HTTPRedirectHandler, "redirect_request", return_value=None
        ):
            assert handler.redirect_request(req, MagicMock(), 302, "Found", {}, "https://github.com/x") is None


class TestOpenGitHubUrl:
    """open_github_url() only installs the redirect handler when authenticating."""

    def test_unauthenticated_uses_plain_urlopen(self):
        with patch.dict(os.environ, {}, clear=True), patch(
            "urllib.request.urlopen"
        ) as urlopen, patch("urllib.request.build_opener") as build_opener:
            open_github_url("https://github.com/o/r", timeout=5)
        urlopen.assert_called_once()
        assert urlopen.call_args.kwargs["timeout"] == 5
        build_opener.assert_not_called()

    def test_authenticated_uses_strip_auth_opener(self):
        with patch.dict(os.environ, {"GITHUB_TOKEN": "test-token"}), patch(
            "urllib.request.build_opener"
        ) as build_opener, patch("urllib.request.urlopen") as urlopen:
            open_github_url("https://github.com/o/r")
        build_opener.assert_called_once_with(_StripAuthOnRedirect)
        build_opener.return_value.open.assert_called_once()
        urlopen.assert_not_called()

    def test_invalid_url_propagates_value_error(self):
        with pytest.raises(ValueError):
            open_github_url("ftp://github.com/o/r")

"""Unit tests for the sandboxed workflow expression evaluator.

Complements the high-level expression cases in ``test_workflows.py`` by
covering the filters, comparison coercion, literals, and dot-path edge
cases directly.
"""

from __future__ import annotations

import pytest

from specify_cli.workflows.base import StepContext
from specify_cli.workflows.expressions import (
    _filter_contains,
    _filter_default,
    _filter_join,
    _filter_map,
    _resolve_dot_path,
    _safe_compare,
    evaluate_condition,
    evaluate_expression,
)


@pytest.fixture
def context():
    return StepContext(
        inputs={"feature": "auth", "count": "7", "empty": ""},
        steps={
            "plan": {
                "output": {
                    "tasks": [{"result": {"status": "done"}}, {"result": {"status": "failed"}}],
                    "files": ["a.md", "b.md"],
                    "total": 3,
                }
            }
        },
        item={"name": "task-1"},
        fan_in={"results": [1, 2]},
    )


class TestFilterDefault:
    @pytest.mark.parametrize("value", [None, ""])
    def test_replaces_empty_values(self, value):
        assert _filter_default(value, "fallback") == "fallback"

    def test_defaults_to_empty_string(self):
        assert _filter_default(None) == ""

    @pytest.mark.parametrize("value", ["x", 0, False, []])
    def test_preserves_other_values(self, value):
        assert _filter_default(value, "fallback") == value


class TestFilterJoin:
    def test_joins_list_with_default_separator(self):
        assert _filter_join(["a", "b"]) == "a, b"

    def test_joins_with_custom_separator(self):
        assert _filter_join([1, 2, 3], "-") == "1-2-3"

    def test_stringifies_non_list(self):
        assert _filter_join(42) == "42"


class TestFilterMap:
    def test_maps_plain_attribute(self):
        assert _filter_map([{"id": "a"}, {"id": "b"}], "id") == ["a", "b"]

    def test_maps_dotted_attribute(self):
        items = [{"result": {"status": "done"}}, {"result": {"status": "failed"}}]
        assert _filter_map(items, "result.status") == ["done", "failed"]

    def test_missing_attribute_yields_none(self):
        assert _filter_map([{"id": "a"}], "missing") == [None]

    def test_dotted_path_through_non_dict_yields_none(self):
        assert _filter_map([{"result": "scalar"}], "result.status") == [None]

    def test_non_dict_items_pass_through(self):
        assert _filter_map(["a", 1], "id") == ["a", 1]

    def test_non_list_returns_empty_list(self):
        assert _filter_map("not-a-list", "id") == []


class TestFilterContains:
    def test_substring_of_string(self):
        assert _filter_contains("hello world", "world") is True

    def test_membership_in_list(self):
        assert _filter_contains(["a", "b"], "b") is True

    def test_absent_value(self):
        assert _filter_contains(["a"], "b") is False

    def test_unsupported_type_is_false(self):
        assert _filter_contains(42, "4") is False


class TestResolveDotPath:
    def test_nested_dict_access(self):
        assert _resolve_dot_path({"a": {"b": "c"}}, "a.b") == "c"

    def test_list_index_access(self):
        assert _resolve_dot_path({"tasks": ["x", "y"]}, "tasks[1]") == "y"

    def test_out_of_range_index_is_none(self):
        assert _resolve_dot_path({"tasks": ["x"]}, "tasks[3]") is None

    def test_index_on_non_list_is_none(self):
        assert _resolve_dot_path({"tasks": {"a": 1}}, "tasks[0]") is None

    def test_index_on_non_dict_root_is_none(self):
        assert _resolve_dot_path("scalar", "tasks[0]") is None

    def test_traversal_through_scalar_is_none(self):
        assert _resolve_dot_path({"a": "scalar"}, "a.b") is None

    def test_missing_key_is_none(self):
        assert _resolve_dot_path({"a": 1}, "b") is None


class TestSafeCompare:
    def test_numeric_strings_are_coerced(self):
        assert _safe_compare("10", 5, ">") is True

    def test_float_strings_are_coerced(self):
        assert _safe_compare("1.5", "1.25", ">") is True

    def test_non_numeric_string_is_false(self):
        assert _safe_compare("abc", 1, ">") is False

    def test_incomparable_types_are_false(self):
        assert _safe_compare(None, 1, "<") is False

    def test_unknown_operator_is_false(self):
        assert _safe_compare(1, 2, "<>") is False

    @pytest.mark.parametrize(
        "left,right,op,expected",
        [(1, 2, "<", True), (2, 2, ">=", True), (1, 2, ">=", False), (2, 2, "<=", True)],
    )
    def test_operators(self, left, right, op, expected):
        assert _safe_compare(left, right, op) is expected


class TestEvaluateExpression:
    def test_non_string_template_returned_unchanged(self, context):
        assert evaluate_expression(42, context) == 42

    def test_single_expression_preserves_type(self, context):
        assert evaluate_expression("{{ steps.plan.output.total }}", context) == 3

    def test_interpolation_returns_string(self, context):
        result = evaluate_expression("feature={{ inputs.feature }} n={{ steps.plan.output.total }}", context)
        assert result == "feature=auth n=3"

    def test_missing_value_interpolates_to_empty_string(self, context):
        assert evaluate_expression("[{{ inputs.missing }}]", context) == "[]"

    def test_item_and_fan_in_namespaces(self, context):
        assert evaluate_expression("{{ item.name }}", context) == "task-1"
        assert evaluate_expression("{{ fan_in.results[0] }}", context) == 1

    def test_namespace_from_object_without_workflow_attributes(self):
        assert evaluate_expression("{{ inputs.a }}", object()) is None

    def test_quoted_string_with_pipe_is_a_literal(self, context):
        assert evaluate_expression("{{ 'a | b' }}", context) == "a | b"

    def test_quoted_string_with_operator_keyword_is_a_literal(self, context):
        assert evaluate_expression('{{ "a and b" }}', context) == "a and b"

    def test_default_filter_with_argument(self, context):
        assert evaluate_expression("{{ inputs.empty | default('none') }}", context) == "none"

    def test_default_filter_without_argument(self, context):
        assert evaluate_expression("{{ inputs.missing | default }}", context) == ""

    def test_unknown_filter_returns_value(self, context):
        assert evaluate_expression("{{ inputs.feature | upper }}", context) == "auth"

    def test_unknown_filter_with_args_returns_value(self, context):
        assert evaluate_expression("{{ inputs.feature | truncate(3) }}", context) == "auth"

    def test_join_filter(self, context):
        assert evaluate_expression("{{ steps.plan.output.files | join(' + ') }}", context) == "a.md + b.md"

    def test_map_filter(self, context):
        result = evaluate_expression("{{ steps.plan.output.tasks | map('result.status') }}", context)
        assert result == ["done", "failed"]

    def test_contains_filter(self, context):
        assert evaluate_expression("{{ steps.plan.output.files | contains('a.md') }}", context) is True

    @pytest.mark.parametrize(
        "expr,expected",
        [
            ("1 == 1", True),
            ("1 != 2", True),
            ("inputs.count > 3", True),
            ("inputs.count < 3", False),
            ("inputs.count >= 7", True),
            ("inputs.count <= 6", False),
            ("'a.md' in steps.plan.output.files", True),
            ("'z.md' not in steps.plan.output.files", True),
            ("'x' in inputs.missing", False),
            ("'x' not in inputs.missing", True),
        ],
    )
    def test_comparisons(self, context, expr, expected):
        assert evaluate_expression("{{ " + expr + " }}", context) is expected

    @pytest.mark.parametrize(
        "expr,expected",
        [
            ("true and true", True),
            ("true and false", False),
            ("false or true", True),
            ("false or false", False),
            ("not false", True),
            ("not inputs.feature", False),
            # 'or' binds loosest: false or (true and true)
            ("false or true and true", True),
        ],
    )
    def test_boolean_operators(self, context, expr, expected):
        assert evaluate_expression("{{ " + expr + " }}", context) is expected

    @pytest.mark.parametrize(
        "expr,expected",
        [
            ("42", 42),
            ("4.5", 4.5),
            ("true", True),
            ("TRUE", True),
            ("false", False),
            ("none", None),
            ("null", None),
        ],
    )
    def test_literals(self, context, expr, expected):
        assert evaluate_expression("{{ " + expr + " }}", context) == expected

    def test_empty_list_literal(self, context):
        assert evaluate_expression("{{ [] }}", context) == []

    def test_list_literal_with_items(self, context):
        assert evaluate_expression("{{ [1, 'two', true] }}", context) == [1, "two", True]


class TestEvaluateCondition:
    def test_bare_false_string_is_false(self, context):
        assert evaluate_condition("false", context) is False

    def test_bare_true_string_is_true(self, context):
        assert evaluate_condition("TRUE", context) is True

    def test_other_strings_are_truthy(self, context):
        assert evaluate_condition("anything", context) is True

    def test_empty_result_is_false(self, context):
        assert evaluate_condition("{{ inputs.missing }}", context) is False

    def test_expression_result_is_coerced(self, context):
        assert evaluate_condition("{{ steps.plan.output.total > 1 }}", context) is True

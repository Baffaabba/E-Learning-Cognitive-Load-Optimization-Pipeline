"""Tests for LLMAdvisor._parse_json."""

import pytest

from tribe_2.llm import LLMAdvisor


class TestParseJson:
    def test_valid_json(self):
        raw = '{"score": 42, "winner": "A"}'
        result = LLMAdvisor._parse_json(raw)
        assert result == {"score": 42, "winner": "A"}

    def test_markdown_fenced_json(self):
        raw = '```json\n{"score": 42}\n```'
        result = LLMAdvisor._parse_json(raw)
        assert result == {"score": 42}

    def test_plain_fence_no_lang(self):
        raw = "```\n{\"key\": \"value\"}\n```"
        result = LLMAdvisor._parse_json(raw)
        assert result == {"key": "value"}

    def test_truncated_json_returns_parse_error(self):
        raw = '{"intrinsic_load": 45, "extraneous_load":'  # truncated
        result = LLMAdvisor._parse_json(raw)
        assert "_parse_error" in result
        assert "_raw_response" in result
        assert result["_raw_response"] == raw

    def test_empty_string_returns_parse_error(self):
        result = LLMAdvisor._parse_json("")
        assert "_parse_error" in result

    def test_prose_response_returns_parse_error(self):
        raw = "I cannot provide a JSON response at this time."
        result = LLMAdvisor._parse_json(raw)
        assert "_parse_error" in result

    def test_nested_json(self):
        raw = '{"scores": {"intrinsic": 50, "germane": 70}, "winner": "B"}'
        result = LLMAdvisor._parse_json(raw)
        assert result["scores"]["intrinsic"] == 50
        assert result["winner"] == "B"

    def test_whitespace_padded_json(self):
        raw = "   { \"x\": 1 }   "
        result = LLMAdvisor._parse_json(raw)
        assert result == {"x": 1}

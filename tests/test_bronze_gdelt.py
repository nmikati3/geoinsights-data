"""Unit tests for geoinsights_data.bronze.gdelt module."""

import pytest
import pandas as pd
from datetime import datetime, timezone
from unittest.mock import patch, MagicMock

from geoinsights_data.bronze.gdelt import (
    _regex_literal,
    generate_keyword_filters,
    _day_timestamp,
)


class TestRegexLiteral:
    """Tests for _regex_literal function."""

    def test_escapes_special_characters(self):
        assert _regex_literal("test.keyword") == "test\\.keyword"
        assert _regex_literal("test*keyword") == "test\\*keyword"
        assert _regex_literal("test+keyword") == "test\\+keyword"
        assert _regex_literal("test?keyword") == "test\\?keyword"

    def test_escapes_parentheses(self):
        assert _regex_literal("test(keyword)") == "test\\(keyword\\)"

    def test_escapes_brackets(self):
        assert _regex_literal("test[keyword]") == "test\\[keyword\\]"

    def test_escapes_backslash(self):
        assert _regex_literal("test\\keyword") == "test\\\\keyword"

    def test_empty_string_raises_error(self):
        with pytest.raises(ValueError, match="non-empty strings"):
            _regex_literal("")

    def test_none_raises_error(self):
        with pytest.raises(ValueError, match="non-empty strings"):
            _regex_literal(None)

    def test_non_string_raises_error(self):
        with pytest.raises(ValueError, match="non-empty strings"):
            _regex_literal(123)

    def test_simple_string_unchanged(self):
        assert _regex_literal("cyberattack") == "cyberattack"
        assert _regex_literal("ransomware") == "ransomware"


class TestGenerateKeywordFilters:
    """Tests for generate_keyword_filters function."""

    def test_single_language_keywords(self):
        keywords = {"english": ["cyberattack", "ransomware"]}
        filters, params = generate_keyword_filters(keywords)
        
        assert len(filters) == 1
        assert len(params) == 1
        assert "REGEXP_CONTAINS" in filters[0]
        assert "LOWER(DocumentIdentifier)" in filters[0]
        assert "keywords_0" in filters[0]
        
        # Check the parameter
        assert params[0].name == "keywords_0"
        assert params[0].type_ == "STRING"
        assert "cyberattack|ransomware" in params[0].value

    def test_multiple_languages(self):
        keywords = {
            "english": ["cyberattack", "ransomware"],
            "spanish": ["ciberataque"],
            "french": ["cyberattaque"]
        }
        filters, params = generate_keyword_filters(keywords)
        
        assert len(filters) == 3
        assert len(params) == 3
        
        # Check filter names are sequential
        assert "keywords_0" in filters[0]
        assert "keywords_1" in filters[1]
        assert "keywords_2" in filters[2]

    def test_empty_language_skipped(self):
        keywords = {
            "english": ["cyberattack"],
            "spanish": [],
            "french": ["cyberattaque"]
        }
        filters, params = generate_keyword_filters(keywords)
        
        assert len(filters) == 2
        assert len(params) == 2

    def test_all_empty_raises_error(self):
        keywords = {
            "english": [],
            "spanish": []
        }
        with pytest.raises(ValueError, match="no keywords"):
            generate_keyword_filters(keywords)

    def test_empty_dict_raises_error(self):
        with pytest.raises(ValueError, match="no keywords"):
            generate_keyword_filters({})

    def test_special_characters_escaped(self):
        keywords = {"english": ["test.keyword", "test*keyword"]}
        filters, params = generate_keyword_filters(keywords)
        
        assert len(filters) == 1
        assert len(params) == 1
        # The pattern should have escaped special characters
        assert "test\\.keyword|test\\*keyword" in params[0].value


class TestDayTimestamp:
    """Tests for _day_timestamp function."""

    def test_string_date(self):
        result = _day_timestamp("2024-01-15")
        expected = datetime(2024, 1, 15, tzinfo=timezone.utc)
        assert result == expected

    def test_datetime_object(self):
        result = _day_timestamp(datetime(2024, 1, 15))
        expected = datetime(2024, 1, 15, tzinfo=timezone.utc)
        assert result == expected

    def test_pandas_timestamp(self):
        result = _day_timestamp(pd.Timestamp("2024-01-15"))
        expected = datetime(2024, 1, 15, tzinfo=timezone.utc)
        assert result == expected

    def test_invalid_date_raises_error(self):
        with pytest.raises(ValueError, match="query date is missing"):
            _day_timestamp(pd.NaT)

    def test_none_raises_error(self):
        with pytest.raises(ValueError, match="query date is missing"):
            _day_timestamp(None)



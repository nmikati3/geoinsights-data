"""Unit tests for geoinsights_data.bronze.run module."""

import pytest
import os
from datetime import datetime, timedelta, timezone
from unittest.mock import patch, MagicMock, mock_open

from geoinsights_data.bronze.run import (
    collect,
    main,
    DOMAINS,
    WINDOW_DAYS,
)


class TestCollect:
    """Tests for collect function."""

    @patch("geoinsights_data.bronze.run.get_bucket")
    @patch("geoinsights_data.bronze.run.get_watermark")
    @patch("geoinsights_data.bronze.run.write_watermark")
    @patch("geoinsights_data.bronze.run.query_gdelt")
    def test_collect_success(
        self,
        mock_query_gdelt,
        mock_write_watermark,
        mock_get_watermark,
        mock_get_bucket,
    ):
        """Test successful collection with valid watermark."""
        # Setup mocks
        mock_bucket = MagicMock()
        mock_bucket.name = "test-bucket"
        mock_get_bucket.return_value = mock_bucket

        mock_get_watermark.return_value = "2024-01-10"

        # Call collect
        collect("bronze/cyber", "cyber_keywords.yaml")

        # Verify get_watermark was called with correct path
        mock_get_watermark.assert_called_once_with(
            "bronze/cyber/watermark.json",
            mock_bucket
        )

        # Verify query_gdelt was called
        assert mock_query_gdelt.call_count == 1
        call_args = mock_query_gdelt.call_args
        assert call_args[0][0] == "cyber_keywords.yaml"

        # Verify write_watermark was called to update the watermark:
        # (path, queried_through, bucket), advanced to the window end.
        mock_write_watermark.assert_called_once()
        write_call_args = mock_write_watermark.call_args
        assert write_call_args[0][0] == "bronze/cyber/watermark.json"
        assert write_call_args[0][2] == mock_bucket
        assert write_call_args[0][1] == call_args[0][3].isoformat()

    @patch("geoinsights_data.bronze.run.get_bucket")
    @patch("geoinsights_data.bronze.run.get_watermark")
    @patch("geoinsights_data.bronze.run.write_watermark")
    @patch("geoinsights_data.bronze.run.query_gdelt")
    def test_collect_watermark_at_today(
        self,
        mock_query_gdelt,
        mock_write_watermark,
        mock_get_watermark,
        mock_get_bucket,
    ):
        """Test that collect queries for a single day when watermark is at today."""
        mock_bucket = MagicMock()
        mock_bucket.name = "test-bucket"
        mock_get_bucket.return_value = mock_bucket

        today = datetime.now(timezone.utc).date()
        mock_get_watermark.return_value = today.isoformat()

        collect("bronze/cyber", "cyber_keywords.yaml")

        # When watermark is at today, it queries for a single day (today to today)
        mock_query_gdelt.assert_called_once()
        call_args = mock_query_gdelt.call_args
        start_date = call_args[0][1]
        end_date = call_args[0][3]
        assert start_date == today
        assert end_date == today

    @patch("geoinsights_data.bronze.run.get_bucket")
    @patch("geoinsights_data.bronze.run.get_watermark")
    def test_collect_watermark_in_future(
        self,
        mock_get_watermark,
        mock_get_bucket,
    ):
        """Test that collect does nothing when watermark is in the future."""
        mock_bucket = MagicMock()
        mock_bucket.name = "test-bucket"
        mock_get_bucket.return_value = mock_bucket

        future_date = datetime.now(timezone.utc).date() + timedelta(days=1)
        mock_get_watermark.return_value = future_date.isoformat()

        with patch("geoinsights_data.bronze.run.query_gdelt") as mock_query:
            with patch("geoinsights_data.bronze.run.write_watermark") as mock_write:
                collect("bronze/cyber", "cyber_keywords.yaml")

                # Should not query or write
                mock_query.assert_not_called()
                mock_write.assert_not_called()

    @patch("geoinsights_data.bronze.run.get_bucket")
    @patch("geoinsights_data.bronze.run.get_watermark")
    @patch("geoinsights_data.bronze.run.write_watermark")
    @patch("geoinsights_data.bronze.run.query_gdelt")
    def test_collect_window_days(
        self,
        mock_query_gdelt,
        mock_write_watermark,
        mock_get_watermark,
        mock_get_bucket,
    ):
        """Test that the date window is correctly calculated."""
        mock_bucket = MagicMock()
        mock_bucket.name = "test-bucket"
        mock_get_bucket.return_value = mock_bucket

        start_date = datetime(2024, 1, 10)
        mock_get_watermark.return_value = start_date.date().isoformat()

        collect("bronze/cyber", "cyber_keywords.yaml")

        # Verify query_gdelt was called with correct start and end dates
        assert mock_query_gdelt.call_count == 1
        call_args = mock_query_gdelt.call_args

        # First arg is yaml_path, second is start_date, third is destination_path, fourth is end_date
        queried_start = call_args[0][1]
        queried_end = call_args[0][3]

        expected_end = min(
            start_date.date() + timedelta(days=WINDOW_DAYS),
            datetime.now(timezone.utc).date()
        )
        assert queried_start == start_date.date()
        assert queried_end == expected_end

    @patch("geoinsights_data.bronze.run.get_bucket")
    @patch("geoinsights_data.bronze.run.get_watermark")
    def test_collect_destination_path_format(
        self,
        mock_get_watermark,
        mock_get_bucket,
    ):
        """Test that the destination path is correctly formatted."""
        mock_bucket = MagicMock()
        mock_bucket.name = "test-bucket"
        mock_get_bucket.return_value = mock_bucket

        start_date = datetime(2024, 1, 10)
        mock_get_watermark.return_value = start_date.date().isoformat()

        with patch("geoinsights_data.bronze.run.query_gdelt") as mock_query:
            with patch("geoinsights_data.bronze.run.write_watermark"):
                collect("bronze/cyber", "cyber_keywords.yaml")

                call_args = mock_query.call_args
                destination_path = call_args[0][2]

                today = datetime.now(timezone.utc).date()
                expected_prefix = f"bronze/cyber/run_date={today.isoformat()}/raw_events_"
                assert destination_path.startswith(expected_prefix)
                assert destination_path.endswith(".parquet")

    @patch("geoinsights_data.bronze.run.get_bucket")
    @patch("geoinsights_data.bronze.run.get_watermark")
    def test_collect_invalid_watermark_date(
        self,
        mock_get_watermark,
        mock_get_bucket,
    ):
        """Test that invalid watermark date raises an error."""
        mock_bucket = MagicMock()
        mock_get_bucket.return_value = mock_bucket

        mock_get_watermark.return_value = "invalid-date"

        with pytest.raises(ValueError):
            collect("bronze/cyber", "cyber_keywords.yaml")

    @patch("geoinsights_data.bronze.run.get_bucket")
    @patch("geoinsights_data.bronze.run.get_watermark")
    def test_collect_missing_watermark(
        self,
        mock_get_watermark,
        mock_get_bucket,
    ):
        """Test that a missing watermark raises a clear error."""
        mock_bucket = MagicMock()
        mock_bucket.name = "test-bucket"
        mock_get_bucket.return_value = mock_bucket

        mock_get_watermark.return_value = None

        with pytest.raises(ValueError, match="No watermark"):
            collect("bronze/cyber", "cyber_keywords.yaml")


class TestMain:
    """Tests for main function."""

    @patch.dict(os.environ, {"CLOUD_RUN_TASK_INDEX": "0"})
    @patch("geoinsights_data.bronze.run.collect")
    def test_main_valid_task_index(self, mock_collect):
        """Test main with valid task index."""
        main()

        mock_collect.assert_called_once_with("bronze/cyber", "cyber_keywords.yaml")

    @patch.dict(os.environ, {"CLOUD_RUN_TASK_INDEX": "1"})
    @patch("geoinsights_data.bronze.run.collect")
    def test_main_second_task_index(self, mock_collect):
        """Test main with second task index."""
        main()

        mock_collect.assert_called_once_with("bronze/military_aid", "military_aid_keywords.yaml")

    @patch.dict(os.environ, {"CLOUD_RUN_TASK_INDEX": "4"})
    @patch("geoinsights_data.bronze.run.collect")
    def test_main_last_task_index(self, mock_collect):
        """Test main with last valid task index."""
        main()

        mock_collect.assert_called_once_with("bronze/summits", "summits_keywords.yaml")

    @patch.dict(os.environ, {}, clear=True)
    def test_main_missing_env_var(self):
        """Test main when CLOUD_RUN_TASK_INDEX is not set."""
        with pytest.raises(ValueError, match="CLOUD_RUN_TASK_INDEX is not set"):
            main()

    @patch.dict(os.environ, {"CLOUD_RUN_TASK_INDEX": "invalid"})
    def test_main_non_integer_task_index(self):
        """Test main with non-integer task index."""
        with pytest.raises(ValueError, match="must be an integer"):
            main()

    @patch.dict(os.environ, {"CLOUD_RUN_TASK_INDEX": "-1"})
    def test_main_negative_task_index(self):
        """Test main with negative task index."""
        with pytest.raises(ValueError, match="must be an integer"):
            main()

    @patch.dict(os.environ, {"CLOUD_RUN_TASK_INDEX": "5"})
    def test_main_out_of_range_task_index(self):
        """Test main with out-of-range task index."""
        with pytest.raises(ValueError, match="must be an integer"):
            main()

    @patch.dict(os.environ, {"CLOUD_RUN_TASK_INDEX": "999"})
    def test_main_very_large_task_index(self):
        """Test main with very large task index."""
        with pytest.raises(ValueError, match="must be an integer"):
            main()


class TestDomains:
    """Tests for DOMAINS constant."""

    def test_domains_structure(self):
        """Test that DOMAINS has the expected structure."""
        assert len(DOMAINS) == 5

        for directory, yaml_file in DOMAINS:
            assert directory.startswith("bronze/")
            assert yaml_file.endswith(".yaml")
            assert isinstance(directory, str)
            assert isinstance(yaml_file, str)

    def test_domains_content(self):
        """Test that DOMAINS contains the expected domains."""
        expected_domains = [
            ("bronze/cyber", "cyber_keywords.yaml"),
            ("bronze/military_aid", "military_aid_keywords.yaml"),
            ("bronze/military_offensive", "military_offensive_keywords.yaml"),
            ("bronze/sanctions", "sanctions_keywords.yaml"),
            ("bronze/summits", "summits_keywords.yaml"),
        ]
        assert list(DOMAINS) == expected_domains


class TestWindowDays:
    """Tests for WINDOW_DAYS constant."""

    def test_window_days_value(self):
        """Test that WINDOW_DAYS is set to 2."""
        assert WINDOW_DAYS == 2

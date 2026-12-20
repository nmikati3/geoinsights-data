"""Unit tests for geoinsights_data.silver.preprocess.run module."""

from unittest.mock import patch

import pytest

from geoinsights_data.silver.preprocess.collect import (
    get_silver_watermark,
    silver_daily_path,
    write_silver_watermark,
)
from geoinsights_data.silver.preprocess.run import DOMAINS, main, process_domain
from geoinsights_data.storage.cloud_storage import get_parquet_data
from tests.test_silver_collect import FakeBucket, _parquet_bytes, _sample_table

_FILE_A = "bronze/cyber/run_date=2024-01-03/raw_events_2024-01-01_2024-01-03.parquet"
_FILE_B = "bronze/cyber/run_date=2024-01-05/raw_events_2024-01-03_2024-01-05.parquet"
_OUT_A = silver_daily_path("cyber", "2024-01-03", "2024-01-01", "2024-01-03")
_OUT_B = silver_daily_path("cyber", "2024-01-05", "2024-01-03", "2024-01-05")


def _bronze_bucket():
    return FakeBucket({_FILE_B: _parquet_bytes(_sample_table(["rec-3", "rec-4"]))})


class TestProcessDomain:

    @pytest.fixture(autouse=True)
    def _no_network_translation(self):
        """process_domain calls the real translator otherwise (network I/O)."""
        with patch(
            "geoinsights_data.silver.preprocess.run.translate_dataset",
            side_effect=lambda df, **kwargs: df,
        ):
            yield

    def test_translation_step_is_invoked(self):
        bucket = _bronze_bucket()
        write_silver_watermark("cyber", "2024-01-03", bucket)
        with patch(
            "geoinsights_data.silver.preprocess.run.translate_dataset",
            side_effect=lambda df, **kwargs: df,
        ) as translate_mock:
            process_domain("cyber", bucket)
        translate_mock.assert_called_once()
        _, kwargs = translate_mock.call_args
        assert kwargs["bucket"] is bucket
        assert kwargs["cache_path"] == "silver/cyber/1_preprocessed/translation_cache.json"

    def test_preprocesses_new_bronze_into_daily_partition_and_advances_watermark(self):
        bucket = _bronze_bucket()
        write_silver_watermark("cyber", "2024-01-03", bucket)

        process_domain("cyber", bucket)

        preprocessed = get_parquet_data(_OUT_B, bucket)
        assert set(preprocessed["record_id"]) == {"rec-3", "rec-4"}
        assert "preprocessed_url" in preprocessed.columns
        assert get_silver_watermark("cyber", bucket) == "2024-01-05"
        # One file per day: no monolithic output, no 0_collected layer.
        assert not bucket.blob("silver/cyber/1_preprocessed/events.parquet").exists()
        assert not bucket.blob("silver/cyber/0_collected/events.parquet").exists()

    def test_no_new_data_writes_nothing_and_keeps_watermark(self):
        bucket = _bronze_bucket()
        write_silver_watermark("cyber", "2024-01-05", bucket)

        process_domain("cyber", bucket)

        assert not bucket.blob(_OUT_B).exists()
        assert get_silver_watermark("cyber", bucket) == "2024-01-05"

    def test_no_data_at_all_writes_nothing(self):
        bucket = FakeBucket({})

        process_domain("cyber", bucket)

        assert not bucket.blob(_OUT_B).exists()
        assert get_silver_watermark("cyber", bucket) is None

    def test_preprocessing_filters_junk_rows(self):
        bronze = _sample_table(["rec-3", "rec-4"])
        bronze.loc[bronze["record_id"] == "rec-4", "url"] = "https://bit.ly/xyz"
        bucket = FakeBucket({_FILE_B: _parquet_bytes(bronze)})

        process_domain("cyber", bucket)

        preprocessed = get_parquet_data(_OUT_B, bucket)
        assert set(preprocessed["record_id"]) == {"rec-3"}
        assert get_silver_watermark("cyber", bucket) == "2024-01-05"

    def test_watermark_not_advanced_when_write_fails(self):
        bucket = _bronze_bucket()
        write_silver_watermark("cyber", "2024-01-03", bucket)

        with patch(
            "geoinsights_data.silver.preprocess.run.write_parquet_data",
            side_effect=RuntimeError("boom"),
        ):
            with pytest.raises(RuntimeError, match="boom"):
                process_domain("cyber", bucket)

        # The next run re-processes the same bronze file (writes overwrite).
        assert get_silver_watermark("cyber", bucket) == "2024-01-03"
        assert not bucket.blob(_OUT_B).exists()

    def test_missed_runs_process_one_file_per_run(self):
        bucket = FakeBucket({
            _FILE_A: _parquet_bytes(_sample_table(["rec-1"])),
            _FILE_B: _parquet_bytes(_sample_table(["rec-3"])),
        })
        write_silver_watermark("cyber", "2024-01-01", bucket)

        process_domain("cyber", bucket)

        # Only the oldest pending file is processed per run.
        assert set(get_parquet_data(_OUT_A, bucket)["record_id"]) == {"rec-1"}
        assert not bucket.blob(_OUT_B).exists()
        assert get_silver_watermark("cyber", bucket) == "2024-01-03"

        process_domain("cyber", bucket)

        assert set(get_parquet_data(_OUT_B, bucket)["record_id"]) == {"rec-3"}
        assert get_silver_watermark("cyber", bucket) == "2024-01-05"

        # Queue drained: further runs are no-ops.
        process_domain("cyber", bucket)
        assert get_silver_watermark("cyber", bucket) == "2024-01-05"

    def test_unparseable_bronze_path_is_skipped_and_not_passed_by_watermark(self):
        bucket = FakeBucket({
            _FILE_B: _parquet_bytes(_sample_table(["rec-3"])),
            "bronze/cyber/random.parquet": _parquet_bytes(_sample_table(["rec-9"])),
        })

        process_domain("cyber", bucket)

        # The parseable file is processed; the unparseable one is skipped
        # loudly and stays pending (re-listed on every run). Nothing is
        # written for it — only the two input objects exist.
        assert set(get_parquet_data(_OUT_B, bucket)["record_id"]) == {"rec-3"}
        assert get_silver_watermark("cyber", bucket) == "2024-01-05"
        assert set(bucket.blobs.keys()) == {
            _FILE_B, "bronze/cyber/random.parquet", _OUT_B,
            "silver/cyber/1_preprocessed/watermark.json",
        }

    def test_only_unparseable_files_leave_watermark_untouched(self):
        bucket = FakeBucket({
            "bronze/cyber/random.parquet": _parquet_bytes(_sample_table(["rec-9"])),
        })

        process_domain("cyber", bucket)

        assert get_silver_watermark("cyber", bucket) is None
        assert len(bucket.blobs) == 1  # only the input file, nothing written


class TestMain:

    def test_domains_mirror_bronze(self):
        from geoinsights_data.bronze.run import DOMAINS as BRONZE_DOMAINS

        bronze_domains = [directory.split('/')[-1] for directory, _ in BRONZE_DOMAINS]
        assert bronze_domains == list(DOMAINS)

    def test_dispatches_to_domain_by_task_index(self, monkeypatch):
        bucket = FakeBucket({})
        monkeypatch.setenv("CLOUD_RUN_TASK_INDEX", "2")
        with (
            patch("geoinsights_data.silver.preprocess.run.get_bucket", return_value=bucket),
            patch(
                "geoinsights_data.silver.preprocess.run.process_domain"
            ) as process_mock,
        ):
            main()

        process_mock.assert_called_once_with("military_offensive", bucket)

    def test_missing_task_index_raises(self, monkeypatch):
        monkeypatch.delenv("CLOUD_RUN_TASK_INDEX", raising=False)
        with pytest.raises(ValueError, match="CLOUD_RUN_TASK_INDEX is not set"):
            main()

    def test_out_of_range_task_index_raises(self, monkeypatch):
        monkeypatch.setenv("CLOUD_RUN_TASK_INDEX", "99")
        with (
            patch("geoinsights_data.silver.preprocess.run.get_bucket", return_value=FakeBucket({})),
            pytest.raises(ValueError, match="from 0 to 4"),
        ):
            main()

"""Unit tests for geoinsights_data.silver.preprocess.collect module."""

import io

import pandas as pd

from geoinsights_data.silver.preprocess.collect import (
    get_silver_watermark,
    list_bronze_files,
    load_bronze_file,
    new_bronze_files,
    parse_bronze_path,
    silver_daily_path,
    silver_watermark_path,
    write_silver_watermark,
)


class _WriteCapture(io.StringIO):
    """Persists the written text into the fake bucket on close."""

    def __init__(self, bucket, name):
        super().__init__()
        self._bucket = bucket
        self._name = name

    def close(self):
        self._bucket.blobs[self._name] = self.getvalue().encode()
        super().close()


class _WriteCaptureBytes(io.BytesIO):
    """Same, for binary writes (parquet)."""

    def __init__(self, bucket, name):
        super().__init__()
        self._bucket = bucket
        self._name = name

    def close(self):
        self._bucket.blobs[self._name] = self.getvalue()
        super().close()


class FakeBlob:

    def __init__(self, name, bucket=None, payload=b""):
        self.name = name
        self._bucket = bucket
        self._payload = payload

    def download_as_bytes(self):
        return self._payload

    def open(self, mode="r"):
        if "b" in mode:
            if "r" in mode:
                return io.BytesIO(self._payload)
            return _WriteCaptureBytes(self._bucket, self.name)
        if "r" in mode:
            return io.StringIO(self._payload.decode())
        return _WriteCapture(self._bucket, self.name)

    def exists(self):
        return self.name in self._bucket.blobs


class FakeBucket:
    """Mimics the subset of google.cloud.storage.Bucket used by collect."""

    def __init__(self, blobs):
        self.blobs = blobs

    def list_blobs(self, prefix):
        return [
            FakeBlob(name, self)
            for name in sorted(self.blobs)
            if name.startswith(prefix)
        ]

    def blob(self, name):
        return FakeBlob(name, self, self.blobs.get(name, b""))


def _parquet_bytes(data):
    buffer = io.BytesIO()
    data.to_parquet(buffer, index=False)
    return buffer.getvalue()


def _sample_table(record_ids):
    return pd.DataFrame({
        "date": [20240115123045] * len(record_ids),
        "record_id": record_ids,
        "url": [f"https://example.com/article-{r}" for r in record_ids],
        "source_url": ["example.com"] * len(record_ids),
    })


def _table(record_ids, urls):
    return pd.DataFrame({
        "date": [20240115123045] * len(record_ids),
        "record_id": record_ids,
        "url": urls,
        "source_url": ["example.com"] * len(record_ids),
    })


_FILE_A = "bronze/cyber/run_date=2024-01-03/raw_events_2024-01-01_2024-01-03.parquet"
_FILE_B = "bronze/cyber/run_date=2024-01-05/raw_events_2024-01-03_2024-01-05.parquet"


class TestListBronzeFiles:

    def test_lists_only_parquet_files_sorted(self):
        bucket = FakeBucket({
            "bronze/cyber/run_date=2024-01-03/raw_events_b.parquet": b"",
            "bronze/cyber/run_date=2024-01-01/raw_events_a.parquet": b"",
            "bronze/cyber/watermark.json": b"",
            "bronze/military_aid/raw_events_c.parquet": b"",
        })
        paths = list_bronze_files("cyber", bucket)

        assert paths == [
            "bronze/cyber/run_date=2024-01-01/raw_events_a.parquet",
            "bronze/cyber/run_date=2024-01-03/raw_events_b.parquet",
        ]

    def test_no_files(self):
        bucket = FakeBucket({})
        assert list_bronze_files("cyber", bucket) == []


class TestParseBronzePath:

    def test_parses_bronze_layout(self):
        assert parse_bronze_path(_FILE_B) == ("2024-01-05", "2024-01-03", "2024-01-05")
        assert parse_bronze_path(_FILE_A) == ("2024-01-03", "2024-01-01", "2024-01-03")

    def test_unparseable_returns_none(self):
        assert parse_bronze_path("bronze/cyber/random.parquet") is None
        # run_date present but no query window in the name.
        assert parse_bronze_path("bronze/cyber/run_date=2024-01-05/events.parquet") is None


class TestSilverWatermark:

    def test_no_watermark_returns_none(self):
        bucket = FakeBucket({})
        assert get_silver_watermark("cyber", bucket) is None

    def test_watermark_roundtrip(self):
        bucket = FakeBucket({})
        write_silver_watermark("cyber", "2024-01-03", bucket)
        assert get_silver_watermark("cyber", bucket) == "2024-01-03"

    def test_watermark_path_matches_silver_layout(self):
        assert silver_watermark_path("cyber") == "silver/cyber/1_preprocessed/watermark.json"


class TestNewBronzeFiles:

    def _bucket_with_files(self):
        return FakeBucket({_FILE_A: b"", _FILE_B: b""})

    def test_only_files_after_watermark(self):
        bucket = self._bucket_with_files()
        assert new_bronze_files("cyber", bucket, "2024-01-03") == [_FILE_B]

    def test_no_watermark_returns_everything(self):
        bucket = self._bucket_with_files()
        assert new_bronze_files("cyber", bucket, None) == [_FILE_A, _FILE_B]

    def test_file_ending_on_watermark_is_excluded(self):
        bucket = FakeBucket({_FILE_A: b""})
        assert new_bronze_files("cyber", bucket, "2024-01-03") == []

    def test_run_date_partition_fallback(self):
        path = "bronze/cyber/run_date=2024-01-05/events.parquet"
        bucket = FakeBucket({path: b""})
        assert new_bronze_files("cyber", bucket, "2024-01-03") == [path]
        assert new_bronze_files("cyber", bucket, "2024-01-05") == []

    def test_unrecognized_names_are_still_listed(self):
        path = "bronze/cyber/random.parquet"
        bucket = FakeBucket({path: b""})
        assert new_bronze_files("cyber", bucket, "2024-01-03") == [path]


class TestLoadBronzeFile:

    def test_loads_rows(self):
        bucket = FakeBucket({_FILE_B: _parquet_bytes(_sample_table(["rec-3", "rec-4"]))})
        data = load_bronze_file(_FILE_B, bucket)
        assert set(data["record_id"]) == {"rec-3", "rec-4"}

    def test_dedupes_record_id_within_file(self):
        bucket = FakeBucket({
            _FILE_B: _parquet_bytes(_table(
                ["rec-1", "rec-1", "rec-2"],
                ["https://example.com/a", "https://example.com/b", "https://example.com/c"],
            )),
        })
        data = load_bronze_file(_FILE_B, bucket)
        assert len(data) == 2
        assert set(data["record_id"]) == {"rec-1", "rec-2"}

    def test_dedupes_url_within_file(self):
        # Different record_ids, same url: the url dedupe keeps the first row.
        bucket = FakeBucket({
            _FILE_B: _parquet_bytes(_table(
                ["rec-1", "rec-2"],
                ["https://example.com/same", "https://example.com/same"],
            )),
        })
        data = load_bronze_file(_FILE_B, bucket)
        assert len(data) == 1
        assert data.iloc[0]["record_id"] == "rec-1"


class TestSilverDailyPath:

    def test_mirrors_bronze_layout(self):
        assert silver_daily_path("cyber", "2024-01-05", "2024-01-03", "2024-01-05") == (
            "silver/cyber/1_preprocessed/run_date=2024-01-05"
            "/preprocessed_events_2024-01-03_2024-01-05.parquet"
        )

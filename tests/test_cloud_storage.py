"""Unit tests for the shared helpers in geoinsights_data.storage.cloud_storage."""

import json

from geoinsights_data.storage.cloud_storage import (
    get_watermark,
    list_files,
    write_watermark,
)
from tests.test_silver_collect import FakeBucket


class TestListFiles:

    def test_sorted_and_suffix_filtered(self):
        bucket = FakeBucket({
            "bronze/cyber/run_date=2024-01-05/b.parquet": b"",
            "bronze/cyber/run_date=2024-01-01/a.parquet": b"",
            "bronze/cyber/run_date=2024-01-03/watermark.json": b"",
            "bronze/other/run_date=2024-01-02/c.parquet": b"",
        })
        assert list_files("bronze/cyber/", bucket) == [
            "bronze/cyber/run_date=2024-01-01/a.parquet",
            "bronze/cyber/run_date=2024-01-05/b.parquet",
        ]

    def test_custom_suffix(self):
        bucket = FakeBucket({"p/a.json": b"", "p/b.parquet": b""})
        assert list_files("p/", bucket, suffix=".json") == ["p/a.json"]

    def test_empty(self):
        assert list_files("nope/", FakeBucket({})) == []


class TestWatermark:

    def test_missing_returns_none(self):
        assert get_watermark("silver/cyber/watermark.json", FakeBucket({})) is None

    def test_roundtrip(self):
        bucket = FakeBucket({})
        write_watermark("silver/cyber/watermark.json", "2024-01-05", bucket)
        assert get_watermark("silver/cyber/watermark.json", bucket) == "2024-01-05"
        # The shared schema is {'queried_through': ...}.
        stored = json.loads(bucket.blobs["silver/cyber/watermark.json"])
        assert stored == {"queried_through": "2024-01-05"}

    def test_overwrite(self):
        bucket = FakeBucket({})
        write_watermark("w.json", "2024-01-01", bucket)
        write_watermark("w.json", "2024-01-02", bucket)
        assert get_watermark("w.json", bucket) == "2024-01-02"

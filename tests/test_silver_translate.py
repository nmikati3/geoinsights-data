"""Unit tests for geoinsights_data.silver.preprocess.translate.

The Translation API client is faked; no network I/O. Language detection is
patched per test so language assignment is deterministic (langdetect's guess
on URL strings is not something tests should depend on).
"""

import json
from unittest.mock import patch

import pandas as pd
import pytest

from geoinsights_data.silver.preprocess import translate as translate_module
from geoinsights_data.silver.preprocess.translate import detect_lang, translate_dataset
from tests.test_silver_collect import FakeBucket

CACHE_PATH = "silver/cyber/1_preprocessed/translation_cache.json"


def _data(urls):
    return pd.DataFrame({
        "record_id": [f"rec-{i}" for i in range(len(urls))],
        "preprocessed_url": urls,
    })


def _languages(mapping):
    """Patch detect_lang with a deterministic url -> language mapping."""
    return patch.object(
        translate_module, "detect_lang",
        new=lambda url: mapping.get(url, "fr"),
    )


class FakeTranslateClient:
    """Deterministic stand-in for translate_v2.Client."""

    def __init__(self, mapping=None, error=None):
        self.mapping = mapping or {}
        self.error = error
        self.calls = []

    def translate(self, values, target_language=None):
        if self.error is not None:
            raise self.error
        self.calls.append(list(values))
        return [
            {
                "translatedText": self.mapping.get(value, f"EN:{value}"),
                "detectedSourceLanguage": "fr",
            }
            for value in values
        ]


def _patch_client(client):
    return patch.object(translate_module.translate, "Client", return_value=client)


class TestDetectLang:

    def test_english_text(self):
        assert detect_lang("this is a plain english sentence") == "en"

    def test_undetectable_text_returns_und(self):
        assert detect_lang("") == "und"
        assert detect_lang("12345") == "und"


class TestTranslateDataset:

    def test_english_rows_never_reach_the_api(self):
        data = _data(["https://example.com/english-article"])

        with _languages({"https://example.com/english-article": "en"}), \
                patch.object(translate_module.translate, "Client",
                             side_effect=AssertionError("must not be called")):
            result = translate_dataset(data)

        assert list(result["translated_url"]) == ["https://example.com/english-article"]
        assert list(result["language"]) == ["en"]
        assert len(result) == 1

    def test_non_english_rows_are_translated(self):
        data = _data(["https://example.com/article-francais"])
        client = FakeTranslateClient({"https://example.com/article-francais": "EN:article"})

        with _languages({}), _patch_client(client):
            result = translate_dataset(data)

        assert list(result["translated_url"]) == ["EN:article"]
        assert client.calls == [["https://example.com/article-francais"]]

    def test_html_entities_are_unescaped(self):
        data = _data(["https://example.com/larticle"])
        client = FakeTranslateClient({"https://example.com/larticle": "l&#39;article"})

        with _languages({}), _patch_client(client):
            result = translate_dataset(data)

        assert list(result["translated_url"]) == ["l'article"]

    def test_identical_translations_do_not_drop_rows(self):
        """Regression: the old code deduped on translated_url and lost rows."""
        urls = ["https://example.com/a", "https://example.com/b"]
        data = _data(urls)
        client = FakeTranslateClient({url: "EN:same" for url in urls})

        with _languages({}), _patch_client(client):
            result = translate_dataset(data)

        assert len(result) == 2
        assert list(result["translated_url"]) == ["EN:same", "EN:same"]
        assert set(result["record_id"]) == {"rec-0", "rec-1"}

    def test_api_failure_raises_and_writes_no_cache(self):
        data = _data(["https://example.com/article"])
        client = FakeTranslateClient(error=RuntimeError("boom"))
        bucket = FakeBucket({})

        with _languages({}), _patch_client(client):
            with pytest.raises(RuntimeError, match="boom"):
                translate_dataset(data, bucket=bucket, cache_path=CACHE_PATH)

        assert CACHE_PATH not in bucket.blobs

    def test_cache_avoids_rebilling_on_rerun(self):
        url = "https://example.com/article"
        bucket = FakeBucket({})

        with _languages({}), _patch_client(FakeTranslateClient()):
            first = translate_dataset(_data([url]), bucket=bucket, cache_path=CACHE_PATH)
        assert CACHE_PATH in bucket.blobs

        # Second run: the client must not be constructed at all.
        with _languages({}), patch.object(
            translate_module.translate, "Client",
            side_effect=AssertionError("must not be called"),
        ):
            second = translate_dataset(_data([url]), bucket=bucket, cache_path=CACHE_PATH)

        assert list(first["translated_url"]) == list(second["translated_url"])

    def test_cache_only_sends_new_urls(self):
        known = "https://example.com/known"
        new = "https://example.com/new"
        bucket = FakeBucket({
            CACHE_PATH: json.dumps(
                {translate_module._cache_key(known): "EN:known"}
            ).encode(),
        })
        client = FakeTranslateClient()

        with _languages({}), _patch_client(client):
            result = translate_dataset(
                _data([known, new]), bucket=bucket, cache_path=CACHE_PATH
            )

        assert client.calls == [[new]]
        assert list(result["translated_url"]) == ["EN:known", f"EN:{new}"]

    def test_partial_failure_persists_completed_batches(self):
        """A failed run must not re-bill batches that already succeeded."""
        urls = ["https://example.com/a", "https://example.com/b"]
        bucket = FakeBucket({})

        class FailSecondBatch(FakeTranslateClient):
            def translate(self, values, target_language=None):
                if self.calls:
                    raise RuntimeError("boom")
                return super().translate(values, target_language)

        with _languages({}), _patch_client(FailSecondBatch()), \
                patch.object(translate_module, "_MAX_BATCH_SEGMENTS", 1):
            with pytest.raises(RuntimeError, match="boom"):
                translate_dataset(_data(urls), bucket=bucket, cache_path=CACHE_PATH)

        cache = json.loads(bucket.blobs[CACHE_PATH])
        assert cache == {translate_module._cache_key(urls[0]): f"EN:{urls[0]}"}

        # The retry only sends the URL that never got translated.
        client = FakeTranslateClient()
        with _languages({}), _patch_client(client):
            result = translate_dataset(_data(urls), bucket=bucket, cache_path=CACHE_PATH)

        assert client.calls == [[urls[1]]]
        assert list(result["translated_url"]) == [f"EN:{urls[0]}", f"EN:{urls[1]}"]

    def test_batches_respect_segment_limit(self):
        urls = [f"https://example.com/{i}" for i in range(5)]
        client = FakeTranslateClient()

        with _languages({}), _patch_client(client), \
                patch.object(translate_module, "_MAX_BATCH_SEGMENTS", 2):
            translate_dataset(_data(urls))

        assert [len(call) for call in client.calls] == [2, 2, 1]

    def test_empty_input_returns_empty_with_columns(self):
        result = translate_dataset(_data([]))
        assert len(result) == 0
        assert "translated_url" in result.columns
        assert "language" in result.columns

    def test_input_dataframe_is_not_mutated(self):
        data = _data(["https://example.com/article"])
        client = FakeTranslateClient()

        with _languages({}), _patch_client(client):
            translate_dataset(data)

        assert "translated_url" not in data.columns
        assert "language" not in data.columns

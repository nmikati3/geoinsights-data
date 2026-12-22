"""Unit tests for geoinsights_data.silver.preprocess.translate.

The langdetect detector and the CTranslate2 translator are faked; no model
downloads and no network I/O. ctranslate2, sentencepiece and langdetect are
not imported: the lazy model getters are patched out, so these tests run
without the heavy production dependencies.
"""

import json
from unittest.mock import patch

import pandas as pd
import pytest

from geoinsights_data.silver.preprocess import translate as translate_module
from geoinsights_data.silver.preprocess.translate import detect_lang, translate_dataset
from tests.test_silver_collect import FakeBucket

CACHE_PATH = "silver/cyber/1_preprocessed/translation_cache.json"

# Language codes the fake translator supports, mirroring the __xx__ tokens the
# real model's shared vocabulary carries.
SUPPORTED = {"en", "fr", "de", "zh"}


def _data(urls):
    return pd.DataFrame({
        "record_id": [f"rec-{i}" for i in range(len(urls))],
        "preprocessed_url": urls,
    })


class FakeDetector:
    """Deterministic stand-in for the langdetect adapter (single-text
    predict, as used by the module). Maps a text to a (language,
    probability) tuple."""

    def __init__(self, mapping=None, default=("fr", 0.9), error=None):
        self.mapping = mapping or {}
        self.default = default
        self.error = error
        self.calls = []

    def predict(self, text):
        if self.error is not None:
            raise self.error
        self.calls.append(text)
        return self.mapping.get(text, self.default)


class FakeSentencePiece:
    """Deterministic stand-in for the SentencePiece processor: whitespace
    tokens, so a text round-trips through encode/decode unchanged."""

    def __init__(self):
        self.calls = []

    def encode(self, text, out_type=str):
        self.calls.append(text)
        return text.split()

    def decode(self, tokens):
        return " ".join(tokens)


class FakeOutput:
    """One translate_batch result: hypotheses[0] carries the target language
    prefix token followed by the translation tokens, as ctranslate2 returns
    them."""

    def __init__(self, tokens):
        self.hypotheses = [tokens]


class FakeTranslator:
    """Deterministic stand-in for ctranslate2.Translator. Rebuilds each source
    text from its tokens (language token and eos stripped) and maps it to a
    translation."""

    def __init__(self, mapping=None, error=None):
        self.mapping = mapping or {}
        self.error = error
        self.calls = []

    def translate_batch(self, source_tokens, target_prefix=None, beam_size=1,
                        max_input_length=None, max_decoding_length=None):
        if self.error is not None:
            raise self.error
        texts = [" ".join(tokens[1:-1]) for tokens in source_tokens]
        self.calls.append(texts)
        return [
            FakeOutput([
                target_prefix[i][0],
                *self.mapping.get(text, f"EN:{text}").split(),
            ])
            for i, text in enumerate(texts)
        ]


_DEFAULT_TRANSLATOR = object()


def _patch_models(detector=None, translator=_DEFAULT_TRANSLATOR):
    """Patch the lazy model getters. Passing translator=None makes the
    translator loader raise, so tests can assert it is never constructed."""
    detector = detector or FakeDetector()
    if translator is _DEFAULT_TRANSLATOR:
        translator = FakeTranslator()

    def get_translate_model():
        if translator is None:
            raise AssertionError("translator must not be loaded")
        return translator, FakeSentencePiece(), SUPPORTED

    return (
        patch.object(translate_module, "_get_detector", return_value=detector),
        patch.object(translate_module, "_get_translate_model", get_translate_model),
    )


class TestDetectLang:

    def test_english_text(self):
        detector = FakeDetector({"this is a plain english sentence": ("en", 0.99)})
        with _patch_models(detector=detector)[0]:
            assert detect_lang("this is a plain english sentence") == "en"

    def test_undetectable_text_returns_und(self):
        with _patch_models()[0] as get_detector:
            assert detect_lang("") == "und"
            assert detect_lang("12345") == "und"
            assert detect_lang(None) == "und"
            get_detector.assert_not_called()

    def test_detector_und_result_returns_und(self):
        detector = FakeDetector({"some text": ("und", None)})
        with _patch_models(detector=detector)[0]:
            assert detect_lang("some text") == "und"

    def test_detector_code_is_mapped_to_model_code(self):
        """langdetect's zh-cn maps to the translation model's zh."""
        detector = FakeDetector({"some chinese text": ("zh-cn", 0.9)})
        with _patch_models(detector=detector)[0]:
            assert detect_lang("some chinese text") == "zh"

    def test_model_loading_errors_propagate(self):
        with patch.object(
            translate_module, "_get_detector", side_effect=OSError("no detector")
        ), pytest.raises(OSError, match="no detector"):
            detect_lang("some text")


class TestTranslateDataset:

    def test_english_rows_never_reach_the_translator(self):
        data = _data(["https://example.com/english-article"])
        detector = FakeDetector({"https://example.com/english-article": ("en", 0.99)})

        detector_patch, translate_patch = _patch_models(detector=detector, translator=None)
        with detector_patch, translate_patch:
            result = translate_dataset(data)

        assert list(result["translated_url"]) == ["https://example.com/english-article"]
        assert list(result["language"]) == ["en"]
        assert len(result) == 1

    def test_non_english_rows_are_translated(self):
        data = _data(["https://example.com/article-francais"])
        translator = FakeTranslator({"https://example.com/article-francais": "EN:article"})
        detector = FakeDetector({"https://example.com/article-francais": ("fr", 0.95)})

        patches = _patch_models(detector=detector, translator=translator)
        with patches[0], patches[1]:
            result = translate_dataset(data)

        assert list(result["translated_url"]) == ["EN:article"]
        assert list(result["language"]) == ["fr"]
        assert translator.calls == [["https://example.com/article-francais"]]

    def test_mapped_language_is_translated(self):
        """A zh-cn detection maps to zh and is translated, not dropped."""
        url = "https://example.com/article-chinese"
        data = _data([url])
        detector = FakeDetector({url: ("zh-cn", 0.9)})
        translator = FakeTranslator()

        patches = _patch_models(detector=detector, translator=translator)
        with patches[0], patches[1]:
            result = translate_dataset(data)

        assert list(result["language"]) == ["zh"]
        assert list(result["translated_url"]) == [f"EN:{url}"]
        assert translator.calls == [[url]]

    def test_identical_translations_do_not_drop_rows(self):
        """Regression: dedup must not lose rows sharing a translation."""
        urls = ["https://example.com/a", "https://example.com/b"]
        data = _data(urls)
        translator = FakeTranslator({url: "EN:same" for url in urls})

        patches = _patch_models(translator=translator)
        with patches[0], patches[1]:
            result = translate_dataset(data)

        assert len(result) == 2
        assert list(result["translated_url"]) == ["EN:same", "EN:same"]
        assert set(result["record_id"]) == {"rec-0", "rec-1"}

    def test_duplicate_texts_are_translated_once(self):
        url = "https://example.com/article"
        data = _data([url, url])
        translator = FakeTranslator()

        patches = _patch_models(translator=translator)
        with patches[0], patches[1]:
            result = translate_dataset(data)

        assert translator.calls == [[url]]
        assert list(result["translated_url"]) == [f"EN:{url}", f"EN:{url}"]

    def test_translation_failure_raises_and_writes_no_cache(self):
        data = _data(["https://example.com/article"])
        translator = FakeTranslator(error=RuntimeError("boom"))
        bucket = FakeBucket({})

        patches = _patch_models(translator=translator)
        with patches[0], patches[1]:
            with pytest.raises(RuntimeError, match="boom"):
                translate_dataset(data, bucket=bucket, cache_path=CACHE_PATH)

        assert CACHE_PATH not in bucket.blobs

    def test_detection_failure_raises_and_writes_no_cache(self):
        data = _data(["https://example.com/article"])
        detector = FakeDetector(error=OSError("detector broken"))
        bucket = FakeBucket({})

        with patch.object(translate_module, "_get_detector", return_value=detector):
            with pytest.raises(OSError, match="broken"):
                translate_dataset(data, bucket=bucket, cache_path=CACHE_PATH)

        assert CACHE_PATH not in bucket.blobs

    def test_cache_avoids_recompute_on_rerun(self):
        url = "https://example.com/article"
        bucket = FakeBucket({})

        patches = _patch_models()
        with patches[0], patches[1]:
            first = translate_dataset(_data([url]), bucket=bucket, cache_path=CACHE_PATH)
        assert CACHE_PATH in bucket.blobs

        # Second run: the translator must not be loaded at all.
        detector_patch, translate_patch = _patch_models(translator=None)
        with detector_patch, translate_patch:
            second = translate_dataset(_data([url]), bucket=bucket, cache_path=CACHE_PATH)

        assert list(first["translated_url"]) == list(second["translated_url"])

    def test_cache_only_sends_new_texts(self):
        known = "https://example.com/known"
        new = "https://example.com/new"
        bucket = FakeBucket({
            CACHE_PATH: json.dumps(
                {translate_module._cache_key(known): "EN:known"}
            ).encode(),
        })
        translator = FakeTranslator()

        patches = _patch_models(translator=translator)
        with patches[0], patches[1]:
            result = translate_dataset(
                _data([known, new]), bucket=bucket, cache_path=CACHE_PATH
            )

        assert translator.calls == [[new]]
        assert list(result["translated_url"]) == ["EN:known", f"EN:{new}"]

    def test_partial_failure_persists_completed_batches(self):
        """A failed run must not recompute batches that already succeeded."""
        urls = ["https://example.com/a", "https://example.com/b"]
        bucket = FakeBucket({})

        class FailSecondBatch(FakeTranslator):
            def translate_batch(self, source_tokens, **kwargs):
                if self.calls:
                    raise RuntimeError("boom")
                return super().translate_batch(source_tokens, **kwargs)

        patches = _patch_models(translator=FailSecondBatch())
        with patches[0], patches[1]:
            with pytest.raises(RuntimeError, match="boom"):
                translate_dataset(
                    _data(urls), bucket=bucket, cache_path=CACHE_PATH, batch_size=1
                )

        cache = json.loads(bucket.blobs[CACHE_PATH])
        assert cache == {translate_module._cache_key(urls[0]): f"EN:{urls[0]}"}

        # The retry only recomputes the text that never got translated.
        translator = FakeTranslator()
        patches = _patch_models(translator=translator)
        with patches[0], patches[1]:
            result = translate_dataset(
                _data(urls), bucket=bucket, cache_path=CACHE_PATH, batch_size=1
            )

        assert translator.calls == [[urls[1]]]
        assert list(result["translated_url"]) == [f"EN:{urls[0]}", f"EN:{urls[1]}"]

    def test_batches_respect_batch_size(self):
        urls = [f"https://example.com/{i}" for i in range(5)]
        translator = FakeTranslator()

        patches = _patch_models(translator=translator)
        with patches[0], patches[1]:
            translate_dataset(_data(urls), batch_size=2)

        assert [len(call) for call in translator.calls] == [2, 2, 1]

    def test_unsupported_source_language_is_left_untranslated(self):
        data = _data(["https://example.com/article"])
        detector = FakeDetector({"https://example.com/article": ("xx", 0.9)})
        translator = FakeTranslator()

        patches = _patch_models(detector=detector, translator=translator)
        with patches[0], patches[1]:
            result = translate_dataset(data)

        assert list(result["language"]) == ["xx"]
        assert pd.isna(result["translated_url"]).all()
        assert translator.calls == []

    def test_low_confidence_detection_is_left_untranslated(self):
        url = "https://example.com/article"
        data = _data([url])
        detector = FakeDetector({url: ("fr", 0.3)})
        translator = FakeTranslator()

        patches = _patch_models(detector=detector, translator=translator)
        with patches[0], patches[1]:
            result = translate_dataset(data, min_confidence=0.5)

        assert pd.isna(result["translated_url"]).all()
        assert translator.calls == []

    def test_english_passes_through_regardless_of_confidence(self):
        """Confidence gates translation, never the pass-through of English."""
        url = "https://example.com/english-article"
        data = _data([url])
        detector = FakeDetector({url: ("en", 0.1)})

        detector_patch, translate_patch = _patch_models(detector=detector, translator=None)
        with detector_patch, translate_patch:
            result = translate_dataset(data, min_confidence=0.5)

        assert list(result["translated_url"]) == [url]

    def test_contentless_inputs_are_preserved(self):
        data = _data(["", "12345", None])
        detector = FakeDetector()

        detector_patch, translate_patch = _patch_models(detector=detector, translator=None)
        with detector_patch, translate_patch:
            result = translate_dataset(data)

        assert list(result["language"]) == ["und", "und", "und"]
        # Contentless inputs pass through untouched; None comes back as NaN
        # (pandas 3 missing-value semantics — downstream dropna handles both).
        assert list(result["translated_url"][:2]) == ["", "12345"]
        assert pd.isna(result["translated_url"][2])
        assert detector.calls == []

    def test_empty_input_returns_empty_with_columns(self):
        patches = _patch_models()
        with patches[0], patches[1]:
            result = translate_dataset(_data([]))

        assert len(result) == 0
        assert "translated_url" in result.columns
        assert "language" in result.columns

    def test_input_dataframe_is_not_mutated(self):
        data = _data(["https://example.com/article"])
        translator = FakeTranslator()

        patches = _patch_models(translator=translator)
        with patches[0], patches[1]:
            translate_dataset(data)

        assert "translated_url" not in data.columns
        assert "language" not in data.columns

    def test_invalid_batch_size_raises(self):
        with pytest.raises(ValueError, match="batch_size"):
            translate_dataset(_data(["https://example.com/a"]), batch_size=0)


class TestModelLoading:

    @pytest.fixture(autouse=True)
    def clear_model_cache(self):
        translate_module._models.clear()
        yield
        translate_module._models.clear()

    def test_models_are_loaded_lazily_and_only_once(self):
        with patch.object(translate_module, "_load_detector",
                          return_value=FakeDetector()) as load_detector, \
                patch.object(translate_module, "_load_translate_model",
                             return_value=(FakeTranslator(), FakeSentencePiece(), SUPPORTED)) as load_translate:
            translate_module._get_detector()
            translate_module._get_detector()
            translate_module._get_translate_model()
            translate_module._get_translate_model()

        assert load_detector.call_count == 1
        assert load_translate.call_count == 1

    def test_missing_model_directory_raises_clear_error(self, monkeypatch, tmp_path):
        """The loader fails fast, before importing ctranslate2/sentencepiece,
        when TRANSLATE_MODEL_NAME does not point at a local model directory."""
        monkeypatch.setenv("TRANSLATE_MODEL_NAME", str(tmp_path / "no-such-model"))
        with pytest.raises(OSError, match="TRANSLATE_MODEL_NAME"):
            translate_module._load_translate_model()

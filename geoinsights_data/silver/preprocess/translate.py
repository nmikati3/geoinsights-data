"""Translate preprocessed URLs to English with local models.

Language identification uses langdetect. Translation uses a CTranslate2 int8
conversion of the official facebook/m2m100_418M weights,
converted at image build time from the commit-pinned, hash-verified official
snapshot (see the Dockerfile; no third-party model repo involved). The
translator is loaded lazily on first use and kept in memory for the life of
the process, so an all-English or fully cached file never pays for it, and a
cold start never downloads weights — the runtime has no hub access at all
(HF_HUB_OFFLINE=1, and the loader only accepts local model directories).

Translations are cached in GCS keyed by content hash and the cache is
persisted after every successful batch, so a retry only recomputes what never
got translated.
"""

import hashlib
import json
import logging
import os
from collections import defaultdict
import pandas as pd
from geoinsights_data.storage.cloud_storage import get_json_data, write_json_data

logger = logging.getLogger(__name__)

_TARGET_LANGUAGE = 'en'

# Preprocessed URLs are short token sequences
_MAX_INPUT_TOKENS = 1024
_MAX_DECODING_TOKENS = 512

_DEFAULT_BATCH_SIZE = 16

# Lazily loaded models, keyed by role. The heavy imports (ctranslate2,
# sentencepiece, langdetect) live inside the loaders
_models = {}

# langdetect codes that differ from the translation model's codes. Of
# langdetect's 55 languages only zh-cn, zh-tw and te are missing from M2M100:
# Chinese maps to M2M100's zh, Telugu has no equivalent and stays untranslated.
_LANGUAGE_CODE_MAP = {'zh-cn': 'zh', 'zh-tw': 'zh'}


class _LangdetectDetector:
    """Adapter giving langdetect the (language, probability) interface used below."""

    def predict(self, text):
        """(language, probability) for one text, ('und', None) when undetectable."""
        from langdetect import detect_langs
        from langdetect.lang_detect_exception import LangDetectException

        try:
            results = detect_langs(text)
        except LangDetectException:
            # No detectable features (e.g. punctuation-only text).
            return 'und', None
        if not results:
            return 'und', None
        top = results[0]
        return top.lang, float(top.prob)


def _load_detector():
    """Build the langdetect detector; the seed makes detection deterministic."""
    from langdetect import DetectorFactory

    DetectorFactory.seed = 0
    return _LangdetectDetector()


def _load_translate_model():
    """Load the CTranslate2 translator from TRANSLATE_MODEL_NAME.

    Returns (translator, tokenizer, supported_languages): the ctranslate2
    Translator, the SentencePiece processor, and the set of language codes the
    model supports (read from the shared vocabulary). The variable must point
    at a local CTranslate2-format model directory — the Dockerfile bakes one
    converted from the official facebook/m2m100_418M snapshot. For local
    development, download the official snapshot and convert it once:

        ct2-transformers-converter --model <snapshot dir> \
            --output_dir <model dir> --quantization int8 --copy_files sentencepiece.bpe.model

    No hub download happens here: a missing directory fails fast with a clear
    error, before the heavy imports. Device and compute type default to
    CPU/int8 and can be overridden through TRANSLATE_DEVICE and
    TRANSLATE_COMPUTE_TYPE.
    """
    name = os.environ.get('TRANSLATE_MODEL_NAME', 'm2m100-418M-ct2-int8')
    if not os.path.isdir(name):
        raise OSError(
            f'CTranslate2 model directory not found: {name!r}. Set '
            'TRANSLATE_MODEL_NAME to a local ct2-format model directory (see '
            '_load_translate_model for the conversion command).'
        )

    import ctranslate2
    import sentencepiece as spm

    logger.info('Loading CTranslate2 translation model from %s', name)
    translator = ctranslate2.Translator(
        name,
        device=os.environ.get('TRANSLATE_DEVICE', 'cpu'),
        compute_type=os.environ.get('TRANSLATE_COMPUTE_TYPE', 'int8'),
    )
    tokenizer = spm.SentencePieceProcessor(
        model_file=os.path.join(name, 'sentencepiece.bpe.model')
    )
    with open(
        os.path.join(name, 'shared_vocabulary.json'), encoding='utf-8'
    ) as f:
        vocabulary = json.load(f)
    # Language codes appear as __xx__ tokens in the shared vocabulary; the
    # isalpha guard skips degenerate underscore-only tokens like ____ that
    # would otherwise parse to empty or underscore "codes".
    supported = {
        token[2:-2]
        for token in vocabulary
        if token.startswith('__') and token.endswith('__') and token[2:-2].isalpha()
    }
    return translator, tokenizer, supported


def _get_detector():
    if 'detector' not in _models:
        _models['detector'] = _load_detector()
    return _models['detector']


def _get_translate_model():
    if 'translate' not in _models:
        _models['translate'] = _load_translate_model()
    return _models['translate']


def _is_contentless(text):
    """True for inputs carrying no letters to detect or translate."""
    return not isinstance(text, str) or not any(c.isalpha() for c in text)


def _detect(text):
    """(language, confidence) for one text, ('und', None) when undetectable.

    Contentless input returns without loading the detector. Detector
    rejections map to 'und' inside the adapter; loading and I/O errors
    propagate — a broken detector must fail the run, not silently mark every
    row undetectable.
    """
    if _is_contentless(text):
        return 'und', None
    detector = _get_detector()
    cleaned = ' '.join(text.split())
    language, probability = detector.predict(cleaned)
    if language == 'und' or probability is None:
        return 'und', None
    # Map detector codes that differ from the translation model's codes.
    return _LANGUAGE_CODE_MAP.get(language, language), probability


def detect_lang(text):
    """Local language guess, used to decide what to translate."""
    return _detect(text)[0]


def _cache_key(text, target_language=_TARGET_LANGUAGE):
    return hashlib.sha256(f'{target_language}\x00{text}'.encode('utf-8')).hexdigest()


def _load_cache(bucket, cache_path):
    if bucket is None or cache_path is None:
        return {}
    if not bucket.blob(cache_path).exists():
        return {}
    cache = get_json_data(cache_path, bucket)
    logger.info('Loaded %s cached translation(s) from gs://*/%s', len(cache), cache_path)
    return cache


def translate_dataset(
    data,
    bucket=None,
    cache_path=None,
    batch_size=_DEFAULT_BATCH_SIZE,
    min_confidence=0.0,
    num_beams=1,
):
    """Return data with 'language' and 'translated_url' added.

    Each unique preprocessed URL is detected and translated at most once per
    run; rows are mapped back onto a copy of the input frame afterwards, so no
    row is ever dropped or reordered. English and contentless rows pass through
    untouched; rows whose detected language is unsupported by the model, or
    whose detection confidence is below min_confidence, get a null translation.

    When bucket and cache_path are given, translations are cached in GCS keyed
    by content hash, so re-runs and URLs repeated across days are not
    recomputed. Model errors propagate; the cache is still persisted so a
    retry only pays for the in-flight batch.
    """
    if batch_size < 1:
        raise ValueError('batch_size must be positive')
    if not 0.0 <= min_confidence <= 1.0:
        raise ValueError('min_confidence must be between 0 and 1')

    data = data.copy(deep=True)
    if len(data) == 0:
        data['language'] = pd.Series(dtype=object)
        data['translated_url'] = pd.Series(dtype=object)
        return data

    texts = list(data['preprocessed_url'])

    # Detect and translate each unique text once; non-string inputs (None,
    # NaN, numbers) are contentless and handled at map-back time.
    unique_texts = list(dict.fromkeys(t for t in texts if isinstance(t, str)))

    detected = {}
    confidences = {}
    translated = {}
    groups = defaultdict(list)

    cache = _load_cache(bucket, cache_path)

    for text in unique_texts:
        if _is_contentless(text):
            detected[text] = 'und'
            confidences[text] = None
            translated[text] = text
            continue
        language, confidence = _detect(text)
        detected[text] = language
        confidences[text] = confidence
        if language == _TARGET_LANGUAGE:
            # English passes through untouched, whatever the confidence.
            translated[text] = text
        elif _cache_key(text) in cache:
            translated[text] = cache[_cache_key(text)]
        elif confidence is not None and confidence < min_confidence:
            translated[text] = None
        else:
            groups[language].append(text)

    # ==========================
    # TRANSLATION
    # ==========================

    pending = sum(len(items) for items in groups.values())
    if pending:
        translator, tokenizer, supported = _get_translate_model()
        cache_dirty = False
        try:
            for source, items in groups.items():
                if source not in supported:
                    logger.warning(
                        'Source language %r is not supported by the translation '
                        'model; leaving %s text(s) untranslated',
                        source, len(items),
                    )
                    for text in items:
                        translated[text] = None
                    continue
                # Sort similar lengths together to minimize padding compute.
                items.sort(key=len)
                for start in range(0, len(items), batch_size):
                    batch = items[start:start + batch_size]
                    # M2M100 input layout: source language token, tokens, eos.
                    source_tokens = [
                        [
                            f'__{source}__',
                            *tokenizer.encode(text, out_type=str)[:_MAX_INPUT_TOKENS - 2],
                            '</s>',
                        ]
                        for text in batch
                    ]
                    # Force the target language as the first generated token.
                    target_prefix = [
                        [f'__{_TARGET_LANGUAGE}__'] for _ in batch
                    ]
                    outputs = translator.translate_batch(
                        source_tokens,
                        target_prefix=target_prefix,
                        beam_size=num_beams,
                        max_input_length=_MAX_INPUT_TOKENS,
                        max_decoding_length=_MAX_DECODING_TOKENS,
                    )
                    # Strip the target language prefix from each hypothesis.
                    decoded = [
                        tokenizer.decode(output.hypotheses[0][1:])
                        for output in outputs
                    ]
                    if len(decoded) != len(batch):
                        raise RuntimeError(
                            f'Translation model returned {len(decoded)} result(s) '
                            f'for {len(batch)} input(s)'
                        )
                    for text, translation in zip(batch, decoded):
                        translated[text] = translation
                        cache[_cache_key(text)] = translation
                    cache_dirty = True
                    logger.info(
                        'Translated batch of %s text(s) from %s', len(batch), source,
                    )
        finally:
            # Persist whatever succeeded, even when a later batch fails, so a
            # retry only recomputes what never got translated. No-op without a
            # cache location.
            if cache_dirty and bucket is not None and cache_path is not None:
                write_json_data(cache, cache_path, bucket)

    # ==========================
    # RESTORE DATAFRAME
    # ==========================

    data['language'] = [
        detected[t] if isinstance(t, str) else 'und' for t in texts
    ]
    data['translated_url'] = [
        translated[t] if isinstance(t, str) else t for t in texts
    ]

    return data

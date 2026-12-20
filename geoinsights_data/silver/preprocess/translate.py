"""Translate preprocessed URLs to English with the Cloud Translation API.

Uses the official google-cloud-translate client (Basic edition) with
Application Default Credentials: on Cloud Run that is the job's service
account, so no API key or extra configuration is needed. The service account
needs roles/cloudtranslate.user and the Translation API enabled on the
project.

Language filtering stays local (langdetect, free): only rows not detected as
English are sent to the metered API. API failures raise instead of being
swallowed — the caller advances its watermark only after this function
returns, so a failed run is retried rather than silently writing untranslated
rows.
"""

import hashlib
import html
import logging

import pandas as pd
from langdetect import detect
from langdetect.lang_detect_exception import LangDetectException
from google.cloud import translate_v2 as translate

from geoinsights_data.storage.cloud_storage import get_json_data, write_json_data

logger = logging.getLogger(__name__)

_TARGET_LANGUAGE = 'en'

# Batch limits kept well under the API's per-request caps (segment count and
# total code points) so a single request never fails on size.
_MAX_BATCH_SEGMENTS = 100
_MAX_BATCH_CHARS = 20000


def detect_lang(text):
    """Local language guess, used only to decide what to send to the API."""
    try:
        return detect(text)
    except LangDetectException:
        return 'und'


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


def _batches(texts):
    """Yield lists of texts within the per-request segment/char limits."""
    batch, chars = [], 0
    for text in texts:
        if batch and (
            len(batch) >= _MAX_BATCH_SEGMENTS or chars + len(text) > _MAX_BATCH_CHARS
        ):
            yield batch
            batch, chars = [], 0
        batch.append(text)
        chars += len(text)
    if batch:
        yield batch


def translate_dataset(data, bucket=None, cache_path=None):
    """Return data with 'language' and 'translated_url' columns added.

    When bucket and cache_path are given, translations are cached in GCS
    keyed by content hash, so re-runs and URLs repeated across days are not
    re-billed. API errors propagate; the cache is still persisted so a retry
    only pays for the in-flight batch.
    """
    data = data.copy(deep=True)
    if len(data) == 0:
        data['language'] = pd.Series(dtype=object)
        data['translated_url'] = pd.Series(dtype=object)
        return data

    urls = list(data['preprocessed_url'])
    languages = [detect_lang(url) for url in urls]
    data['language'] = languages

    cache = _load_cache(bucket, cache_path)

    # Unique non-English URLs not already cached — each is translated once
    # per run regardless of how many rows carry it.
    todo = []
    seen = set()
    for url, lang in zip(urls, languages):
        if lang != 'en' and url not in seen and _cache_key(url) not in cache:
            seen.add(url)
            todo.append(url)

    if todo:
        client = translate.Client()
        cache_dirty = False
        batches = list(_batches(todo))
        try:
            for index, batch in enumerate(batches, start=1):
                # source_language is omitted so the API detects it; langdetect
                # already filtered out English rows so we do not pay for them.
                results = client.translate(batch, target_language=_TARGET_LANGUAGE)
                if len(results) != len(batch):
                    raise RuntimeError(
                        f'Translation API returned {len(results)} result(s) '
                        f'for {len(batch)} input(s)'
                    )
                for text, result in zip(batch, results):
                    # The Basic API returns HTML-escaped text.
                    cache[_cache_key(text)] = html.unescape(result['translatedText'])
                cache_dirty = True
                logger.info(
                    'Translated batch %s/%s (%s URL(s))',
                    index, len(batches), len(batch),
                )
        finally:
            # Persist whatever succeeded, even when a later batch fails, so a
            # retry is not re-billed for it. No-op without a cache location.
            if cache_dirty and bucket is not None and cache_path is not None:
                write_json_data(cache, cache_path, bucket)

    data['translated_url'] = [
        url if lang == 'en' else cache[_cache_key(url)]
        for url, lang in zip(urls, languages)
    ]
    return data

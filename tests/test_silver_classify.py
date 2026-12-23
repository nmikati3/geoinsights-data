"""Unit tests for geoinsights_data.silver.classify (stage 2).

GCS is the FakeBucket from tests.test_silver_collect and the embedder is
patched, so no network IOs and no mistralai needed. The key correctness
check — numpy scoring from the JSON params matching sklearn's
predict_proba — is tested against a real fitted LogisticRegression.
"""

import json
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from geoinsights_data.domains import DOMAINS, MODEL_VERSIONS
from geoinsights_data.silver.classify import classify
from geoinsights_data.silver.classify import run as classification_run
from geoinsights_data.silver.classify.classify import (
    classify_dataframe,
    classify_file,
    load_model_params,
    proba_from_params,
)
from geoinsights_data.silver.classify.collect import (
    classified_daily_path,
    classified_watermark_path,
    get_classified_watermark,
    list_preprocessed_files,
    new_preprocessed_files,
    parse_preprocessed_path,
    write_classified_watermark,
)
from geoinsights_data.training.train import build_params
from tests.test_silver_collect import FakeBucket, _parquet_bytes

_FILE_A = 'silver/cyber/1_preprocessed/run_date=2024-01-03/preprocessed_events_2024-01-01_2024-01-03.parquet'
_FILE_B = 'silver/cyber/1_preprocessed/run_date=2024-01-05/preprocessed_events_2024-01-03_2024-01-05.parquet'


@pytest.fixture(autouse=True)
def _clear_params_cache():
    classify._params_cache.clear()
    yield
    classify._params_cache.clear()


def _stage1_df():
    return pd.DataFrame({
        'date': pd.to_datetime(['2024-01-01', '2024-01-02', '2024-01-03']),
        'record_id': [1, 2, 3],
        'url': ['https://a.example/1', 'https://b.example/2', 'https://c.example/3'],
        'source_url': ['a.example', 'b.example', 'c.example'],
        'preprocessed_url': ['pos tokens one', 'neg tokens two', 'pos tokens three'],
        'language': ['en', 'en', 'en'],
        'translated_url': ['pos tokens one', 'neg tokens two', 'pos tokens three'],
    })


def _params_bucket():
    """Bucket holding the params.json at cyber's pinned model version."""
    model = LogisticRegression().fit(
        np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.1], [0.1, 1.0]]),
        np.array([1, 0, 1, 0]),
    )
    params = build_params(model, 0.5)
    version = MODEL_VERSIONS['cyber']
    return FakeBucket({
        f'classification_models_training/cyber/{version}/params.json': json.dumps(params).encode(),
    }), params


class TestCollectHelpers:

    def test_parse_preprocessed_path(self):
        assert parse_preprocessed_path(_FILE_A) == ('2024-01-03', '2024-01-01', '2024-01-03')

    def test_parse_rejects_other_layouts(self):
        assert parse_preprocessed_path('bronze/cyber/run_date=2024-01-03/raw_events_a_b.parquet') is None
        assert parse_preprocessed_path('silver/cyber/1_preprocessed/watermark.json') is None
        assert parse_preprocessed_path('silver/cyber/2_classified/run_date=2024-01-03/classified_events_2024-01-01_2024-01-03.parquet') is None

    def test_list_preprocessed_files_excludes_watermark(self):
        bucket = FakeBucket({
            _FILE_A: b'',
            _FILE_B: b'',
            'silver/cyber/1_preprocessed/watermark.json': b'',
            'silver/cyber/2_classified/run_date=2024-01-03/classified_events_2024-01-01_2024-01-03.parquet': b'',
        })
        assert list_preprocessed_files('cyber', bucket) == [_FILE_A, _FILE_B]

    def test_new_preprocessed_files_watermark_filtering(self):
        bucket = FakeBucket({_FILE_A: b'', _FILE_B: b'', 'silver/cyber/1_preprocessed/odd_name.parquet': b''})
        # list_files returns sorted names, so 'odd_name' precedes 'run_date='.
        assert new_preprocessed_files('cyber', bucket, None) == ['silver/cyber/1_preprocessed/odd_name.parquet', _FILE_A, _FILE_B]
        # Watermark at 2024-01-03: file A (ends 2024-01-03) is consumed,
        # file B (ends 2024-01-05) is pending; the unparseable name is kept
        # for retry.
        assert new_preprocessed_files('cyber', bucket, '2024-01-03') == ['silver/cyber/1_preprocessed/odd_name.parquet', _FILE_B]

    def test_watermark_round_trip(self):
        bucket = FakeBucket({})
        assert get_classified_watermark('cyber', bucket) is None
        write_classified_watermark('cyber', '2024-01-05', bucket)
        assert get_classified_watermark('cyber', bucket) == '2024-01-05'
        assert classified_watermark_path('cyber') == 'silver/cyber/2_classified/watermark.json'

    def test_classified_daily_path(self):
        assert classified_daily_path('cyber', '2024-01-03', '2024-01-01', '2024-01-03') == (
            'silver/cyber/2_classified/run_date=2024-01-03/classified_events_2024-01-01_2024-01-03.parquet'
        )


class TestProbaFromParams:

    def test_matches_sklearn_predict_proba(self):
        """The whole point of the JSON artifact: numpy scoring from the
        exported params must reproduce sklearn's probabilities exactly."""
        rng = np.random.default_rng(0)
        X_train = rng.normal(size=(200, 8))
        y_train = (X_train[:, 0] + 0.5 * X_train[:, 1] > 0).astype(int)
        model = LogisticRegression().fit(X_train, y_train)
        params = build_params(model, 0.5)

        X_test = rng.normal(size=(50, 8))
        expected = model.predict_proba(X_test)[:, 1]
        actual = proba_from_params(X_test, params)
        assert np.allclose(actual, expected, atol=1e-9)


class TestLoadModelParams:

    def test_pin_covers_every_domain(self):
        assert set(MODEL_VERSIONS) == set(DOMAINS)

    def test_reads_pinned_version(self):
        bucket, params = _params_bucket()
        loaded = load_model_params('cyber', bucket)
        assert loaded['threshold'] == params['threshold']
        assert loaded['coef'] == params['coef']

    def test_caches_per_domain_and_version(self):
        bucket, _ = _params_bucket()
        load_model_params('cyber', bucket)
        version = MODEL_VERSIONS['cyber']
        assert ('cyber', version) in classify._params_cache
        # A second call serves the cache even if the blob disappears.
        del bucket.blobs[f'classification_models_training/cyber/{version}/params.json']
        load_model_params('cyber', bucket)


class TestClassifyDataframe:

    def test_filters_at_threshold(self):
        df = _stage1_df()
        params = {'threshold': 0.5}
        with patch(
            'geoinsights_data.silver.classify.classify.score_texts',
            return_value=np.array([0.9, 0.1, 0.7]),
        ):
            out = classify_dataframe(df, params)
        assert list(out['record_id']) == [1, 3]

    def test_drops_null_text_column(self):
        df = _stage1_df()
        df.loc[1, 'translated_url'] = None
        with patch(
            'geoinsights_data.silver.classify.classify.score_texts',
            return_value=np.array([0.9, 0.7]),
        ):
            out = classify_dataframe(df, {'threshold': 0.5})
        assert list(out['record_id']) == [1, 3]

    def test_empty_input_returns_empty(self):
        df = _stage1_df().iloc[0:0]
        out = classify_dataframe(df, {'threshold': 0.5})
        assert out.empty


class TestClassifyFile:

    def test_end_to_end_parquet_in_parquet_out(self):
        bucket, _params = _params_bucket()
        bucket.blobs[_FILE_A] = _parquet_bytes(_stage1_df())

        def fake_embed(texts, batch_size=256):
            mapping = {'pos': [1.0, 0.0], 'neg': [0.0, 1.0]}
            return np.array([mapping[t.split()[0]] for t in texts], dtype=np.float32)

        destination = classified_daily_path('cyber', '2024-01-03', '2024-01-01', '2024-01-03')
        with patch('geoinsights_data.silver.classify.classify.embed_texts', side_effect=fake_embed):
            out = classify_file(_FILE_A, destination, 'cyber', bucket)

        assert destination in bucket.blobs
        written = pd.read_parquet(__import__('io').BytesIO(bucket.blobs[destination]))
        assert len(written) == len(out)
        # 'pos' rows score near 1, the 'neg' row near 0: only positives pass.
        assert set(written['record_id']) == {1, 3}


class TestProcessDomain:

    def test_classifies_oldest_pending_file_and_advances_watermark(self):
        bucket = FakeBucket({_FILE_A: b'', _FILE_B: b''})
        with patch(
            'geoinsights_data.silver.classify.run.classify_file',
            return_value=pd.DataFrame({'record_id': [1]}),
        ) as mock_classify:
            classification_run.process_domain('cyber', bucket)

        mock_classify.assert_called_once()
        args = mock_classify.call_args[0]
        assert args[0] == _FILE_A  # oldest first
        assert args[1] == classified_daily_path('cyber', '2024-01-03', '2024-01-01', '2024-01-03')
        assert get_classified_watermark('cyber', bucket) == '2024-01-03'

    def test_no_new_data_writes_nothing_and_keeps_watermark(self):
        bucket = FakeBucket({_FILE_A: b'', 'silver/cyber/2_classified/watermark.json': json.dumps({'queried_through': '2024-01-03'}).encode()})
        with patch('geoinsights_data.silver.classify.run.classify_file') as mock_classify:
            classification_run.process_domain('cyber', bucket)
        mock_classify.assert_not_called()
        assert get_classified_watermark('cyber', bucket) == '2024-01-03'

    def test_watermark_not_advanced_when_classification_fails(self):
        bucket = FakeBucket({_FILE_A: b''})
        with patch(
            'geoinsights_data.silver.classify.run.classify_file',
            side_effect=RuntimeError('boom'),
        ), pytest.raises(RuntimeError):
            classification_run.process_domain('cyber', bucket)
        assert get_classified_watermark('cyber', bucket) is None

    def test_unparseable_paths_are_skipped_and_watermark_untouched(self):
        bucket = FakeBucket({'silver/cyber/1_preprocessed/odd_name.parquet': b''})
        with patch('geoinsights_data.silver.classify.run.classify_file') as mock_classify:
            classification_run.process_domain('cyber', bucket)
        mock_classify.assert_not_called()
        assert get_classified_watermark('cyber', bucket) is None


class TestMain:

    def test_dispatches_to_domain_by_task_index(self, monkeypatch):
        monkeypatch.setenv('CLOUD_RUN_TASK_INDEX', '2')
        with (
            patch('geoinsights_data.silver.classify.run.get_bucket', return_value=FakeBucket({})),
            patch('geoinsights_data.silver.classify.run.process_domain') as mock_process,
        ):
            classification_run.main()
        mock_process.assert_called_once()
        assert mock_process.call_args[0][0] == 'military_offensive'

    def test_missing_task_index_raises(self, monkeypatch):
        monkeypatch.delenv('CLOUD_RUN_TASK_INDEX', raising=False)
        with pytest.raises(ValueError, match='CLOUD_RUN_TASK_INDEX is not set'):
            classification_run.main()

    def test_out_of_range_task_index_raises(self, monkeypatch):
        monkeypatch.setenv('CLOUD_RUN_TASK_INDEX', '99')
        with pytest.raises(ValueError, match='must be an integer from 0 to'):
            classification_run.main()

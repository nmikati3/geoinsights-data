"""Unit tests for geoinsights_data.training (train.py and run.py).

The Mistral embedder and GCS are faked: embed_texts is patched with a
deterministic mapping and the bucket is the FakeBucket from
tests.test_silver_collect, so no network IOs and no API calls. mistralai must
still be installed for the module import (it is in CI's test dependencies and
in training/requirements.txt).
"""

import json
from unittest.mock import patch

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from geoinsights_data.domains import DOMAINS, LABEL_COLUMNS, TEXT_COLUMNS
from geoinsights_data.training import train as training
from geoinsights_data.training.run import parse_args
from geoinsights_data.training.train import (
    build_metadata,
    build_params,
    model_paths,
    out_of_fold_proba,
    select_threshold,
    train_classifier,
)
from tests.test_silver_collect import FakeBucket


def _fake_embed(texts, batch_size=256):
    """Deterministic 2-dim embeddings: 'pos*' texts near [1, 0], 'neg*' near
    [0, 1], with two 'weak' categories overlapping so the problem is not
    perfectly separable (the logistic regression then converges cleanly)."""
    mapping = {
        'pos': [1.0, 0.0],
        'neg': [0.0, 1.0],
        'posweak': [0.55, 0.45],
        'negweak': [0.45, 0.55],
    }
    return np.array([mapping[t.split()[0]] for t in texts], dtype=np.float32)


def _labels_csv():
    rows = ['preprocessed_url,is_attack']
    for i in range(8):
        rows.append(f'pos article {i},1')
        rows.append(f'neg article {i},0')
    for i in range(2):
        rows.append(f'posweak article {i},1')
        rows.append(f'negweak article {i},0')
    return ('\n'.join(rows) + '\n').encode()


def _labels_df():
    import pandas as pd
    return pd.read_csv(__import__('io').BytesIO(_labels_csv()))


class TestSelectThreshold:

    def test_picks_best_f1(self):
        y = np.array([0, 0, 1, 1])
        proba = np.array([0.1, 0.4, 0.6, 0.9])
        threshold, metrics = select_threshold(y, proba)
        assert threshold == pytest.approx(0.6)
        assert metrics['precision'] == pytest.approx(1.0)
        assert metrics['recall'] == pytest.approx(1.0)
        assert metrics['f1'] == pytest.approx(1.0)
        assert metrics['roc_auc'] == pytest.approx(1.0)

    def test_metrics_are_json_serializable(self):
        y = np.array([0, 0, 1, 1])
        proba = np.array([0.1, 0.4, 0.6, 0.9])
        _, metrics = select_threshold(y, proba)
        json.dumps(metrics)  # must not raise


class TestOutOfFoldProba:

    def test_shape_and_range(self):
        X = np.array([[1.0, 0.0]] * 5 + [[0.0, 1.0]] * 5)
        y = np.array([1] * 5 + [0] * 5)
        proba = out_of_fold_proba(X, y, 5)
        assert proba.shape == (10,)
        assert ((proba >= 0) & (proba <= 1)).all()

    def test_separable_data_scores_extremes(self):
        X = np.array([[1.0, 0.0]] * 5 + [[0.0, 1.0]] * 5)
        y = np.array([1] * 5 + [0] * 5)
        proba = out_of_fold_proba(X, y, 5)
        assert (proba[:5] > 0.5).all()
        assert (proba[5:] < 0.5).all()


class TestBuildArtifacts:

    def test_params_are_json_serializable_and_complete(self):
        X = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.1], [0.1, 1.0]])
        y = np.array([1, 0, 1, 0])
        model = LogisticRegression().fit(X, y)
        params = build_params(model, 0.7)
        json.dumps(params)  # must not raise
        assert params['threshold'] == 0.7
        assert params['classes'] == [0, 1]
        assert len(params['coef'][0]) == 2
        assert params['embedding_model'] == training.EMBEDDING_MODEL

    def test_metadata_is_json_serializable(self):
        metadata = build_metadata(
            'cyber', 'training/cyber/labels/v1.csv', _labels_df(), 'is_attack',
            {'threshold': 0.5, 'precision': 1.0, 'recall': 1.0, 'f1': 1.0, 'roc_auc': 1.0},
            5, '20260101T000000Z',
        )
        json.dumps(metadata)  # must not raise — Timestamp/np.float64 would break this
        assert metadata['n_samples'] == 20
        assert sum(metadata['class_balance'].values()) == pytest.approx(1.0)

    def test_model_paths_layout(self):
        paths = model_paths('cyber', '20260101T000000Z')
        assert paths['params'] == 'classification_models_training/cyber/20260101T000000Z/params.json'
        assert paths['metadata'] == 'classification_models_training/cyber/20260101T000000Z/metadata.json'
        assert paths['latest'] == 'classification_models_training/cyber/latest.json'


class TestTrainClassifierEndToEnd:

    def test_writes_params_metadata_and_latest_pointer(self):
        bucket = FakeBucket({'training/cyber/labels/v1.csv': _labels_csv()})
        with patch('geoinsights_data.training.train.embed_texts', side_effect=_fake_embed):
            metadata = train_classifier(
                'training/cyber/labels/v1.csv', 'cyber', bucket, 'is_attack',
                text_column='preprocessed_url', cv_folds=5,
            )

        written = sorted(k for k in bucket.blobs if k.startswith('classification_models_training/cyber/'))
        params_keys = [k for k in written if k.endswith('/params.json')]
        metadata_keys = [k for k in written if k.endswith('/metadata.json')]
        assert len(params_keys) == 1
        assert len(metadata_keys) == 1
        assert 'classification_models_training/cyber/latest.json' in written

        params = json.loads(bucket.blobs[params_keys[0]])
        assert set(params) >= {'coef', 'intercept', 'classes', 'threshold',
                               'embedding_model'}
        # The threshold the inference stage will use is in the artifact.
        assert params['threshold'] == metadata['cv']['threshold']

        latest = json.loads(bucket.blobs['classification_models_training/cyber/latest.json'])
        assert latest['params_path'] == params_keys[0]
        assert latest['version'] in params_keys[0]

        assert metadata['domain'] == 'cyber'
        assert metadata['n_samples'] == 20
        assert metadata['cv']['folds'] == 5
        assert 0.0 <= metadata['cv']['roc_auc'] <= 1.0

    def test_custom_label_column(self):
        csv = _labels_csv().decode().replace('is_attack', 'is_cyber').encode()
        bucket = FakeBucket({'training/cyber/labels/v1.csv': csv})
        with patch('geoinsights_data.training.train.embed_texts', side_effect=_fake_embed):
            metadata = train_classifier(
                'training/cyber/labels/v1.csv', 'cyber', bucket,
                label_column='is_cyber', text_column='preprocessed_url', cv_folds=5,
            )
        assert metadata['label_column'] == 'is_cyber'
        assert metadata['n_samples'] == 20

    def test_unknown_domain_raises(self):
        bucket = FakeBucket({'training/cyber/labels/v1.csv': _labels_csv()})
        with pytest.raises(ValueError, match='Unknown domain'):
            train_classifier('training/cyber/labels/v1.csv', 'unknown', bucket, 'is_attack', 'preprocessed_url')


class TestLabelColumns:

    def test_mapping_covers_every_domain(self):
        assert set(LABEL_COLUMNS) == set(DOMAINS)


class TestTextColumns:

    def test_mapping_covers_every_domain(self):
        assert set(TEXT_COLUMNS) == set(DOMAINS)


class TestParseArgs:

    def test_env_fallbacks(self, monkeypatch):
        monkeypatch.setenv('DOMAIN', 'cyber')
        monkeypatch.setenv('TRAINING_DATA_PATH', 'training/cyber/labels/v1.csv')
        args = parse_args([])
        assert args.domain == 'cyber'
        assert args.training_data_path == 'training/cyber/labels/v1.csv'
        assert args.cv_folds == 5

    def test_missing_domain_errors(self, monkeypatch):
        monkeypatch.delenv('DOMAIN', raising=False)
        monkeypatch.setenv('TRAINING_DATA_PATH', 'x.csv')
        with pytest.raises(SystemExit):
            parse_args([])

    def test_explicit_args_win_over_env(self, monkeypatch):
        monkeypatch.setenv('DOMAIN', 'cyber')
        monkeypatch.setenv('TRAINING_DATA_PATH', 'env.csv')
        args = parse_args([
            '--domain', 'sanctions',
            '--training-data-path', 'args.csv',
            '--cv-folds', '3',
        ])
        assert args.domain == 'sanctions'
        assert args.training_data_path == 'args.csv'
        assert args.cv_folds == 3

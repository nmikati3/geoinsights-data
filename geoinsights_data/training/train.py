"""Train the per-domain logistic-regression classifiers.

This is an offline process, run manually (as a Cloud Run job) when a domain's
labeled data changes — never part of the data pipeline. Procedure:

1. Embed the labeled texts (Mistral, deduplicated within the call).
2. Estimate performance with stratified k-fold out-of-fold (OOF) predictions:
   every sample is scored by a fold model that never saw it, so the estimate
   reflects generalization, not memorization.
3. Choose the decision threshold on the OOF probabilities by an explicit
   criterion (max F1, or a target precision floor).
4. Refit on 100% of the labeled data and export the model as plain JSON
   parameters (coef / intercept / classes / threshold) — no pickle. The
   artifact is safe to load, immune to sklearn version drift, and
   human-inspectable; inference is a numpy dot product + sigmoid.

Artifacts per run, under classification_models_training/{domain}/{utc-timestamp}/:
  params.json    everything the classification stage needs to score
  metadata.json  metrics, data version, environment — for comparison/rollback
plus classification_models_training/{domain}/latest.json pointing at the
newest run.
"""

import logging
from datetime import UTC, datetime
from importlib.metadata import version

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from geoinsights_data.domains import DOMAINS
from geoinsights_data.storage.cloud_storage import get_csv_data, write_json_data
from geoinsights_data.training.embeddings import EMBEDDING_MODEL, embed_texts

logger = logging.getLogger(__name__)

CV_FOLDS = 5
RANDOM_STATE = 42
MAX_ITER = 1000


def model_paths(domain, timestamp):
    """GCS paths for one training run, plus the domain's latest-pointer."""
    base = f'classification_models_training/{domain}/{timestamp}'
    return {
        'params': f'{base}/params.json',
        'metadata': f'{base}/metadata.json',
        'latest': f'classification_models_training/{domain}/latest.json',
    }


def out_of_fold_proba(X, y, cv_folds):

    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=RANDOM_STATE)
    proba = np.zeros(len(y), dtype=np.float64)

    for train_idx, test_idx in skf.split(X, y):
        model = LogisticRegression(random_state=RANDOM_STATE, max_iter=MAX_ITER)
        model.fit(X[train_idx], y[train_idx])
        proba[test_idx] = model.predict_proba(X[test_idx])[:, 1]

    return proba


def select_threshold(y_true, proba):

    """Selecting threshold that optimizes f1 score."""

    best = None
    for t in np.unique(proba):
        pred = (proba >= t).astype(int)
        p = precision_score(y_true, pred, zero_division=0)
        r = recall_score(y_true, pred, zero_division=0)
        f1 = f1_score(y_true, pred, zero_division=0)
        if best is None or f1 > best[0]:
            best = (f1, float(t), p, r)

    f1, threshold, p, r = best
    metrics = {
        'threshold': threshold,
        'precision': float(p),
        'recall': float(r),
        'f1': float(f1),
        'roc_auc': float(roc_auc_score(y_true, proba)),
    }
    return threshold, metrics


def build_params(model, threshold):
    """The JSON model artifact: everything inference needs, nothing else."""
    return {
        'coef': [[float(v) for v in row] for row in model.coef_],
        'intercept': [float(v) for v in model.intercept_],
        'classes': [int(c) for c in model.classes_],
        'threshold': float(threshold),
        'embedding_model': EMBEDDING_MODEL,
    }


def build_metadata(domain, training_data_path, data, label_column, metrics, cv_folds, timestamp):

    counts = data[label_column].value_counts()
    return {
        'domain': domain,
        'trained_at': timestamp,
        'labels_version': training_data_path,
        'label_column': label_column,
        'n_samples': len(data),
        'class_balance': {
            str(int(k)): float(v / len(data)) for k, v in counts.items()
        },
        'embedding_model': EMBEDDING_MODEL,
        'cv': {'folds': int(cv_folds), **metrics},
        'sklearn_version': version('scikit-learn'),
    }


def train_classifier(training_data_path, domain, bucket, label_column, text_column, cv_folds=CV_FOLDS):

    if domain not in DOMAINS:
        raise ValueError(f'Unknown domain {domain!r}; expected one of {DOMAINS}')

    data = get_csv_data(training_data_path, bucket)

    data = data[data[label_column].notna()].reset_index(drop=True)

    logger.info('Embedding %s labeled row(s) from %s', len(data), training_data_path)
    X = embed_texts(list(data[text_column]))
    y = data[label_column].to_numpy()

    logger.info('Estimating performance with %s-fold out-of-fold predictions', cv_folds)
    oof = out_of_fold_proba(X, y, cv_folds)
    threshold, metrics = select_threshold(y, oof)
    logger.info(
        'Chosen threshold %.4f: precision=%.3f recall=%.3f f1=%.3f roc_auc=%.3f',
        threshold, metrics['precision'], metrics['recall'],
        metrics['f1'], metrics['roc_auc'],
    )

    # Final model: refit on 100% of the labeled data. The OOF estimate above
    # is slightly conservative for it (it saw more data than any fold model).
    model = LogisticRegression(random_state=RANDOM_STATE, max_iter=MAX_ITER)
    model.fit(X, y)

    timestamp = datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')
    paths = model_paths(domain, timestamp)

    write_json_data(build_params(model, threshold), paths['params'], bucket)
    metadata = build_metadata(domain, training_data_path, data, label_column, metrics, cv_folds,timestamp,)
    write_json_data(metadata, paths['metadata'], bucket)
    write_json_data(
        {
            'domain': domain,
            'version': timestamp,
            'trained_at': timestamp,
            'params_path': paths['params'],
            'metadata_path': paths['metadata'],
        },
        paths['latest'], bucket,
    )
    logger.info('Wrote model artifacts under gs://*/%s', paths['params'].rsplit('/', 1)[0])
    return metadata

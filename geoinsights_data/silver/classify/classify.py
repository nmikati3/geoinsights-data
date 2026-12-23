"""Score silver preprocessed files with the trained logistic-regression model.

The model artifact is plain JSON parameters (see training/train.py) — no
pickle — and inference is a numpy dot product + sigmoid, so this module needs
no sklearn at runtime. Parameters are loaded once per container and cached:
the model version is pinned per domain in geoinsights_data/domains/__init__.py
(MODEL_VERSIONS) — promoting a model means editing that file and redeploying.
"""

import logging

import numpy as np

from geoinsights_data.domains import MODEL_VERSIONS
from geoinsights_data.storage.cloud_storage import (
    get_json_data,
    get_parquet_data,
    write_parquet_data,
)
from geoinsights_data.training.embeddings import embed_texts

logger = logging.getLogger(__name__)

MODELS_PREFIX = 'classification_models_training'

# Column scored at inference time (silver stage-1 output), different from the columns used for model training
TEXT_COLUMN = 'translated_url'

# Loaded parameters, keyed by (domain, version): a container scores many
# files over its life, and the model only changes between deployments.
_params_cache = {}


def load_model_params(domain, bucket):

    """Load (and cache) the JSON model parameters for a domain, pinned to
    MODEL_VERSIONS[domain] in geoinsights_data/domains/__init__.py."""

    version = MODEL_VERSIONS[domain]
    key = (domain, version)

    if key not in _params_cache:
        params = get_json_data(f'{MODELS_PREFIX}/{domain}/{version}/params.json', bucket)
        _params_cache[key] = params
        logger.info('Loaded model params for %s version %s', domain, version)

    return _params_cache[key]


def proba_from_params(X, params):

    """Positive-class probabilities from embedding matrix X and the JSON
    parameters: sigmoid(X @ coef.T + intercept). Numerically identical to
    sklearn's LogisticRegression.predict_proba(X)[:, 1]."""

    coef = np.asarray(params['coef'], dtype=np.float64)
    intercept = np.asarray(params['intercept'], dtype=np.float64)
    logits = X @ coef.T + intercept

    return (1.0 / (1.0 + np.exp(-logits))).ravel()


def score_texts(texts, params):

    """Positive-class probabilities for raw texts (embedded with the same
    model and column the classifier was trained on)."""

    return proba_from_params(embed_texts(list(texts)), params)


def classify_dataframe(data, params):

    """Score a preprocessed/translated frame and keep the rows passing the model's
    threshold — the cheap filter stage of the funnel, before the expensive
    LLM stages. Adds classification_proba / classification_pred columns."""

    data = data.dropna(subset=[TEXT_COLUMN]).reset_index(drop=True)

    if data.empty:
        return data

    proba = score_texts(data[TEXT_COLUMN], params)
    threshold = float(params['threshold'])

    passed = data[proba >= threshold].reset_index(drop=True)

    logger.info(
        '%s/%s row(s) passed the classification threshold %.4f',
        len(passed), len(data), threshold,
    )

    return passed


def classify_file(input_path, output_path, domain, bucket):

    """Classify one stage-1 file into its stage-2 destination."""

    params = load_model_params(domain, bucket)
    data = get_parquet_data(input_path, bucket)
    classified = classify_dataframe(data, params)
    
    write_parquet_data(classified, output_path, bucket)

    return classified

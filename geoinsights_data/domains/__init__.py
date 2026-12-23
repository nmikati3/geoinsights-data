"""Shared domain registry.

One entry per domain, ordered to match the CLOUD_RUN_TASK_INDEX layout of
the silver Cloud Run jobs: task index i runs DOMAINS[i]. Import this wherever
a task-index-to-domain mapping is needed so the jobs cannot drift apart.
"""

DOMAINS = ('cyber', 'military_aid', 'military_offensive', 'sanctions', 'summits')

# Name of the 0/1 label column in each domain's labeled training CSV
# (classification_models_training/{domain}/training_data/v0.csv), taken from
# the actual CSV headers. training/run.py looks the column up here, so no
# --label-column flag is needed.
LABEL_COLUMNS = {
    'cyber': 'is_attack',
    'military_aid': 'label',
    'military_offensive': 'label',
    'sanctions': 'is_event',
    'summits': 'label',
}

# Column embedded to compute embeddings, per domain (from the same CSV
# headers). training/run.py looks it up here, like LABEL_COLUMNS.
TEXT_COLUMNS = {
    'cyber': 'preprocessed_url',
    'military_aid': 'title',
    'military_offensive': 'translated_url',
    'sanctions': 'preprocessed_url',
    'summits': 'translated_url',
}

# Model version pinned per domain: the timestamped folder under
# classification_models_training/{domain}/ whose params.json inference scores
# with. To promote a new model, update the version here (PR, rebuild,
# redeploy); to roll back, git revert. The bucket's latest.json is only
# training's "newest candidate" pointer and is NOT read at inference.
MODEL_VERSIONS = {
    'cyber': '20261222T225514Z',
    'military_aid': '20261222T232055Z',
    'military_offensive': '20261222T232156Z',
    'sanctions': '20261222T232304Z',
    'summits': '20261222T232348Z',
}

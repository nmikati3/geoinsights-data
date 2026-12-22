# syntax=docker/dockerfile:1

# ---- Builder: install the hashed runtime lock into /deps (build stage only) ----
# Pinned by digest so rebuilds use the same builder. The lock targets
# x86_64-manylinux_2_28 (Cloud Run), so build with --platform linux/amd64.
FROM python:3.13-slim@sha256:168d3a5d10f2152f8e8d77b6843ac82c22a846cfefeef7afdf9aa630404e82a7 AS builder

COPY geoinsights_data/silver/preprocess/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir --require-hashes --target=/deps -r /tmp/requirements.txt

# ---- Model builder: official weights -> CTranslate2 int8 (build stage only) ----
# Same digest-pinned base. The conversion toolchain (torch, transformers) is
# hash-locked in a separate lock and never shipped to the runtime image: only
# the converted model directory is copied out of this stage.
FROM python:3.13-slim@sha256:168d3a5d10f2152f8e8d77b6843ac82c22a846cfefeef7afdf9aa630404e82a7 AS modelbuilder

COPY geoinsights_data/silver/preprocess/requirements-convert.txt /tmp/requirements-convert.txt
# The lock pins torch==2.16.0+cpu from the PyTorch CPU index (uv
# --torch-backend=cpu); the extra index is only reachable for hash-matching
# files because --require-hashes rejects anything not in the lock.
RUN pip install --no-cache-dir --require-hashes \
    --extra-index-url https://download.pytorch.org/whl/cpu \
    --target=/conv -r /tmp/requirements-convert.txt

# ---- Model: baked into the image so the distroless runtime (no shell, no
# package manager, non-root) never downloads multi-GB weights at cold start.
# Language detection needs no model file (langdetect ships its profiles inside
# the pure-Python package). Everything is pinned by content, like the base
# images: every official M2M100 snapshot file by SHA-256, the snapshot by
# commit, the conversion toolchain by its hashed lock. Bump deliberately; a
# mismatch fails the build. The translation model is converted HERE from the
# official facebook/m2m100_418M weights — no third-party model repo is
# involved. The SHA-256 values are the ones Hugging Face publishes for
# revision 55c2e61 (LFS files) and the hashes of that revision's small files.
# The converted model.bin is hash-pinned below: conversion is deterministic on
# the linux/amd64 build platform (see DEPLOYMENT.md), verified by converting
# twice and comparing hashes. Quantization output can differ across CPU
# architectures, so a build on different hardware may fail that check — in
# that case re-record the hash by running the converter command below on that
# platform and updating the pinned value. Bump deliberately; a mismatch fails
# the build.
RUN mkdir -p /models /src \
    && PYTHONPATH=/conv python -c "from huggingface_hub import snapshot_download; snapshot_download('facebook/m2m100_418M', revision='55c2e61bbf05dfb8d7abccdc3fae6fc8512fd636', local_dir='/src/m2m100_418M', allow_patterns=['*.json', '*.bin', '*.model'])" \
    && printf '%s\n' \
      "d907ea45e4e4b9db163382a6674f6218b3c59566fe06d77f4055c208b4e87ed1  /src/m2m100_418M/pytorch_model.bin" \
      "d8f7c76ed2a5e0822be39f0a4f95a55eb19c78f4593ce609e2edbc2aea4d380a  /src/m2m100_418M/sentencepiece.bpe.model" \
      "df0ae43e4e4b0d7e3c97b7f447857a70ef6b6a2aa1f145cedbcc730d95f67134  /src/m2m100_418M/config.json" \
      "aed76366507333ddbb8bd49960f23c82fe6446b3319a46a54befdb45324ccf61  /src/m2m100_418M/generation_config.json" \
      "b6e77e474aeea8f441363aca7614317c06381f3eacfe10fb9856d5081d1074cc  /src/m2m100_418M/vocab.json" \
      "a53e6aa83da0b82565ed90c3849056307a9453843322ac5b8439ec4b9497fe48  /src/m2m100_418M/tokenizer_config.json" \
      "c1a4f86c3874d279ae1b2a05162858db5dd6c61665d84223ed886cbcff08fda6  /src/m2m100_418M/special_tokens_map.json" \
      | sha256sum -c - \
    && PYTHONPATH=/conv python -m ctranslate2.converters.transformers \
      --model /src/m2m100_418M \
      --output_dir /models/m2m100-418M-ct2-int8 \
      --quantization int8 \
      --copy_files sentencepiece.bpe.model \
    && echo "590e9c7e229e84de8affe7b15487660a286d3d76e44a4ca10e33099b198d9a76  /models/m2m100-418M-ct2-int8/model.bin" | sha256sum -c - \
    && PYTHONPATH=/conv python -c "import ctranslate2; ctranslate2.Translator('/models/m2m100-418M-ct2-int8'); print('converted model loads OK')"

# ---- Runtime: distroless Python 3.13 (no shell, no package manager, non-root) ----
# The distroless userland carries no perl, util-linux, tar, pam, systemd, dpkg
# or acl/attr packages, which removes most OS-package CVE findings from
# Artifact Registry scanning. Pinned by digest; bump deliberately.
FROM gcr.io/distroless/python3-debian13:nonroot@sha256:ea9e345788506e3b546f48ac256f461ab4c98bd08360878ae27fb1ec500304f0

ENV PYTHONUNBUFFERED=True
ENV PYTHONPATH=/geoinsights_data:/deps
ENV HOME=/home/nonroot

# Build the layout as root so the code stays root-owned and the runtime user
# cannot modify it. Pre-create the package directories world-traversable
# (0755): distroless has no shell, and COPY --chmod would otherwise create
# missing destination directories as 0644 (no execute bit), locking out the
# non-root runtime user.
USER root
WORKDIR /geoinsights_data/geoinsights_data/silver/preprocess
WORKDIR /geoinsights_data/geoinsights_data/storage
WORKDIR /geoinsights_data

COPY --from=builder /deps /deps
COPY --from=modelbuilder /models /models

# Point the translation stage at the baked-in model; HF_HUB_OFFLINE makes
# any accidental hub id fail fast instead of fetching at runtime. The
# translator only accepts local model directories — there is no download path.
ENV TRANSLATE_MODEL_NAME=/models/m2m100-418M-ct2-int8
ENV HF_HUB_OFFLINE=1

# Only the code silver preprocess imports. --chmod makes the files
# world-readable regardless of local checkout modes (e.g. 600), which must
# not lock out the runtime user.
COPY --chmod=644 geoinsights_data/__init__.py geoinsights_data/
COPY --chmod=644 geoinsights_data/silver/preprocess/*.py geoinsights_data/silver/preprocess/
COPY --chmod=644 geoinsights_data/storage/__init__.py geoinsights_data/storage/cloud_storage.py geoinsights_data/storage/

USER nonroot

# The distroless python3 entrypoint is /usr/bin/python3.13.
CMD ["geoinsights_data/silver/preprocess/run.py"]

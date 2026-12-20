# syntax=docker/dockerfile:1

# ---- Builder: install the hashed lock into /deps (build stage only) ----
# Pinned by digest so rebuilds use the same builder. The lock targets
# x86_64-manylinux_2_28 (Cloud Run), so build with --platform linux/amd64.
FROM python:3.13-slim@sha256:168d3a5d10f2152f8e8d77b6843ac82c22a846cfefeef7afdf9aa630404e82a7 AS builder

COPY geoinsights_data/bronze/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir --require-hashes --target=/deps -r /tmp/requirements.txt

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
WORKDIR /geoinsights_data/geoinsights_data/bronze
WORKDIR /geoinsights_data/geoinsights_data/storage
WORKDIR /geoinsights_data/geoinsights_data/domains
WORKDIR /geoinsights_data

COPY --from=builder /deps /deps

# Only the code and keyword data bronze imports. --chmod makes the files
# world-readable regardless of local checkout modes (e.g. 600), which must
# not lock out the runtime user. gdelt.py resolves the keyword files via
# Path(__file__).parent.parent / "domains", hence the domains directory.
COPY --chmod=644 geoinsights_data/__init__.py geoinsights_data/
COPY --chmod=644 geoinsights_data/bronze/*.py geoinsights_data/bronze/
COPY --chmod=644 geoinsights_data/storage/__init__.py geoinsights_data/storage/cloud_storage.py geoinsights_data/storage/
COPY --chmod=644 geoinsights_data/domains/*_keywords.yaml geoinsights_data/domains/

USER nonroot

# The distroless python3 entrypoint is /usr/bin/python3.13.
CMD ["geoinsights_data/bronze/run.py"]

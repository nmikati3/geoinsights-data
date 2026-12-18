# Use Python 3.12 slim image as base, pinned by digest so rebuilds use the same base
FROM python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016

ENV PYTHONUNBUFFERED=True
ENV PYTHONPATH=/geoinsights_data
ENV HOME=/geoinsights_data

WORKDIR /geoinsights_data

# Bronze does not use the repository requirements.txt.
# Its requirements.txt is a hashed lock generated from requirements.in.
COPY geoinsights_data/bronze/requirements.txt requirements.txt

RUN groupadd -r geoinsights_data && \
    useradd -r -g geoinsights_data geoinsights_data && \
    apt-get update && \
    apt-get upgrade -y --no-install-recommends && \
    # Create a virtual environment (uses ensurepip)
    python -m venv ./venv && \
    # Now safe to remove vulnerable bundled pip wheels and the system pip (CVE-2025-8869)
    rm -rf /usr/local/lib/python3.12/ensurepip/_bundled && \
    pip uninstall -y pip && \
    # The lock also pins pip, setuptools and wheel for the venv
    ./venv/bin/pip install --no-cache-dir --require-hashes -r requirements.txt && \
    apt-get clean && \
    rm -rf /var/lib/apt/lists/*

# Only the code bronze imports, owned by root so the job cannot modify it
COPY geoinsights_data/__init__.py geoinsights_data/
COPY geoinsights_data/bronze/*.py geoinsights_data/bronze/
COPY geoinsights_data/storage/__init__.py geoinsights_data/storage/cloud_storage.py geoinsights_data/storage/
COPY geoinsights_data/domains/*_keywords.yaml geoinsights_data/domains/

USER geoinsights_data

CMD ["/geoinsights_data/venv/bin/python", "geoinsights_data/bronze/run.py"]

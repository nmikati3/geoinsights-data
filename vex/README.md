# VEX statements for geoinsights-data images

Google Cloud Artifact Analysis accepts **CSAF 2.0 JSON** (VEX profile) for VEX
upload — OpenVEX is not supported on import. The statements file is
format-agnostic; `apply_vex.py` maps it to CSAF.

VEX (Vulnerability Exploitability eXchange) statements tell Google Cloud
Artifact Analysis which scanned CVEs do **not** apply to our images, and why.
They move findings from `Unspecified` to `Not affected` in the console so the
dashboard reflects real risk instead of raw package presence.

## Files

- `silver.statements.json` — the data. `not_affected` entries are filed as CSAF
  product_status statements; `needs_review` entries are **not** filed and need a
  human decision per CVE. Justifications were verified against the actual
  code on 2026-12-18 (see each `impact_statement`).
- `apply_vex.py` — builds a CSAF 2.0 (VEX profile) document from the statements file
  and files it via `gcloud artifacts vulnerabilities load-vex`. Stdlib-only.
- `csaf.<image>.json` — generated document (git-ignored; regenerate
  per image digest).

## Usage

```bash
# 1. Dry-run: build the document, print the gcloud command, call no API
python3 vex/apply_vex.py --image LOCATION-docker.pkg.dev/PROJ/REPO/silver-preprocess@sha256:DIGEST

# 2. Review the needs_review list (CVEs that are NOT filed)
python3 vex/apply_vex.py --print-needs-review

# 3. File the statements (uses your own gcloud credentials)
python3 vex/apply_vex.py --image ...@sha256:DIGEST --apply --project PROJECT_ID
```

IAM needed for step 3: **Container Analysis Notes Editor** and
**Container Analysis Occurrences Creator** on the project.

## Production workflow

VEX statements attach to a **specific image digest**, so they must be re-filed
after every push. Wire this into the push pipeline:

```
push image → wait for Artifact Analysis scan to finish
           → python3 vex/apply_vex.py --image <new digest URI> --apply
           → report any scan findings that match no statement (new CVEs)
```

The scan is asynchronous — the pipeline step must poll until findings for the
new digest appear before filing, otherwise the console keeps showing
`Unspecified`.

## Rules for maintaining this

- **Never blanket-approve.** A `not_affected` entry must be verifiable from
  the code (that is why each impact_statement records how it was verified).
  If a future change starts parsing XML, using a database, etc., the matching
  entry becomes a lie and must be removed in the same PR.
- **New CVEs stay `Unspecified` until a human reviews them.** That is the
  intended behavior — the pipeline should surface unmatched findings, not
  auto-file them.
- `needs_review` packages (openssl, python3.13, glibc, gcc-14, util-linux,
  bzip2) are present *and reachable* in whole or in part; they are tracked
  via Debian fixes + image rebuilds (bump the distroless digest pin), not
  via VEX.

## Implementation notes (verified against gcloud 514 / Container Analysis v1)

- **Format**: Artifact Analysis accepts **CSAF 2.0 JSON only** on upload
  (OpenVEX is not supported on import). `apply_vex.py` generates CSAF with
  the VEX profile: `product_status.known_not_affected` + a `flags` label
  (`vulnerable_code_not_in_execute_path` for `code_not_reachable`).
- **Product tree shape** (from gcloud's `vex_util.py` source): one flat
  branch whose `name` is the artifact path *without* digest
  (`LOCATION-docker.pkg.dev/PROJECT/REPO/IMAGE`); `product.name`,
  `product.product_id`, `product_status` entries and each flag's
  `product_ids` must all reference that same path. Flags without
  `product_ids` crash the gcloud parser.
- **Project binding gotcha**: gcloud's API-enablement check binds to the
  *config* project, not the command's `--project` flag. The script sets
  `CLOUDSDK_CORE_PROJECT` for the subprocess and passes `--quiet` so an
  interactive "enable API?" prompt cannot silently abort the run.
- **Sync semantics**: `load-vex` DELETES previously filed notes for the
  image that are not present in the uploaded file. Always upload the
  complete statement set for the image; re-running with the same file is
  idempotent.
- **Verified end-to-end 2026-12-18** on `1_preprocess@sha256:85421a68...`:
  53 notes created (state NOT_AFFECTED, justification
  VULNERABLE_CODE_NOT_IN_EXECUTE_PATH), and the image's vulnerability
  occurrences now carry `vexAssessment` pointing at those notes.

- **Multi-digest pushes (buildx)**: a push creates an OCI index digest (what
  the tag/console shows), a platform manifest digest, and an attestation
  manifest. The scanner creates vulnerability occurrences for BOTH the index
  and the platform digest, and VEX notes only link to occurrences whose
  resourceUri exactly matches the note's product genericUri — so file the
  statements once per digest (run `apply_vex.py --apply` once per digest URI).
  Verified 2026-12-19 on `1_preprocess`: 107 occurrences per digest, 53
  NOT_AFFECTED each after filing both; linkage can take a few minutes to
  propagate to occurrences.

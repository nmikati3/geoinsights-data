#!/usr/bin/env python3
"""Build a CSAF 2.0 (VEX profile) document from a statements file and optionally
file it with Google Cloud Artifact Analysis.

Google Cloud Artifact Analysis accepts CSAF 2.0 JSON for VEX upload (OpenVEX is
NOT supported on import). This script maps the statements file to a CSAF VEX
document: status not_affected -> product_status.known_not_affected, and the
OpenVEX-style justification -> the CSAF flag label.

Dry-run by default: writes the CSAF document and prints the exact gcloud
command, without calling any API. Use --apply to file it via
`gcloud artifacts vulnerabilities load-vex` (uses your own gcloud credentials;
requires the Container Analysis Notes Editor and Occurrences Creator IAM roles).

Usage:
  python3 vex/apply_vex.py --image LOCATION-docker.pkg.dev/PROJ/REPO/IMAGE@sha256:DIGEST
  python3 vex/apply_vex.py --image ... --apply --project PROJECT
  python3 vex/apply_vex.py --print-needs-review

Statements attach to a specific image digest: re-run after every new push
(ideally from the push pipeline, after the scan completes).
"""

import argparse
import json
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_STATEMENTS = Path(__file__).parent / "silver.statements.json"
DEFAULT_PUBLISHER_NAMESPACE = "https://github.com/nmikati3/geoinsights-data"

# OpenVEX-style justification (as used in the statements file) -> CSAF 2.0
# /vulnerabilities/flags/label enum value.
JUSTIFICATION_TO_CSAF_FLAG = {
    "code_not_present": "vulnerable_code_not_present",
    "code_not_reachable": "vulnerable_code_not_in_execute_path",
}


def csaf_flag_for(justification: str) -> str:
    if justification not in JUSTIFICATION_TO_CSAF_FLAG:
        raise SystemExit(
            f"error: unknown justification {justification!r}; "
            f"expected one of {sorted(JUSTIFICATION_TO_CSAF_FLAG)}"
        )
    return JUSTIFICATION_TO_CSAF_FLAG[justification]


def parse_image(image: str) -> dict:
    """Parse an Artifact Registry docker image URI into its parts.

    europe-west9-docker.pkg.dev/PROJ/REPO/IMAGE@sha256:DIGEST ->
      docker_url: europe-west9-docker.pkg.dev/PROJ/REPO/IMAGE
      ar_path:    projects/PROJ/locations/europe-west9/repositories/REPO/packages/IMAGE
      location:   europe-west9
    """
    if "@sha256:" not in image:
        raise SystemExit(
            f"error: --image must reference an image by digest (@sha256:...), got: {image}\n"
            "VEX statements attach to a specific digest; push the image, then use its digest URI."
        )
    name_part, digest = image.rsplit("@", 1)
    host, _, path = name_part.partition("/")
    if not host.endswith("-docker.pkg.dev"):
        raise SystemExit(f"error: unrecognized registry host {host!r} (expected *-docker.pkg.dev)")
    location = host[: -len("-docker.pkg.dev")]
    parts = path.split("/")
    if len(parts) < 3:
        raise SystemExit(f"error: expected PROJECT/REPO/IMAGE path, got {path!r}")
    project, repo = parts[0], parts[1]
    package = "/".join(parts[2:])
    return {
        "digest": digest,
        "docker_url": name_part,
        "image_name": package,
        "location": location,
        "ar_path": f"projects/{project}/locations/{location}/repositories/{repo}/packages/{package}",
    }


def build_csaf(statements: dict, image: str, author: str, namespace: str) -> dict:
    info = parse_image(image)
    # GCP's load-vex expects a flat product tree: one branch whose name is the
    # artifact path (registry/project/repository/image), with the product
    # directly inside. product name/id and product_status all use that path.
    product_id = info["docker_url"]
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    tracking_id = f"geoinsights-vex-{statements['image']}-{timestamp[:10]}"

    vulnerabilities = []
    for entry in statements.get("not_affected", []):
        flag = csaf_flag_for(entry["justification"])
        for cve in entry["cves"]:
            vulnerabilities.append({
                "cve": cve,
                # gcloud's parser requires flags to carry product_ids matching
                # the product_id in the product tree (vex_util._GetJustifications)
                "flags": [{"label": flag, "product_ids": [product_id], "date": timestamp}],
                "notes": [{
                    "category": "description",
                    "title": f"Why {cve} does not affect {info['image_name']}",
                    "text": entry["impact_statement"],
                }],
                "product_status": {"known_not_affected": [product_id]},
            })

    return {
        "document": {
            "category": "csaf_vex",
            "csaf_version": "2.0",
            "lang": "en",
            "publisher": {
                "category": "vendor",
                "name": author,
                "namespace": namespace,
            },
            "title": f"VEX statements for {info['image_name']} ({info['digest'][:19]}...)",
            "tracking": {
                "current_release_date": timestamp,
                "id": tracking_id,
                "initial_release_date": timestamp,
                "revision_history": [{
                    "date": timestamp,
                    "number": "1",
                    "summary": f"Initial VEX statements for {info['image_name']}@{info['digest'][:19]}",
                }],
                "status": "final",
                "version": "1",
            },
        },
        "product_tree": {
            "branches": [{
                "category": "product_name",
                "name": info["docker_url"],
                "product": {
                    "name": product_id,
                    "product_id": product_id,
                },
            }],
        },
        "vulnerabilities": vulnerabilities,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--statements", type=Path, default=DEFAULT_STATEMENTS)
    ap.add_argument("--image", help="image URI with digest, e.g. LOCATION-docker.pkg.dev/PROJ/REPO/IMG@sha256:...")
    ap.add_argument("--out", type=Path, help="where to write the CSAF document")
    ap.add_argument("--author", default="geoinsights-data security")
    ap.add_argument("--namespace", default=DEFAULT_PUBLISHER_NAMESPACE, help="CSAF publisher namespace (must be a URI)")
    ap.add_argument("--project", help="GCP project ID (passed to gcloud)")
    ap.add_argument("--apply", action="store_true", help="file the statements via gcloud (default: dry-run)")
    ap.add_argument("--print-needs-review", action="store_true", help="list CVEs that are NOT filed and need a human decision")
    args = ap.parse_args()

    statements = json.loads(args.statements.read_text())

    if args.print_needs_review:
        total = 0
        for entry in statements.get("needs_review", []):
            print(f"{entry['package']} ({len(entry['cves'])} CVEs): {entry['reason']}\n")
            total += len(entry["cves"])
        print(f"total needs_review: {total} CVEs (not filed)")
        return 0

    if not args.image:
        ap.error("--image is required (unless --print-needs-review)")

    doc = build_csaf(statements, args.image, args.author, args.namespace)
    out = args.out or Path(__file__).parent / f"csaf.{statements['image']}.json"
    out.write_text(json.dumps(doc, indent=2) + "\n")

    filed = len(doc["vulnerabilities"])
    review = sum(len(e["cves"]) for e in statements.get("needs_review", []))
    print(f"wrote {out}: {filed} known_not_affected statements for {args.image}")
    print(f"NOT filed (needs human review): {review} CVEs — run with --print-needs-review")

    cmd = ["gcloud", "artifacts", "vulnerabilities", "load-vex",
           f"--uri={args.image}", f"--source={out}",
           f"--location={parse_image(args.image)['location']}", "--quiet"]
    if args.project:
        cmd += [f"--project={args.project}"]
    print("\ndry-run command (not executed):")
    print("  " + " ".join(cmd))

    if not args.apply:
        print("\nrerun with --apply to file these statements (uses your gcloud credentials)")
        return 0

    if not shutil.which("gcloud"):
        print("error: gcloud not found on PATH", file=sys.stderr)
        return 1
    print("\napplying via gcloud ...")
    # gcloud's API-enablement check and client bind to the *config* project,
    # not the command's --project flag; override it via env for this call.
    import os
    env = dict(os.environ)
    if args.project:
        env["CLOUDSDK_CORE_PROJECT"] = args.project
    result = subprocess.run(cmd, env=env)
    return result.returncode


if __name__ == "__main__":
    sys.exit(main())

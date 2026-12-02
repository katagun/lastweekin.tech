#!/usr/bin/env bash
# Restore the approved bytes from a previous attempt of this publishing workflow.
set -euo pipefail

product=${1:?expected a product}
workflow_path=${2:?expected a workflow path}
if [[ ! ${DRAFT_SOURCE:-} =~ ^([0-9]+)/([0-9]+)$ ]]; then
  echo "Supply the draft source as RUN_ID/ATTEMPT." >&2
  exit 2
fi
run_id=${BASH_REMATCH[1]}
attempt=${BASH_REMATCH[2]}
if [[ ! ${DRAFT_SHA256:-} =~ ^[0-9a-fA-F]{64}$ ]]; then
  echo "Supply the approved draft SHA-256." >&2
  exit 2
fi

if ! gh api "repos/$GITHUB_REPOSITORY/actions/runs/$run_id" |
  jq -e --arg repo "$GITHUB_REPOSITORY" --arg workflow "$workflow_path" '
    .head_repository.full_name == $repo and .head_branch == "main"
    and .path == $workflow and .status == "completed"
    and (.event == "schedule" or .event == "workflow_dispatch")
  ' > /dev/null; then
  echo "The draft must come from a completed run of this workflow on main." >&2
  exit 2
fi

download=$(mktemp -d "$RUNNER_TEMP/validated-edition.XXXXXXXX")
gh run download "$run_id" --repo "$GITHUB_REPOSITORY" \
  --name "validated-edition-$attempt" --dir "$download"
draft=$download/validated-edition.json
edition=$(uv run --locked python - "$draft" "$DRAFT_SHA256" "$product" "${EDITION_DATE:-}" <<'PY'
import sys
from pathlib import Path

from lastweekintech.draft import read_draft

path, digest, expected_product, expected_date = sys.argv[1:]
product, edition = read_draft(Path(path), digest)
if product != expected_product:
    raise SystemExit("The approved draft is for a different product.")
date = edition["week" if product == "weekly" else "date"]
if expected_date and date != expected_date:
    raise SystemExit("The approved draft is for a different edition date.")
print(date)
PY
)

args=()
if [[ ${FORCE:-} == true ]]; then args+=(--force); fi
uv run --locked lastweekintech publish-draft "$draft" --sha256 "$DRAFT_SHA256" ${args[@]+"${args[@]}"}
printf 'edition=%s\n' "$edition" >> "$GITHUB_OUTPUT"

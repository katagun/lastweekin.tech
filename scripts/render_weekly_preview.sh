#!/usr/bin/env bash
# Render the validated draft with the production publisher in disposable directories.
set -euo pipefail

edition=${EDITION_DATE:?missing preview edition date}
digest=${DRAFT_SHA256:?missing preview draft checksum}
preview=$RUNNER_TEMP/weekly-preview
scratch=$(mktemp -d "$RUNNER_TEMP/weekly-preview-data.XXXXXXXX")

mkdir "$preview" "$scratch/data"
cp -R data/archive "$scratch/data/"
cp -R public/ai "$preview/"

args=(
  --sha256 "$digest" --product weekly --edition-date "$edition"
  --data-dir "$scratch/data" --site-dir "$preview" --force
)
if [[ ${SKIP_GATE:-} == true ]]; then args+=(--skip-gate); fi
uv run --locked lastweekintech publish-draft "$RUNNER_TEMP/validated-edition.json" "${args[@]}"

#!/usr/bin/env bash
# Run the read-only Git job and describe its draft to the publishing job.
set -euo pipefail

product=${1:?expected a product}
edition=${EDITION_DATE:-$(date -u +%Y-%m-%d)}
draft=$RUNNER_TEMP/validated-edition.json
attempt=${GITHUB_RUN_ATTEMPT:?expected a workflow attempt}

if [[ -e "$draft" ]]; then
  echo "The generation draft path is already in use: $draft" >&2
  exit 1
fi

case "$product" in
  weekly) args=(run --week "$edition") ;;
  ai_daily) args=(ai-daily --date "$edition") ;;
  *) exit 2 ;;
esac
if [[ ${FORCE:-} == true ]]; then args+=(--force); fi
if [[ "$product" == weekly && ${SKIP_GATE:-} == true ]]; then args+=(--skip-gate); fi
uv run --locked lastweekintech "${args[@]}" --prepare-draft "$draft"

if [[ -f "$draft" ]]; then
  digest=$(sha256sum -- "$draft")
  printf 'edition=%s\nartifact=validated-edition-%s\nsha256=%s\n' \
    "$edition" "$attempt" "${digest%% *}" >> "$GITHUB_OUTPUT"
fi

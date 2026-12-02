#!/usr/bin/env bash
# Compare the checkout's public tree with the last successful Pages deployment.
set -euo pipefail

artifact=pages-deployed-revision
commit=$(git rev-parse --verify HEAD)
tree=$(git rev-parse --verify HEAD:public)

last_deployed_tree() {
  local candidates run_id run attempt receipt
  candidates=$(gh api --paginate --slurp \
    "repos/$GITHUB_REPOSITORY/actions/artifacts?name=$artifact&per_page=100" |
    jq -r '
      [.[].artifacts[] | select(.expired == false)]
      | sort_by(.created_at, .id) | reverse
      | .[] | .workflow_run.id | numbers
    ') || return 1
  if [[ -z "$candidates" ]]; then return; fi

  while IFS= read -r run_id; do
    run=$(gh api "repos/$GITHUB_REPOSITORY/actions/runs/$run_id") || return 1
    attempt=$(jq -r --arg repo "$GITHUB_REPOSITORY" '
      select(.path == ".github/workflows/deploy-pages.yml" and .head_branch == "main"
        and .head_repository.full_name == $repo and .status == "completed"
        and .conclusion == "success")
      | .run_attempt | numbers
    ' <<< "$run") || return 1
    if [[ -z "$attempt" ]]; then continue; fi

    receipt=$(mktemp -d "$RUNNER_TEMP/pages-receipt.XXXXXXXX") || return 1
    if gh run download "$run_id" --repo "$GITHUB_REPOSITORY" \
      --name "$artifact" --dir "$receipt"; then
      jq -r --argjson attempt "$attempt" '
        select(.attempt == $attempt)
        | .tree | strings | select(test("^[0-9a-f]{40}$"))
      ' "$receipt/revision.json"
    fi
    # The latest successful receipt is authoritative. If its contents are
    # unavailable, redeploy rather than comparing with an older deployment.
    return
  done <<< "$candidates"
}

if [[ "$GITHUB_EVENT_NAME" == workflow_run ]]; then
  if previous=$(last_deployed_tree) && [[ "$previous" == "$tree" ]]; then
    printf 'deploy=false\n' >> "$GITHUB_OUTPUT"
    printf 'Public tree %s is already deployed.\n' "$tree" >> "$GITHUB_STEP_SUMMARY"
    exit 0
  fi
fi

jq -n --arg commit "$commit" --arg tree "$tree" --argjson attempt "$GITHUB_RUN_ATTEMPT" \
  '{commit: $commit, tree: $tree, attempt: $attempt}' > "$RUNNER_TEMP/revision.json"
printf 'deploy=true\n' >> "$GITHUB_OUTPUT"
printf 'Deploying public/ from %s with tree %s.\n' "$commit" "$tree" \
  >> "$GITHUB_STEP_SUMMARY"

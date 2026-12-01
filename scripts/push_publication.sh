#!/usr/bin/env bash
# Commit the generated files for one product and publish to main.
set -euo pipefail

product=${1:?expected weekly or daily}
edition=${2:?expected an edition date}
if [[ ! $edition =~ ^[0-9]{4}-[0-9]{2}-[0-9]{2}$ ]]; then
  echo "Expected an edition date in YYYY-MM-DD format." >&2
  exit 2
fi

case "$product" in
  weekly)
    paths=(data public ':(exclude)data/ai' ':(exclude)public/ai')
    data_dir=data
    title="Update weekly digest"
    ;;
  daily)
    paths=(data/ai public/ai)
    data_dir=data/ai
    title="AI Daily briefing"
    ;;
  *) exit 2 ;;
esac

if ! git diff --cached --quiet; then
  echo "Publication requires an empty Git index." >&2
  exit 1
fi
git add -A -- "${paths[@]}"
if git diff --cached --quiet; then
  echo "No publication changes to commit."
  exit 0
fi

while IFS= read -r -d '' path; do
  if [[ "$path" != "$data_dir/archive/$edition.json" ]]; then
    git restore --staged -- "${paths[@]}"
    echo "Publication includes an archive change outside $edition." >&2
    exit 1
  fi
done < <(git diff --cached --name-only --no-renames -z -- "$data_dir/archive")

site_changed=false
if ! git diff --cached --quiet -- public; then site_changed=true; fi
git commit -m "docs: $title for $edition"

publish() {
  local attempt base path
  for attempt in 1 2 3; do
    if git push origin HEAD:refs/heads/main; then return 0; fi
    if [[ "$attempt" == 3 ]]; then break; fi

    git fetch --quiet origin main
    if git merge-base --is-ancestor HEAD origin/main; then return 0; fi
    base=$(git merge-base HEAD origin/main)
    while IFS= read -r -d '' path; do
      if ! git --literal-pathspecs diff --quiet "$base" origin/main -- "$path"; then
        echo "Concurrent publisher changed $path. Generated commit retained for recovery." >&2
        return 1
      fi
    done < <(git diff --name-only --no-renames -z "$base" HEAD)

    if ! git rebase --no-autostash origin/main; then
      git rebase --abort
      return 1
    fi
  done
  echo "Publication push failed after three attempts." >&2
  return 1
}

publish
if [[ "$site_changed" == true && -n "${LWIT_PUBLISHED_REVISION_FILE:-}" ]]; then
  git rev-parse HEAD > "$LWIT_PUBLISHED_REVISION_FILE"
fi

#!/usr/bin/env bash
# Build a weekly edition for review, then run with --push to publish that build.
set -euo pipefail

cd "$(git rev-parse --show-toplevel)"
root=$(pwd)
manifest=data/.publication/manual-week
push=false
dry_run=false
custom_output=false
week=""
args=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --push) push=true ;;
    --week|-w)
      week=${2:?expected an edition date}
      shift
      ;;
    --week=*|-w=*) week=${1#*=} ;;
    -w?*) week=${1#-w} ;;
    --dry-run) dry_run=true; args+=("$1") ;;
    --data-dir|--data-dir=*|-d|-d?*|--site-dir|--site-dir=*|-s|-s?*)
      custom_output=true
      args+=("$1")
      ;;
    *) args+=("$1") ;;
  esac
  shift
done

if [[ "$push" == true ]]; then
  if [[ ${#args[@]} -ne 0 || ! -f "$manifest" ]]; then
    echo "Run the default-output build first, then use --push with the reviewed week." >&2
    exit 2
  fi
  read -r reviewed < "$manifest"
  if [[ -n "$week" && "$week" != "$reviewed" ]]; then
    echo "The reviewed build is for $reviewed." >&2
    exit 2
  fi
  week=$reviewed
fi
week=${week:-$(date -u +%Y-%m-%d)}

if [[ "$dry_run" != true && "$custom_output" != true ]]; then
  if [[ $(git branch --show-current) != main ]]; then
    echo "Default-output publication requires the main branch." >&2
    exit 1
  fi
fi

if [[ "$push" == true ]]; then
  uv run --locked python -c '
import sys
from pathlib import Path
from lastweekintech.publication import Publication, canonical_date
week = canonical_date(sys.argv[1])
if not Publication(Path("data"), Path("public"), "week", week).complete():
    raise SystemExit("The reviewed publication is incomplete.")
' "$week"
  bash "$root/scripts/push_publication.sh" weekly "$week"
  rm -f -- "$manifest"
  exit 0
fi

if [[ "$dry_run" != true && "$custom_output" != true ]]; then
  git fetch --quiet origin main
  if [[ $(git rev-parse HEAD) != "$(git rev-parse origin/main)" ]]; then
    echo "Update local main to origin/main before building for publication." >&2
    exit 1
  fi
  if [[ -n $(git status --porcelain -- data public ':(exclude)data/ai' ':(exclude)public/ai') ]]; then
    echo "Finish reviewing or publishing the current generated changes first." >&2
    exit 1
  fi
fi

uv_args=(--locked)
if [[ -f .env ]]; then uv_args+=(--env-file .env); fi
uv run "${uv_args[@]}" lastweekintech run --week "$week" ${args[@]+"${args[@]}"}

if [[ "$dry_run" != true && "$custom_output" != true ]]; then
  mkdir -p -- "$(dirname "$manifest")"
  printf '%s\n' "$week" > "$manifest"
  printf 'Review data/archive/%s.json and public/archive/%s.html, then rerun with --push.\n' "$week" "$week"
fi

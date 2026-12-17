#!/usr/bin/env bash
set -euo pipefail

site_dir=$1
staging_dir=$(mktemp -d "${RUNNER_TEMP:-/tmp}/athenapk-doc-previews.XXXXXX")

open_prs=$(gh api --paginate "repos/$GITHUB_REPOSITORY/pulls?state=open&base=main&per_page=100" \
  --jq '.[] | select(.head.repo.full_name == .base.repo.full_name) | [.number, .head.sha] | @tsv')

while IFS=$'\t' read -r number head_sha; do
  [[ -n "$number" ]] || continue

  # Match the current head of this PR, even if an older check finished later.
  run_id=$(gh api --method GET "repos/$GITHUB_REPOSITORY/actions/workflows/docs.yml/runs" \
    -f event=pull_request -f status=success -f head_sha="$head_sha" \
    --jq "first(.workflow_runs[] | select(any(.pull_requests[]?; .number == $number))) | .id")
  [[ -n "$run_id" ]] || continue

  artifact_id=$(gh api "repos/$GITHUB_REPOSITORY/actions/runs/$run_id/artifacts?name=documentation-html" \
    --jq 'first(.artifacts[] | select(.expired == false)) | .id')
  [[ -n "$artifact_id" ]] || continue

  preview="pr-$number"
  gh run download "$run_id" --repo "$GITHUB_REPOSITORY" --name documentation-html \
    --dir "$staging_dir/$preview"
  if [[ -f "$staging_dir/$preview/index.html" ]]; then
    mv "$staging_dir/$preview" "$site_dir/$preview"
  else
    echo "Skipping $preview because its artifact has no index.html"
  fi
done <<< "$open_prs"

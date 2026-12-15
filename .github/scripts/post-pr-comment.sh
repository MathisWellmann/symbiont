#!/usr/bin/env bash
# Post a markdown file as a comment on the pull request, or edit the comment
# that an earlier run of the same job posted, so every push updates one comment
# instead of adding another.
#
# Usage: post-pr-comment.sh <body-file> <key>
# Env: GITHUB_TOKEN, GITHUB_REPOSITORY, PR_NUMBER; GITHUB_API_URL (optional,
#      defaults to https://api.github.com); HEAD_SHA (optional, the reviewed
#      commit, named in the comment footer).
#
# The comment ends with the hidden marker `<!-- pr-comment:<key> -->`. The
# comment to edit is the newest one carrying that marker that the token's own
# user wrote (a quote of the marker by someone else is never edited). If the
# token's user cannot be determined, the marker alone is used.
#
# GitHub serves pull-request conversation comments through the issues API: a
# post is POST /repos/{owner}/{repo}/issues/{number}/comments and an edit is
# PATCH /repos/{owner}/{repo}/issues/comments/{id}. Listing is paginated
# (per_page), so the lookup walks pages until it finds the marker or runs out.
set -euo pipefail

if [ "$#" -lt 2 ]; then
  echo "usage: $0 <body-file> <key>" >&2
  exit 2
fi
body_file=$1
key=$2
marker="<!-- pr-comment:$key -->"

# No short `.pr.number` context field exists: it expands to the empty string,
# which silently mangles the URL.
if [ -z "${PR_NUMBER:-}" ]; then
  echo "no PR number in the event payload" >&2
  exit 1
fi
if [ -z "${GITHUB_REPOSITORY:-}" ]; then
  echo "GITHUB_REPOSITORY is unset" >&2
  exit 1
fi
api="${GITHUB_API_URL:-https://api.github.com}"
repo="$api/repos/$GITHUB_REPOSITORY"

comment=$(mktemp)
resp=$(mktemp)
trap 'rm -f "$comment" "$resp"' EXIT

# No `-f`: it discards the response body, which is where the API puts the
# actual reason a request was rejected. No `-L` on the mutations either: curl
# turns a redirected POST/PATCH into a GET, which would look like success while
# writing nothing.
call() {
  curl -sS -o "$resp" -w '%{http_code}' \
    -H "Authorization: Bearer $GITHUB_TOKEN" \
    -H "Accept: application/vnd.github+json" \
    -H "X-GitHub-Api-Version: 2022-11-28" \
    "$@"
}

# The comment to edit. A failed lookup only costs a duplicate comment, so it
# falls back to posting a new one instead of failing the review.
login=""
if [ "$(call "$api/user")" = "200" ]; then
  login=$(jq -r '.login // ""' "$resp")
fi
existing=""
page=1
while [ "$page" -le 10 ]; do
  list_code=$(call "$repo/issues/$PR_NUMBER/comments?per_page=100&page=$page")
  if [ "$list_code" != "200" ]; then
    echo "listing the comments failed (HTTP $list_code), posting a new one" >&2
    break
  fi
  # Match the token's user when known; an empty login matches on the marker
  # alone. The newest match is the highest id, whatever the list order.
  existing=$(jq -r --arg marker "$marker" --arg login "$login" \
    '[.[] | select((($login == "") or (.user.login == $login)) and ((.body // "") | contains($marker)))]
      | max_by(.id) | .id // empty' "$resp")
  if [ -n "$existing" ]; then
    break
  fi
  count=$(jq 'length' "$resp")
  if [ "$count" -lt 100 ]; then
    break
  fi
  page=$((page + 1))
done

footer="

_Reviewed commit ${HEAD_SHA:-unknown}._
$marker"
jq -n --rawfile body "$body_file" --arg footer "$footer" '{body: ($body + $footer)}' > "$comment"

if [ -n "$existing" ]; then
  code=$(call -X PATCH -H "Content-Type: application/json" --data @"$comment" \
    "$repo/issues/comments/$existing")
  expected=200
  action="updated comment $existing on"
else
  code=$(call -X POST -H "Content-Type: application/json" --data @"$comment" \
    "$repo/issues/$PR_NUMBER/comments")
  expected=201
  action="posted a comment to"
fi
if [ "$code" != "$expected" ]; then
  echo "writing the comment failed with HTTP $code:" >&2
  cat "$resp" >&2
  exit 1
fi
echo "$action PR #$PR_NUMBER"
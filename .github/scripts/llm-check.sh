#!/usr/bin/env bash
# Fail fast (instead of burning the job timeout) if the LLM gateway is not
# reachable or rejects the key. Env: LLM_API_KEY, LLM_BASE_URL.
set -euo pipefail

# The gateway rejects Bearer-carried virtual keys it does not recognize
# (old-format keys) with a bare 401, so an unset secret must fail here
# explicitly, with a readable reason.
if [ -z "${LLM_API_KEY:-}" ]; then
  echo "LLM_API_KEY is empty: Bifrost rejects every request without a virtual key" >&2
  exit 1
fi
# Bifrost requires the virtual key in the x-bf-vk header; Bearer is only
# recognized for sk-bf- prefixed keys, so an old-format key in the secret
# would otherwise surface as a misleading 401. The body is printed on failure
# (not -f): it names the reason, e.g. "virtual key is required" vs "access not
# found".
resp=$(mktemp)
trap 'rm -f "$resp"' EXIT
code=$(curl -sS --max-time 10 -o "$resp" -w '%{http_code}' -H "x-bf-vk: $LLM_API_KEY" "$LLM_BASE_URL/models")
case "$code" in
  2*) echo "inference endpoint reachable" ;;
  *)
    echo "inference endpoint returned HTTP $code:" >&2
    if [ -s "$resp" ]; then cat "$resp" >&2; else echo "(no response body)" >&2; fi
    exit 1
    ;;
esac

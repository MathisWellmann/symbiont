#!/usr/bin/env bash
# Run DeepSeek Harness (`dsh`) headless with read-only tools on a diff and
# write its review.
#
# Usage: dsh-review.sh <prompt-file> <diff-file> <review-file> <max-diff-bytes> [--append-system-prompt <file> ...]
# Env: LLM_API_KEY, LLM_BASE_URL, LLM_MODEL, LLM_CONTEXT_WINDOW, LLM_THINKING_LEVEL.
# Optional env:
#   DSH_REVIEW_SESSION_OUT    copy native `session.v*.jsonl.zstd` trajectory there
#   DSH_REVIEW_META_OUT       write JSON run metadata (timings, tokens, skill sha256)
#   DSH_REVIEW_TIMEOUT_SECS   inner timeout in seconds (default 900)
#   DSH_REVIEW_MAX_RETRIES    provider retry count (default 5)
#   DSH_REVIEW_RETRY_DELAY_MS initial retry backoff in ms (default 2000)
#
# An empty diff writes no review and succeeds so the caller stages SKIPPED.
set -euo pipefail

if [ "$#" -lt 4 ]; then
  echo "usage: $0 <prompt-file> <diff-file> <review-file> <max-diff-bytes> [--append-system-prompt <file> ...]" >&2
  exit 2
fi
prompt_file=$1 diff_file=$2 review_file=$3 max_bytes=$4
shift 4

require_uint() {
  local name=$1 val=$2 min=$3
  case "$val" in
    '' | *[!0-9]*)
      echo "$name must be an integer >= $min, got: $val" >&2
      exit 2
      ;;
  esac
  if [ "$val" -lt "$min" ]; then
    echo "$name must be an integer >= $min, got: $val" >&2
    exit 2
  fi
}

require_uint max-diff-bytes "$max_bytes" 1
require_uint DSH_REVIEW_TIMEOUT_SECS "${DSH_REVIEW_TIMEOUT_SECS:-900}" 1
require_uint DSH_REVIEW_MAX_RETRIES "${DSH_REVIEW_MAX_RETRIES:-5}" 0
require_uint DSH_REVIEW_RETRY_DELAY_MS "${DSH_REVIEW_RETRY_DELAY_MS:-2000}" 1

system_prompt_files=()
while [ "$#" -gt 0 ]; do
  case "$1" in
    --append-system-prompt)
      [ "$#" -ge 2 ] || { echo "missing path after --append-system-prompt" >&2; exit 2; }
      [ -r "$2" ] || { echo "system prompt file is not readable: $2" >&2; exit 1; }
      system_prompt_files+=("$2")
      shift 2
      ;;
    *)
      echo "unsupported option: $1 (expected --append-system-prompt <file>)" >&2
      exit 2
      ;;
  esac
done

rm -f "$review_file"
[ -z "${DSH_REVIEW_SESSION_OUT:-}" ] || rm -f "$DSH_REVIEW_SESSION_OUT"
[ -z "${DSH_REVIEW_META_OUT:-}" ] || rm -f "$DSH_REVIEW_META_OUT"
diff_bytes=$(wc -c < "$diff_file")
echo "diff size: $diff_bytes bytes"
if [ ! -s "$diff_file" ]; then
  echo "no reviewable changes"
  exit 0
fi
for var in LLM_API_KEY LLM_BASE_URL LLM_MODEL LLM_CONTEXT_WINDOW LLM_THINKING_LEVEL; do
  if [ -z "${!var:-}" ]; then
    echo "$var is empty" >&2
    exit 1
  fi
done
case "$LLM_THINKING_LEVEL" in
  off | minimal | low | medium | high | xhigh | max) ;;
  *)
    echo "unsupported LLM_THINKING_LEVEL: $LLM_THINKING_LEVEL" >&2
    exit 1
    ;;
esac

# dsh runs on Node, which ignores the system trust store. Bifrost's Let's
# Encrypt certificate verifies against Node's built-in roots; the host bundle
# (it carries `k3s-lan-ca`) is added for any endpoint the fleet CA still signs.
if [ -z "${NODE_EXTRA_CA_CERTS:-}" ]; then
  for bundle in "${SSL_CERT_FILE:-}" "${NIX_SSL_CERT_FILE:-}" /etc/ssl/certs/ca-certificates.crt; do
    if [ -n "$bundle" ] && [ -s "$bundle" ] && [ -r "$bundle" ]; then
      export NODE_EXTRA_CA_CERTS="$bundle"
      break
    fi
  done
fi
echo "extra CA bundle for dsh: ${NODE_EXTRA_CA_CERTS:-none}"

# Bifrost's /v1/models omits max_model_len; fall back to LLM_CONTEXT_WINDOW.
ctx=$(curl -fsS --max-time 10 -H "x-bf-vk: $LLM_API_KEY" "$LLM_BASE_URL/models" \
  | jq -r --arg fallback "$LLM_CONTEXT_WINDOW" '.data[0].max_model_len // $fallback')
require_uint ctx "$ctx" 1
max_tokens=$((ctx / 4))
if [ "$max_tokens" -gt 32768 ]; then max_tokens=32768; fi
echo "model window: $ctx tokens, output budget: $max_tokens tokens, thinking: $LLM_THINKING_LEVEL"

script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
plugin_src="$script_dir/dsh-review-prompt-plugin.mjs"
[ -r "$plugin_src" ] || { echo "missing review prompt plugin: $plugin_src" >&2; exit 1; }

# Isolated DSH_HOME per invocation so ~/.dsh and concurrent jobs never collide.
work_dir=$(mktemp -d "${RUNNER_TEMP:-/tmp}/dsh-review-XXXXXX")
trap 'rm -rf "$work_dir"' EXIT
export DSH_HOME="$work_dir/dsh-home"
mkdir -p "$DSH_HOME"
cp "$plugin_src" "$DSH_HOME/dsh-review-prompt-plugin.mjs"

if [ "${#system_prompt_files[@]}" -gt 0 ]; then
  system_prompt_file="$work_dir/system-prompt.md"
  : > "$system_prompt_file"
  for idx in "${!system_prompt_files[@]}"; do
    [ "$idx" -eq 0 ] || printf '\n\n' >> "$system_prompt_file"
    cat "${system_prompt_files[$idx]}" >> "$system_prompt_file"
  done
  export DSH_REVIEW_SYSTEM_PROMPT_FILE="$system_prompt_file"
fi

# Content hash of the prompt + injected skill/reference files so ClickHouse can
# attribute precision and yield changes to exact skill revisions.
skill_sha256=$({ cat "$prompt_file"; for f in "${system_prompt_files[@]}"; do printf '\0'; cat "$f"; done; } | sha256sum | awk '{print $1}')

# JSON scalars are valid YAML 1.2 scalars and safely quote any special chars.
base_url_json=$(jq -Rn --arg v "$LLM_BASE_URL" '$v')
model_json=$(jq -Rn --arg v "$LLM_MODEL" '$v')
thinking_json=$(jq -Rn --arg v "$LLM_THINKING_LEVEL" '$v')

# Configure Bifrost (apiKeyEnv + x-bf-vk via !!js, Qwen4 chatTemplateKwargs and
# reasoningEfforts) and lock tools to read-only `read`, `glob`, and `grep` (no
# shell, writes, web, subagents, or telemetry).
cat > "$DSH_HOME/cordis.patch.yml" <<EOF
- id: llm-pi-ai
  config:
    providers:
      bifrost:
        displayName: Bifrost
        api: openai-completions
        baseURL: $base_url_json
        apiKeyEnv: LLM_API_KEY
        headers:
          x-bf-vk: !!js process.env.LLM_API_KEY
        defaultContextWindow: $ctx
        defaultMaxTokens: $max_tokens
        compat:
          supportsDeveloperRole: false
          supportsReasoningEffort: false
          thinkingFormat: chat-template
          chatTemplateKwargs:
            enable_thinking: { \$var: thinking.enabled }
            reasoning_effort: { \$var: thinking.effort, omitWhenOff: true }
            preserve_thinking: true
        retryPolicy: { mode: normal, maxRetries: ${DSH_REVIEW_MAX_RETRIES:-5}, backoff: { initialDelayMs: ${DSH_REVIEW_RETRY_DELAY_MS:-2000} } }
        models:
          - id: $model_json
            name: $model_json
            input: [text]
            reasoningEfforts: { off: null, minimal: low, low: low, medium: medium, high: xhigh, xhigh: xhigh, max: xhigh }
- id: agent-default-model
  config: { provider: bifrost, model: $model_json, reasoningEffort: $thinking_json }
- id: system-prompt
  config: { includeHarnessIdentity: false, includeRuntimeContext: false, personaPrefix: "You are an automated CI pull-request reviewer." }
- insert:
    - { id: review-system-prompt, name: ./dsh-review-prompt-plugin.mjs }
- id: tool-fs
  config: { read: true, readImage: false, write: false, edit: false, applyPatch: false }
- id: compaction-basic
  config: { maxTokens: $max_tokens }
EOF
for plugin_id in \
  tool-bash tool-jobs tool-web tool-subagent tool-subagent-fork tool-subagent-control \
  tool-agent-team tool-workflow tool-todo tool-goal tool-skill tool-working-directory \
  skill skill-filesystem plan-mode agent-instructions session-title-llm session-telemetry-otel; do
  printf -- '- { id: %s, disabled: true }\n' "$plugin_id" >> "$DSH_HOME/cordis.patch.yml"
done

task_file="$work_dir/task.txt"
cat "$prompt_file" > "$task_file"
diff_input="$diff_file"
diff_truncated=false
if [ "$diff_bytes" -gt "$max_bytes" ]; then
  diff_input="$work_dir/diff.trunc"
  head -c "$max_bytes" "$diff_file" > "$diff_input"
  diff_truncated=true
  echo "diff truncated to $max_bytes bytes (context window limit)"
  printf '\n\nNOTE: the diff was truncated at %s bytes; review only what is present and mention the truncation in the summary.' "$max_bytes" >> "$task_file"
fi
{
  printf '\n\n```diff\n'
  cat "$diff_input"
  printf '\n```\n'
} >> "$task_file"

stream_file="$work_dir/dsh-stream.jsonl"
started_at_ms=$(date +%s%3N)
dsh_rc=0
timeout "${DSH_REVIEW_TIMEOUT_SECS:-900}" dsh --profile headless \
  --permission-mode read-only \
  --approval-policy never \
  --json \
  - < "$task_file" > "$stream_file" || dsh_rc=$?
finished_at_ms=$(date +%s%3N)
duration_ms=$((finished_at_ms - started_at_ms))
if [ "$duration_ms" -lt 0 ]; then duration_ms=0; fi

# Parse line-by-line with `fromjson?` so a partial trailing line left by a
# timeout kill never discards earlier valid events.
parsed_stream="$work_dir/dsh-stream.valid.jsonl"
jq -Rc 'fromjson? | select(type == "object")' "$stream_file" > "$parsed_stream" || : > "$parsed_stream"

final_json=$(jq -c 'select(.type == "final")' "$parsed_stream" | tail -n 1 || true)
session_id=$(jq -r 'select(.type == "session" or .type == "final") | .sessionId // empty' "$parsed_stream" | tail -n 1 || true)
reason_kind=$([ -n "$final_json" ] && printf '%s\n' "$final_json" | jq -r '.reason.kind // ""' || true)

session_filename=""
session_project_key=""
if [ -n "${DSH_REVIEW_SESSION_OUT:-}" ]; then
  if [ -n "$session_id" ]; then
    session_src=$(find "$DSH_HOME/sessions" -type f -path "*/$session_id/session*.jsonl.zstd" 2>/dev/null | sort -V | tail -n 1 || true)
  else
    session_src=$(find "$DSH_HOME/sessions" -type f -name 'session*.jsonl.zstd' 2>/dev/null | sort -V | tail -n 1 || true)
  fi
  if [ -n "$session_src" ] && [ -s "$session_src" ]; then
    mkdir -p "$(dirname "$DSH_REVIEW_SESSION_OUT")"
    cp "$session_src" "$DSH_REVIEW_SESSION_OUT"
    session_filename=$(basename "$session_src")
    session_project_key=$(basename "$(dirname "$(dirname "$session_src")")")
    if [ -z "$session_id" ]; then
      session_id=$(basename "$(dirname "$session_src")")
    fi
    echo "dsh session saved: $DSH_REVIEW_SESSION_OUT ($(wc -c < "$DSH_REVIEW_SESSION_OUT") bytes)"
  fi
fi

output_bytes=0
output_truncated=false
if [ "$dsh_rc" -eq 0 ] && [ -n "$final_json" ] && [ "$reason_kind" = "completed" ]; then
  printf '%s\n' "$final_json" | jq -r '.text // ""' > "$review_file"
  if [ -s "$review_file" ] && [ -n "$(tr -d '[:space:]' < "$review_file")" ]; then
    output_bytes=$(wc -c < "$review_file")
    if [ "$output_bytes" -gt 4000 ]; then
      { head -c 4000 "$review_file"; printf '\n\n_(review truncated at 4000 bytes)_\n'; } > "$work_dir/review.clipped"
      mv "$work_dir/review.clipped" "$review_file"
      output_truncated=true
      output_bytes=$(wc -c < "$review_file")
      echo "review truncated to 4000 bytes"
    fi
  else
    rm -f "$review_file"
  fi
fi

# Always write metadata once `dsh` has been invoked (including on failures/timeouts)
# so ClickHouse records failed runs and partial trajectories too.
if [ -n "${DSH_REVIEW_META_OUT:-}" ]; then
  mkdir -p "$(dirname "$DSH_REVIEW_META_OUT")"
  meta_tmp="$work_dir/meta.json"
  meta_args=(
    --arg model "$LLM_MODEL" --arg thinking_level "$LLM_THINKING_LEVEL"
    --arg skill_sha256 "$skill_sha256" --arg prompt_file "$prompt_file"
    --arg session_id "$session_id" --arg session_filename "$session_filename"
    --arg session_project_key "$session_project_key" --arg reason_kind "$reason_kind"
    --argjson context_window "$ctx" --argjson max_tokens "$max_tokens"
    --argjson diff_bytes "$diff_bytes" --argjson diff_truncated "$diff_truncated"
    --argjson output_bytes "$output_bytes" --argjson output_truncated "$output_truncated"
    --argjson started_at_ms "$started_at_ms" --argjson duration_ms "$duration_ms"
    --argjson exit_code "$dsh_rc"
  )
  # shellcheck disable=SC2016
  meta_filter='([.[] | select(.type == "status" and .phase == "step_end")]) as $steps | {
    model: $model, thinking_level: $thinking_level, context_window: $context_window, max_tokens: $max_tokens,
    skill_sha256: $skill_sha256, prompt_file: $prompt_file, diff_bytes: $diff_bytes, diff_truncated: $diff_truncated,
    output_bytes: $output_bytes, output_truncated: $output_truncated, started_at_ms: $started_at_ms,
    duration_ms: $duration_ms, exit_code: $exit_code, reason_kind: $reason_kind, session_id: $session_id,
    session_filename: $session_filename, session_project_key: $session_project_key,
    n_llm_steps: ($steps | length),
    n_tool_calls: ([.[] | select(.type == "tool_call")] | length),
    input_tokens: ([$steps[] | (.usage.inputTokens // 0)] | add // 0),
    cached_tokens: ([$steps[] | (.usage.cacheReadTokens // 0)] | add // 0),
    output_tokens: ([$steps[] | (.usage.outputTokens // 0)] | add // 0),
    reasoning_tokens: ([$steps[] | (.usage.reasoningTokens // 0)] | add // 0),
    total_tokens: ([$steps[] | (.usage.totalTokens // ((.usage.inputTokens // 0) + (.usage.outputTokens // 0)))] | add // 0)
  }'
  if ! jq -s "${meta_args[@]}" "$meta_filter" "$parsed_stream" > "$meta_tmp"; then
    echo "warning: failed to aggregate dsh stream metadata; writing minimal fallback" >&2
    jq -n "${meta_args[@]}" "[] | $meta_filter" > "$meta_tmp"
  fi
  mv "$meta_tmp" "$DSH_REVIEW_META_OUT"
fi

if [ "$dsh_rc" -ne 0 ]; then
  err_msg=$(jq -r '
    select(.type == "final" or .type == "error")
    | if .type == "error" then .message // empty
      elif (.reason.error.message // "") != "" then
        ((.reason.error.code // "") + (if (.reason.error.code // "") != "" then ": " else "" end) + .reason.error.message)
      else (.reason.kind // empty) end
  ' "$parsed_stream" | tail -n 1 || true)
  echo "dsh failed with exit code $dsh_rc${err_msg:+ ($err_msg)}" >&2
  exit "$dsh_rc"
fi

if [ -n "$final_json" ] && [ "$reason_kind" != "completed" ]; then
  echo "dsh did not complete cleanly (reason: ${reason_kind:-unknown})" >&2
  exit 1
fi

if [ ! -s "$review_file" ]; then
  echo "dsh produced an empty review (output budget exhausted or request rejected)" >&2
  exit 1
fi
echo "review written: $output_bytes bytes (session: ${session_id:-unknown})"

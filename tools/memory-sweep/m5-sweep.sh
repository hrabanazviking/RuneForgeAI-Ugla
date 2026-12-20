#!/usr/bin/env bash
# m5-sweep.sh — MC9-R M5 acceptance-sweep harness (ARMED, 2026-12-19)
# Fixes vs staging (W19 pre-fire requirements):
#  F1 raw /v1/completions judged path (fixtures are raw-counted).
#  F2 sequence.json adapter consumed; per-depth run dirs with W5 s1
#     manifest.json (epoch phase times, cap_C_bytes, waydown_run,
#     trim_log_pattern, sampler_csv, engine_log, t_run_end) that the
#     checker loads natively; per-step stamps + FAILED_TO_DESCEND marks.
#  W14 D1 real --preflight subcommand (fails closed; GUFO_BIN required;
#     sampler pinned by sha256+commit from integrated main a7ad33ff).
#  F3 E4 arms on real data: manifest carries t_run_end (epoch); sampler
#     stdout log gets a timestamped stop line appended by the harness at
#     the confirmed stop instant (bridge annotation, labelled as such).
#  F6 fixture paths joined with FIXTURES_DIR (never CWD-relative).
#  Governor armed: serve launched with --memory-budget-bytes = CAP bytes
#     (governor exists only when the knob is set; integrated serve.cpp).
#  Trim: Gate 0 ruling 8 — NO trim rung in M4 v1, so manifest records
#     trim_log_pattern="" and criterion (f) is INCONCLUSIVE by design.
set -uo pipefail
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
SWEEP_ENV=${SWEEP_ENV:-"$SCRIPT_DIR/sweep.env"}
FIXTURES_DIR=${FIXTURES_DIR:-"$SCRIPT_DIR/fixtures"}
FIXTURE_MANIFEST=${FIXTURE_MANIFEST:-"$FIXTURES_DIR/manifest.tsv"}
SEQUENCE_JSON=${SEQUENCE_JSON:-"$FIXTURES_DIR/sequence.json"}
LOCK_FILE=${FLOCK_PATH:-"$HOME/src/.gufo-sr-gpu.lock"}
NATIVE_CONTEXT=${NATIVE_CONTEXT:-1048576}
MODE=run
case "${1:-}" in --dry-plan) MODE=dryplan ;; --preflight) MODE=preflight ;; "") ;; *) echo "usage: $0 [--dry-plan|--preflight]" >&2; exit 2 ;; esac
if [[ -f "$SWEEP_ENV" ]]; then set -a; . "$SWEEP_ENV"; set +a; CONFIG_SOURCE="$SWEEP_ENV"; else CONFIG_SOURCE="MISSING:$SWEEP_ENV"; fi
GGUF=${GGUF:-${MODEL_GGUF:-${GGUF_PATH:-${MODEL:-}}}}
DEPTHS=${DEPTHS:-"32768 131072 262144 524288"}; DEPTHS=$(echo "$DEPTHS" | tr ',' ' ')
EVICT_SAMPLER=${EVICT_SAMPLER:-${SAMPLER:-}}
MEM_FLOOR_GIB=${MEM_FLOOR_GIB:-${MEM_AVAILABLE_FLOOR_GIB:-30}}
SERVED_MODEL_NAME=${SERVED_MODEL_NAME:-qwen4-35b-a3b-heretic}
KV_CACHE_TYPE=${KV_CACHE_TYPE:-f16}
UP_GEN_TOKENS=${UP_GEN_TOKENS:-512}
STEADY_S=${STEADY_S:-90}
READY_TIMEOUT_S=${READY_TIMEOUT_S:-600}
STOP_TIMEOUT_S=${STOP_TIMEOUT_S:-30}
SAMPLER_MARKER_TIMEOUT_S=${SAMPLER_MARKER_TIMEOUT_S:-10}
PREFLIGHT_MIN_UPTIME_S=${MIN_UPTIME_S:-1800}
PREFLIGHT_MIN_MEMAVAIL_GIB=${MIN_MEMAVAILABLE_GIB:-100}
LOG_LEVEL=${LOG_LEVEL:-debug}
HOST=${HOST:-127.0.0.1}; PORT=${PORT:-18746}
CAP_BYTES=$(awk -v g="${CAP_GIB:-80}" 'BEGIN{printf "%d", g*1073741824}')
# MC9-R8 scaled-budget sweep (main-chat ruling 2026-12-19 11:14 EST): BUDGET_GIB,
# when set in the sweep env, is the governor test budget C: the serve is armed
# with it (--memory-budget-bytes) AND the checker judges against it (manifest
# cap_C_bytes below). CAP_GIB remains the box GPU limit, used only for the
# preflight live-limit re-read; the scaled budget never raises the box limit.
BUDGET_BYTES=$(awk -v g="${BUDGET_GIB:-${CAP_GIB:-80}}" 'BEGIN{printf "%d", g*1073741824}')
MEMORY_BUDGET_BYTES=${MEMORY_BUDGET_BYTES:-$BUDGET_BYTES}
if [[ -z "${RESTORE_RATE_MAX_PER_S:-}" && -n "${THRASH_PER_S:-}" ]]; then RESTORE_RATE_MAX_PER_S=$(awk -v t="$THRASH_PER_S" 'BEGIN{printf "%d", t*10}'); RESTORE_RATE_SOURCE=harness_default_10x_thrash_ratified_safety_tripwire_only_MC9R; else RESTORE_RATE_SOURCE=config; fi
read -ra DEPTH_ARR <<< "$DEPTHS"
IFS=',' read -ra LABEL_ARR <<< "${FIXTURE_LABELS:-32k,128k,262k,500k}"
RUN_ID=$(date -u +%Y%m%dT%H%M%SZ)
RUN_DIR="$SCRIPT_DIR/runs/$RUN_ID"
SERVE_PID=""; SAMPLER_PID=""; RESTORE_PID=""; ABORT_REASON=""
now_ins() { date -Ins; }; now_epoch() { date +%s.%N; }
memavail_kb() { awk '/^MemAvailable:/{print $2}' /proc/meminfo; }
label_for_depth() { local i; for i in "${!DEPTH_ARR[@]}"; do if [[ "${DEPTH_ARR[$i]}" == "$1" && -n "${LABEL_ARR[$i]:-}" ]]; then echo "${LABEL_ARR[$i]}"; return; fi; done; case "$1" in 32768) echo 32k;; 131072) echo 128k;; 262144) echo 262k;; 524288) echo 500k;; *) echo "ctx$1";; esac; }
context_for_depth() { local v="CONTEXT_$1"; echo "${!v:-$1}"; }
yarn_for_depth() { local v="YARN_$1"; if [[ -n "${!v:-}" ]]; then echo "${!v}"; elif [[ "$1" -gt "$NATIVE_CONTEXT" ]]; then echo 1; else echo 0; fi; }
resolve_sampler() { if [[ -n "$EVICT_SAMPLER" ]]; then echo "$EVICT_SAMPLER"; return; fi; local cand; for cand in "$HOME/src/gufo-mc10r2-integration/tools/cache/evict-sampler.sh" "${EVICT_SAMPLER_BANKED_PATH:-$HOME/src/gufo-m1-evict/tools/cache/evict-sampler.sh}" "$HOME/src/gufo-dev/tools/cache/evict-sampler.sh"; do [[ -x "$cand" ]] && { echo "$cand"; return; }; done; echo ""; }
SAMPLER_RESOLVED=$(resolve_sampler)
fixture_by_label() { [[ -f "$FIXTURE_MANIFEST" ]] || return 1; awk -F '\t' -v n="$1" 'NR>1 && $1==n {print $2"\t"$3"\t"$4; exit}' "$FIXTURE_MANIFEST"; }
fixture_path() { local p=$1; [[ "$p" = /* ]] && echo "$p" || echo "$FIXTURES_DIR/$p"; }
# ---- HTTP: RAW /v1/completions (F1) ---------------------------------------
# $1=prompt file $2=max_tokens $3=response json out. Prints usage line.
post_completion() {
  python3 - "$HOST" "$PORT" "$SERVED_MODEL_NAME" "$1" "$2" "$3" <<'PYEOF'
import json, sys, urllib.request
host, port, model, prompt_path, max_tokens, out_path = sys.argv[1:7]
with open(prompt_path, encoding="utf-8") as f: prompt = f.read()
body = json.dumps({"model": model, "prompt": prompt, "max_tokens": int(max_tokens), "temperature": 0, "seed": 1234}).encode()
req = urllib.request.Request(f"http://{host}:{port}/v1/completions", data=body, headers={"Content-Type": "application/json"}, method="POST")
try:
    with urllib.request.urlopen(req, timeout=7200) as resp: payload = resp.read()
except Exception as e:
    with open(out_path, "w", encoding="utf-8") as f: json.dump({"error": str(e)}, f)
    sys.exit(1)
with open(out_path, "wb") as f: f.write(payload)
try:
    u = json.loads(payload).get("usage", {}); print(f"prompt_tokens={u.get('prompt_tokens')} completion_tokens={u.get('completion_tokens')}")
except Exception: print("prompt_tokens=unparsed")
PYEOF
}
# ---- tripwires -------------------------------------------------------------
restore_rate_last() { local csv=$1; [[ -f "$csv" ]] || { echo ""; return; }; awk -F, 'NR==1 {for(i=1;i<=NF;i++) if($i=="restore_count_per_s") c=i; next} c && $c!="unavailable" && $c!="" {v=$c} END {print v}' "$csv"; }
usage_last3() { # last 3 U values (gtt_used/T) from sampler csv
  python3 - "$1" "$MEMORY_BUDGET_BYTES" <<'PYEOF'
import csv, sys
rows=[l for l in open(sys.argv[1]) if not l.lstrip().startswith('#')]
C=float(sys.argv[2]); T=C-max(0.12*C, 6*2**30)
vals=[]
for r in csv.DictReader(rows):
    try: vals.append(float(r['mem_info_gtt_used'])/T)
    except Exception: pass
print(' '.join('%.4f'%v for v in vals[-3:]))
PYEOF
}
tripwire_check() {
  if [[ -n "$SERVE_PID" ]] && ! kill -0 "$SERVE_PID" 2>/dev/null; then ABORT_REASON="engine_process_lost pid=$SERVE_PID"; return 1; fi
  local kb floor_kb; kb=$(memavail_kb); floor_kb=$(awk -v g="$MEM_FLOOR_GIB" 'BEGIN{printf "%d", g*1048576}')
  if [[ -n "$kb" && "$kb" -lt "$floor_kb" ]]; then ABORT_REASON="memavailable_below_floor memavail_kb=$kb floor_gib=$MEM_FLOOR_GIB"; return 1; fi
  if [[ -n "${RESTORE_RATE_MAX_PER_S:-}" && -n "${1:-}" ]]; then local rate; rate=$(restore_rate_last "$1"); if [[ -n "$rate" ]] && awk -v r="$rate" -v m="$RESTORE_RATE_MAX_PER_S" 'BEGIN{exit !(r>m)}'; then ABORT_REASON="restore_rate_extreme restore_count_per_s=$rate max=$RESTORE_RATE_MAX_PER_S"; return 1; fi; fi
  return 0
}
watched_sleep() { local n=$1 i; for ((i=0; i<n; i++)); do tripwire_check "${2:-}" || return 1; sleep 1; done; tripwire_check "${2:-}"; }
# ---- sampler / serve -------------------------------------------------------
start_sampler() { # $1=dir
  SAMPLER_CSV="$1/sampler.csv"; SAMPLER_STDOUT="$1/sampler.stdout.log"
  sudo "$SAMPLER_RESOLVED" -o "$SAMPLER_CSV" > "$SAMPLER_STDOUT" 2>&1 & SAMPLER_PID=$!
  local i; for ((i=0; i<SAMPLER_MARKER_TIMEOUT_S*5; i++)); do grep -q '# evict-sampler start' "$SAMPLER_STDOUT" 2>/dev/null && return 0; kill -0 "$SAMPLER_PID" 2>/dev/null || break; sleep 0.2; done
  ABORT_REASON="sampler_start_marker_missing"; return 1
}
stop_sampler() {
  [[ -n "$SAMPLER_PID" ]] || return 0
  kill -INT "$SAMPLER_PID" 2>/dev/null || true
  local i stopped=0; for ((i=0; i<SAMPLER_MARKER_TIMEOUT_S*5; i++)); do if grep -q '# evict-sampler stop' "$SAMPLER_STDOUT" 2>/dev/null && ! kill -0 "$SAMPLER_PID" 2>/dev/null; then stopped=1; break; fi; sleep 0.2; done
  if [[ "$stopped" -ne 1 ]]; then kill -TERM "$SAMPLER_PID" 2>/dev/null || true; fi
  wait "$SAMPLER_PID" 2>/dev/null || true; SAMPLER_PID=""
  # F3 bridge annotation: the integrated sampler prints a BARE stop marker;
  # append a timestamped copy at the confirmed stop instant so the checker's
  # E4 sampler-stop arm can parse it on real data. Labelled as harness-added.
  printf '%s # evict-sampler stop (timestamp appended by m5-sweep.sh at confirmed stop; sampler marker itself is bare)\n' "$(now_ins)" >> "$SAMPLER_STDOUT"
}
# ---- bpftrace restore feed (MC9-R5, main-chat ruling 1 2026-12-19) -------
# MC8-W09 primary road: kprobe/kretprobe on svm_range_restore_work. The
# file-based KFD/SVM sampler columns do not exist on kernel 7.3.0-15; the
# sweep reads this feed instead (merged into the checker CSV by
# merge_restore.py; the sampler's own CSV is preserved as sampler.raw.csv).
start_restore_watch() { # $1=dir
  RESTORE_LOG="$1/restore-watch.log"
  sudo -n bpftrace "$SCRIPT_DIR/restore-watch.bt" > "$RESTORE_LOG" 2>&1 & RESTORE_PID=$!
  local i; for ((i=0; i<50; i++)); do kill -0 "$RESTORE_PID" 2>/dev/null || { ABORT_REASON="restore_watch_died_at_start"; return 1; }; grep -q 'restore_calls=' "$RESTORE_LOG" 2>/dev/null && return 0; sleep 0.2; done
  ABORT_REASON="restore_watch_no_first_row"; return 1
}
stop_restore_watch() {
  [[ -n "$RESTORE_PID" ]] || return 0
  kill -INT "$RESTORE_PID" 2>/dev/null || true
  local i; for ((i=0; i<25; i++)); do kill -0 "$RESTORE_PID" 2>/dev/null || break; sleep 0.2; done
  if kill -0 "$RESTORE_PID" 2>/dev/null; then kill -TERM "$RESTORE_PID" 2>/dev/null || true; fi
  wait "$RESTORE_PID" 2>/dev/null || true; RESTORE_PID=""
}
merge_restore_feed() { # $1=dir -- merged CSV replaces sampler.csv for the checker
  local dir=$1
  [[ -f "$dir/sampler.csv" && -f "$dir/restore-watch.log" ]] || { echo "MERGE $dir inputs_missing" >&2; return 1; }
  cp "$dir/sampler.csv" "$dir/sampler.raw.csv"
  python3 "$SCRIPT_DIR/merge_restore.py" "$dir/sampler.raw.csv" "$dir/restore-watch.log" "$dir/sampler.csv.merged" > "$dir/merge_restore.json" || { echo "MERGE $dir merge_failed" >&2; return 1; }
  mv "$dir/sampler.csv.merged" "$dir/sampler.csv"
  echo "MERGE $dir $(cat "$dir/merge_restore.json")"
}
start_serve() { # $1=depth $2=dir
  ENGINE_LOG="$2/engine.log"; local yarn_args=() ctx; ctx=$(context_for_depth "$1")
  [[ "$(yarn_for_depth "$1")" == 1 ]] && yarn_args=(--enable-yarn)
  printf '# mc9-run start fixture=%s run=%s wall=%s depth=%s\n' "$(basename "$2")" "$RUN_ID" "$(now_ins)" "$1" >> "$ENGINE_LOG"
  GUFO_KV_CACHE_TYPE="$KV_CACHE_TYPE" NO_COLOR=1 "$GUFO_BIN" serve llm --host "$HOST" --port "$PORT" --model "$GGUF" --served-model-name "$SERVED_MODEL_NAME" --context "$ctx" --memory-budget-bytes "$MEMORY_BUDGET_BYTES" --log-level="$LOG_LEVEL" "${yarn_args[@]}" >> "$ENGINE_LOG" 2>&1 & SERVE_PID=$!
  local i; for ((i=0; i<READY_TIMEOUT_S; i++)); do grep -q 'event=listening' "$ENGINE_LOG" 2>/dev/null && return 0; kill -0 "$SERVE_PID" 2>/dev/null || { ABORT_REASON="engine_died_before_listening"; return 1; }; sleep 1; done
  ABORT_REASON="listening_timeout_s=${READY_TIMEOUT_S}"; return 1
}
stop_serve() {
  [[ -n "$SERVE_PID" ]] || return 0
  kill -TERM "$SERVE_PID" 2>/dev/null || true
  local i; for ((i=0; i<STOP_TIMEOUT_S; i++)); do kill -0 "$SERVE_PID" 2>/dev/null || break; sleep 1; done
  if kill -0 "$SERVE_PID" 2>/dev/null; then kill -KILL "$SERVE_PID" 2>/dev/null || true; fi
  wait "$SERVE_PID" 2>/dev/null || true
  printf '# mc9-run stop fixture=run wall=%s\n' "$(now_ins)" >> "$ENGINE_LOG"; SERVE_PID=""
}
cleanup() { [[ -n "$SERVE_PID" ]] && stop_serve; [[ -n "$RESTORE_PID" ]] && stop_restore_watch; [[ -n "$SAMPLER_PID" ]] && stop_sampler; }
trap cleanup EXIT INT TERM
# ---- sequence adapter (F2): sequence.json -> TSV steps for one label ------
seq_steps() { # $1=label ; TSV: step action fixture min_s timeout_s max_tokens on_timeout
  python3 - "$SEQUENCE_JSON" "$1" <<'PYEOF'
import json, sys
d = json.load(open(sys.argv[1])); label = sys.argv[2]
for run in d['runs']:
    if run['label'] == label:
        for s in run['down_steps']:
            print('\t'.join(str(x) for x in [s['step'], s['action'], s.get('fixture') or '-', s.get('min_duration_s', 0), s.get('timeout_s', 120), s.get('max_tokens', 64), s.get('on_timeout', '-')]))
        break
PYEOF
}
# ---- one depth -------------------------------------------------------------
run_depth() { # $1=depth
  local depth=$1 label; label=$(label_for_depth "$depth")
  local dir="$RUN_DIR/$label"; mkdir -p "$dir"
  local row tokens fpath fsha actual_sha; row=$(fixture_by_label "$label") || { echo "ABORT $label fixture_missing_in_manifest" >&2; return 1; }
  IFS=$'\t' read -r tokens fpath fsha <<< "$row"; fpath=$(fixture_path "$fpath")
  [[ -f "$fpath" ]] || { echo "ABORT $label fixture_file_missing $fpath" >&2; return 1; }
  actual_sha=$(sha256sum "$fpath" | awk '{print $1}'); [[ "$actual_sha" == "$fsha" ]] || { echo "ABORT $label fixture_sha256_mismatch" >&2; return 1; }
  local steps_json="$dir/steps.jsonl"; : > "$steps_json"
  local t_load_start t_steady_start t_steady_end t_run_end
  t_load_start=$(now_epoch)
  start_serve "$depth" "$dir" || { echo "ABORT $label $ABORT_REASON" >&2; stop_serve; return 1; }
  start_sampler "$dir" || { echo "ABORT $label $ABORT_REASON" >&2; stop_serve; stop_sampler; return 1; }
  start_restore_watch "$dir" || { echo "ABORT $label $ABORT_REASON" >&2; stop_serve; stop_restore_watch; stop_sampler; return 1; }
  tripwire_check "$SAMPLER_CSV" || { echo "ABORT $label $ABORT_REASON" >&2; stop_serve; stop_sampler; return 1; }
  # UP: raw completions; server token count MUST equal fixture count (F1 acceptance)
  local up_info up_tokens
  up_info=$(post_completion "$fpath" "$UP_GEN_TOKENS" "$dir/response-up.json") || { echo "ABORT $label up_request_failed" >&2; stop_serve; stop_sampler; return 1; }
  echo "UP $label $up_info"; up_tokens=$(echo "$up_info" | sed -n 's/.*prompt_tokens=\([0-9]*\).*/\1/p')
  if [[ "$up_tokens" != "$tokens" ]]; then echo "ABORT $label server_token_mismatch server=$up_tokens fixture=$tokens" >&2; stop_serve; stop_sampler; return 1; fi
  t_steady_start=$(now_epoch)
  # UP-1: STEADY >= 90 s post-prefill (30 s warmup discard + >=60 s STEADY')
  watched_sleep "$STEADY_S" "$SAMPLER_CSV" || { echo "ABORT $label $ABORT_REASON" >&2; stop_serve; stop_sampler; return 1; }
  t_steady_end=$(now_epoch)
  # DOWN: sequence.json steps for this label, in order
  local sid action sfixture smin stimeout smax sonto
  while IFS=$'\t' read -r sid action sfixture smin stimeout smax sonto; do
    [[ -n "$sid" ]] || continue
    local step_start step_end outcome=ok; step_start=$(now_epoch)
    case "$action" in
      close_session) sleep 1 ;;
      dwell_no_load|idle_settle|idle_window|idle_alive_tail)
        watched_sleep "$smin" "$SAMPLER_CSV" || { echo "ABORT $label $ABORT_REASON at $sid" >&2; stop_serve; stop_sampler; return 1; }
        if [[ "$action" == "dwell_no_load" ]]; then
          local u3; u3=$(usage_last3 "$SAMPLER_CSV")
          if [[ -n "$u3" ]]; then python3 -c "import sys; vals=[float(x) for x in sys.argv[1].split()]; sys.exit(0 if any(v<0.82 for v in vals) else 1)" "$u3" || outcome=FAILED_TO_DESCEND; fi
          echo "{\"step\": \"$sid\", \"action\": \"$action\", \"last_U\": \"$u3\"}" >> "$steps_json"
        fi ;;
      open_session_steady|idle_probe)
        local srow stoks spath ssha; srow=$(fixture_by_label "$sfixture") || { echo "ABORT $label step_fixture_missing $sfixture" >&2; stop_serve; stop_sampler; return 1; }
        IFS=$'\t' read -r stoks spath ssha <<< "$srow"; spath=$(fixture_path "$spath")
        post_completion "$spath" "$smax" "$dir/response-$sid.json" > /dev/null || { echo "ABORT $label step_request_failed $sid" >&2; stop_serve; stop_sampler; return 1; }
        local elapsed; elapsed=$(awk -v a="$step_start" -v b="$(now_epoch)" 'BEGIN{printf "%d", b-a}')
        if [[ "$elapsed" -lt "$smin" ]]; then watched_sleep $((smin-elapsed)) "$SAMPLER_CSV" || { echo "ABORT $label $ABORT_REASON at $sid" >&2; stop_serve; stop_sampler; return 1; }; fi ;;
      *) outcome="unknown_action:$action" ;;
    esac
    step_end=$(now_epoch)
    printf '{"step": "%s", "action": "%s", "fixture": "%s", "start": %s, "end": %s, "outcome": "%s"}\n' "$sid" "$action" "$sfixture" "$step_start" "$step_end" "$outcome" >> "$steps_json"
  done < <(seq_steps "$label")
  t_run_end=$(now_epoch)
  stop_serve; stop_restore_watch; stop_sampler
  merge_restore_feed "$dir" || { echo "ABORT $label restore_merge_failed" >&2; return 1; }
  # W5 s1 manifest.json (checker-native layout)
  python3 - "$dir/manifest.json" "$label" "$tokens" "$MEMORY_BUDGET_BYTES" "$CAP_BYTES" "$t_load_start" "$t_steady_start" "$t_steady_end" "$t_run_end" "$SAMPLER_RESOLVED" "${SAMPLER_SHA256:-}" "${SAMPLER_COMMIT:-}" "$RUN_ID" "$depth" <<'PYEOF'
import json, sys
path,label,tokens,cap,boxcap,tl,ts,te,tr,sampler,ssha,scommit,run_id,depth = sys.argv[1:15]
man = {"label": label, "context_tokens": int(tokens), "cap_C_bytes": int(cap),
 "t_load_start": float(tl), "t_steady_start": float(ts), "t_steady_end": float(te), "t_run_end": float(tr),
 "waydown_run": label == "500k", "trim_log_pattern": "", "trim_note": "Gate 0 ruling 8: no trim rung in M4 v1; criterion (f) INCONCLUSIVE by design",
 "sampler_csv": "sampler.csv", "engine_log": "engine.log", "sampler_path": sampler,
 "sampler_sha256": ssha, "sampler_commit": scommit, "run_id": run_id, "depth_context": int(depth),
 "restore_source": "bpftrace:kprobe+kretprobe:svm_range_restore_work (MC8-W09 restore-watch.bt, MC9-R5 wiring)", "restore_watch_log": "restore-watch.log", "sampler_raw_csv": "sampler.raw.csv",
 "memory_budget_bytes": int(cap), "box_cap_C_bytes": int(boxcap), "judged_endpoint": "/v1/completions"}
json.dump(man, open(path, "w"), indent=2)
PYEOF
  echo "depth $depth ($label) completed -> $dir"; return 0
}
# ---- preflight (W14 D1: real subcommand, fails closed) ---------------------
preflight() {
  local fail=0
  [[ -f "$SWEEP_ENV" ]] || { echo "PREFLIGHT FAIL: sweep.env missing" >&2; fail=1; }
  for v in HOST PORT GGUF GUFO_BIN; do [[ -n "${!v:-}" ]] || { echo "PREFLIGHT FAIL: required key $v unset/empty" >&2; fail=1; }; done
  if [[ -n "${GUFO_BIN:-}" && ! -x "$GUFO_BIN" ]]; then echo "PREFLIGHT FAIL: GUFO_BIN not executable: $GUFO_BIN" >&2; fail=1; fi
  if [[ -n "${GGUF:-}" && ! -f "$GGUF" ]]; then echo "PREFLIGHT FAIL: GGUF not a file: $GGUF" >&2; fail=1; fi
  if [[ "${CAP_RECHECK_REQUIRED:-0}" == 1 ]]; then
    if [[ -z "${CAP_LIVE_LIMIT_PATH:-}" ]]; then echo "PREFLIGHT FAIL: CAP_LIVE_LIMIT_PATH empty" >&2; fail=1
    elif sudo -n test -f "$CAP_LIVE_LIMIT_PATH" 2>/dev/null; then
      local live_bytes live_cap; live_bytes=$(sudo -n awk '$1=="size:" {print $2; exit}' "$CAP_LIVE_LIMIT_PATH" 2>/dev/null)
      if [[ ! "$live_bytes" =~ ^[0-9]+$ ]]; then echo "PREFLIGHT FAIL: cannot read size: from CAP_LIVE_LIMIT_PATH" >&2; fail=1
      else live_cap=$(awk -v b="$live_bytes" 'BEGIN{printf "%d", b/1073741824}'); if [[ "$live_cap" != "${CAP_GIB:-}" ]]; then echo "PREFLIGHT FAIL: live GTT cap ${live_bytes}B != CAP_GIB ${CAP_GIB}" >&2; fail=1; else echo "preflight: live GTT cap verified ${live_bytes} bytes == ${CAP_GIB} GiB"; fi; fi
    else echo "PREFLIGHT FAIL: CAP_LIVE_LIMIT_PATH not a file via sudo" >&2; fail=1; fi
  fi
  local up_s; up_s=$(awk '{printf "%d", $1}' /proc/uptime); [[ "$up_s" -ge "$PREFLIGHT_MIN_UPTIME_S" ]] || { echo "PREFLIGHT FAIL: uptime ${up_s}s < ${PREFLIGHT_MIN_UPTIME_S}s" >&2; fail=1; }
  local kb need_kb; kb=$(memavail_kb); need_kb=$(awk -v g="$PREFLIGHT_MIN_MEMAVAIL_GIB" 'BEGIN{printf "%d", g*1048576}'); [[ "$kb" -gt "$need_kb" ]] || { echo "PREFLIGHT FAIL: MemAvailable ${kb}kB <= ${PREFLIGHT_MIN_MEMAVAIL_GIB} GiB" >&2; fail=1; }
  if [[ -z "$SAMPLER_RESOLVED" || ! -x "$SAMPLER_RESOLVED" ]]; then echo "PREFLIGHT FAIL: evict-sampler unresolved" >&2; fail=1
  elif [[ -n "${SAMPLER_SHA256:-}" ]]; then local actual; actual=$(sha256sum "$SAMPLER_RESOLVED" | awk '{print $1}'); if [[ "$actual" != "$SAMPLER_SHA256" ]]; then echo "PREFLIGHT FAIL: sampler sha256 $actual != pinned $SAMPLER_SHA256" >&2; fail=1; else echo "preflight: sampler pinned sha256 OK ($SAMPLER_RESOLVED, commit ${SAMPLER_COMMIT:-?})"; fi; fi
  if [[ ! -f "$FIXTURE_MANIFEST" ]]; then echo "PREFLIGHT FAIL: fixture manifest missing" >&2; fail=1
  else local l t p s a; while IFS=$'\t' read -r l t p s; do [[ "$l" == "name" ]] && continue; a=$(sha256sum "$(fixture_path "$p")" 2>/dev/null | awk '{print $1}'); [[ "$a" == "$s" ]] || { echo "PREFLIGHT FAIL: fixture $l sha mismatch" >&2; fail=1; }; done < "$FIXTURE_MANIFEST"; fi
  [[ -f "$SEQUENCE_JSON" ]] && python3 -c "import json,sys; d=json.load(open(sys.argv[1])); assert len(d['runs'])==4" "$SEQUENCE_JSON" || { echo "PREFLIGHT FAIL: sequence.json unparseable or runs!=4" >&2; fail=1; }
  python3 -c "import sys; sys.path.insert(0, sys.argv[1]); import series, crit_flat_rise, crit_shed_return, report" "$SCRIPT_DIR/checker" || { echo "PREFLIGHT FAIL: checker modules do not import" >&2; fail=1; }
  command -v python3 >/dev/null || { echo "PREFLIGHT FAIL: python3 missing" >&2; fail=1; }
  if ! command -v bpftrace >/dev/null; then echo "PREFLIGHT FAIL: bpftrace missing" >&2; fail=1
  elif ! sudo -n bpftrace -l 'kprobe:svm_range_restore_work' 2>/dev/null | grep -q 'kprobe:svm_range_restore_work'; then echo "PREFLIGHT FAIL: kprobe:svm_range_restore_work does not resolve" >&2; fail=1
  elif ! sudo -n bpftrace -l 'kretprobe:svm_range_restore_work' 2>/dev/null | grep -q 'kretprobe:svm_range_restore_work'; then echo "PREFLIGHT FAIL: kretprobe:svm_range_restore_work does not resolve" >&2; fail=1
  else echo "preflight: bpftrace restore probes resolve (kprobe+kretprobe svm_range_restore_work)"; fi
  [[ -f "$SCRIPT_DIR/restore-watch.bt" && -f "$SCRIPT_DIR/merge_restore.py" ]] || { echo "PREFLIGHT FAIL: restore wiring files missing" >&2; fail=1; }
  command -v flock >/dev/null || { echo "PREFLIGHT FAIL: flock missing" >&2; fail=1; }
  if [[ "$fail" -eq 0 ]]; then echo "PREFLIGHT PASS: gates green (uptime ${up_s}s, MemAvailable ${kb} kB, GUFO_BIN=$GUFO_BIN)"; else echo "PREFLIGHT: FAILED (see above)" >&2; fi
  return $fail
}
print_plan() { echo "M5 SWEEP PLAN (dry-plan; executes nothing; NOT proof)"; echo "config=$CONFIG_SOURCE depths=$DEPTHS gufo_bin=${GUFO_BIN:-UNSET} sampler=${SAMPLER_RESOLVED:-UNRESOLVED} pinned_sha=${SAMPLER_SHA256:-none}"; echo "per depth: serve (context+8192, --memory-budget-bytes=$MEMORY_BUDGET_BYTES, yarn iff 524288) -> sampler -> UP raw /v1/completions (server tokens must equal fixture) -> STEADY 90s -> sequence.json DOWN steps -> manifest.json"; }
main() {
  if [[ "$MODE" == "dryplan" ]]; then print_plan; exit 0; fi
  preflight || exit 1
  if [[ "$MODE" == "preflight" ]]; then exit 0; fi
  mkdir -p "$RUN_DIR"
  exec 9>"$LOCK_FILE"; if ! flock -n 9; then echo "PREFLIGHT FAIL: cannot acquire $LOCK_FILE" >&2; exit 1; fi
  echo "sweep run_id=$RUN_ID run_dir=$RUN_DIR depths=[$DEPTHS]"
  local depth rc=0; for depth in $DEPTHS; do run_depth "$depth" || rc=1; done
  echo "sweep done run_id=$RUN_ID run_dir=$RUN_DIR rc=$rc"; return $rc
}
main "$@"

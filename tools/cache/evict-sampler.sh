#!/usr/bin/env bash
# evict-sampler.sh — KFD/GTT memory-pressure sampler
# Read-only, 1 Hz, CSV. Counters are cumulative in the kernel,
# so the sampler emits per-interval deltas where that is the
# useful number, and absolute values otherwise. Missing counters
# emit "unavailable" rather than aborting — a missing tracepoint
# must never cost you the run.
#
# usage:
#   sudo ./evict-sampler.sh -o "knee-$C.csv" &
#   # run the load, then kill %1
#   # the sampler prints "# evict-sampler start" on stdout and
#   # "# evict-sampler stop" on exit, so a log and a CSV can be
#   # joined on time.
#
# columns (all *_per_s are deltas over the interval; the rest are
# absolute samples):
#   ts, mem_info_gtt_used, mem_info_vis_used,
#   mem_info_gtt_total, mem_info_vis_total,
#   evict_count_per_s, restore_count_per_s,
#   restore_pages_per_s, evict_pages_per_s,
#   minor_faults_per_s, major_faults_per_s,
#   gpu_busy_pct, vram_used, vram_total, pss_kb,
#   gtt_used_per_s, vis_used_per_s,
#   rss_kb, anon_kb, anon_hugepages_kb,
#   restore_calls_per_s, evict_calls_per_s,
#   thp_anon_kb, thp_shmem_kb,
#   kfd_svm_range_count, kfd_svm_restore_calls_per_s,
#   kfd_svm_evict_calls_per_s,
#   gpu_busy_percent, kfd_svm_range_restore_work,
#   amdgpu_gem_userptr_count,
#   amdgpu_gem_userptr_bytes, kfd_svm_range_restore_work_per_s
#
# House implementation of the fellowship spec (Vince's sampler
# header, usage and column list above, harvested 2026-12-18):
# this script is a house implementation written for Ugla slice
# M1 — it is NOT Vince's code, and no line of it is claimed to be.
#
# Notes for consumers: without -o, the start line, header, rows
# and stop line all interleave on stdout; the "#" lines are CSV
# comments and consumers must skip "#"-prefixed lines. With -o,
# the CSV file holds only the header and data rows; the start
# and stop lines still go to stdout.
#
# Test hook: EVICT_SAMPLER_ROOT (environment only, no CLI flag)
# prefixes every /sys and /proc source path, so a fixture tree
# can stand in for the real system. Unset in production.

set -u

INTERVAL_S=1
ROOT="${EVICT_SAMPLER_ROOT:-}"
UNAVAIL="unavailable"
HEADER="ts,mem_info_gtt_used,mem_info_vis_used,mem_info_gtt_total,mem_info_vis_total,evict_count_per_s,restore_count_per_s,restore_pages_per_s,evict_pages_per_s,minor_faults_per_s,major_faults_per_s,gpu_busy_pct,vram_used,vram_total,pss_kb,gtt_used_per_s,vis_used_per_s,rss_kb,anon_kb,anon_hugepages_kb,restore_calls_per_s,evict_calls_per_s,thp_anon_kb,thp_shmem_kb,kfd_svm_range_count,kfd_svm_restore_calls_per_s,kfd_svm_evict_calls_per_s,gpu_busy_percent,kfd_svm_range_restore_work,amdgpu_gem_userptr_count,amdgpu_gem_userptr_bytes,kfd_svm_range_restore_work_per_s"

# Auto-detect target comm names, in order (exact matches only).
# The engine binary's comm is exactly "gufo". Never select by
# the comm "python3": that is the resident supervisor and other
# unrelated supervisors, and it is never a target.
TARGET_NAMES=("gufo")

OUTFILE=""
PIN_PID=""
STOPPED=0

usage() {
    printf '%s\n' "usage: evict-sampler.sh [-o OUTFILE] [-p PID] [-h]" >&2
}

# ---- argument parsing -------------------------------------------------
while (( $# > 0 )); do
    case "$1" in
        -o)
            if (( $# < 2 )); then usage; exit 2; fi
            OUTFILE="$2"; shift 2 ;;
        -p)
            if (( $# < 2 )); then usage; exit 2; fi
            if [[ ! "$2" =~ ^[0-9]+$ ]]; then usage; exit 2; fi
            PIN_PID="$2"; shift 2 ;;
        -h|--help)
            printf '%s\n' "usage: evict-sampler.sh [-o OUTFILE] [-p PID] [-h]"
            printf '%s\n' "Read-only, 1 Hz, CSV KFD/GTT memory-pressure sampler."
            exit 0 ;;
        *)
            usage; exit 2 ;;
    esac
done

if (( BASH_VERSINFO[0] < 5 )); then
    printf '%s\n' "evict-sampler: bash >= 5 required" >&2
    exit 1
fi

# ---- output plumbing ----------------------------------------------------
if [[ -n "$OUTFILE" ]]; then
    if ! exec 3> "$OUTFILE"; then
        printf '%s\n' "evict-sampler: cannot open output file: $OUTFILE" >&2
        exit 1
    fi
else
    exec 3>&1
fi

cleanup() {
    if (( STOPPED == 0 )); then
        STOPPED=1
        printf '%s\n' "# evict-sampler stop"
    fi
    exec 3>&-
}
trap 'exit 0' INT TERM
trap cleanup EXIT

# ---- source resolution (once, at startup) -------------------------------
CARD_DEV=""
CARD_ID=""
for d in "$ROOT"/sys/class/drm/card[0-9]*/device; do
    if [[ -r "$d/mem_info_gtt_used" ]]; then
        CARD_DEV="$d"
        break
    fi
done
if [[ -n "$CARD_DEV" ]]; then
    _carddir="${CARD_DEV%/device}"
    CARD_ID="${_carddir##*card}"
fi

# SVM counter source: combined stats file, else per-key files.
declare -A SVM_PATH=()
SVM_MODE="none"
SVM_KEYS=(evict_count restore_count restore_pages evict_pages restore_calls evict_calls svm_range_count svm_restore_calls svm_evict_calls svm_range_restore_work gem_userptr_count gem_userptr_bytes)
SVM_COMBINED=""
for f in "$ROOT/sys/kernel/debug/dri/$CARD_ID/amdgpu_svm_stats" "$ROOT/sys/kernel/debug/kfd/svm_stats"; do
    if [[ -n "$CARD_ID" || "$f" == *"/kfd/"* ]] && [[ -r "$f" ]]; then
        SVM_COMBINED="$f"
        SVM_MODE="combined"
        break
    fi
done
if [[ "$SVM_MODE" == "none" ]]; then
    for k in "${SVM_KEYS[@]}"; do
        for f in "$ROOT/sys/kernel/debug/kfd/svm/$k" "$ROOT/sys/kernel/debug/dri/$CARD_ID/$k"; do
            if [[ -r "$f" ]]; then
                SVM_PATH["$k"]="$f"
                SVM_MODE="perkey"
                break
            fi
        done
    done
fi

VMSTAT_FILE="$ROOT/proc/vmstat"

# ---- helpers (builtins only) ---------------------------------------------
READ_VAL=""
READ_OK=0
read_int_file() {
    READ_VAL=""; READ_OK=0
    local p="$1" v=""
    [[ -r "$p" ]] || return 0
    IFS= read -r v < "$p" 2>/dev/null || return 0
    v="${v#"${v%%[![:space:]]*}"}"
    v="${v%"${v##*[![:space:]]}"}"
    if [[ "$v" =~ ^[0-9]+$ ]]; then
        READ_VAL="$v"; READ_OK=1
    fi
    return 0
}

NOW_MS=0
update_now_ms() {
    local sec="${EPOCHREALTIME%.*}" frac="${EPOCHREALTIME#*.}"
    frac="${frac:0:3}"
    while (( ${#frac} < 3 )); do frac="${frac}0"; done
    NOW_MS=$(( sec * 1000 + 10#$frac ))
}

declare -A PREV=()
declare -A PREV_OK=()
PREV_MS=0
DT_MS=0
CELL=""
compute_delta() {
    local key="$1" ok="$2" cur="$3" delta=0
    CELL="$UNAVAIL"
    if (( ok == 0 )); then
        unset 'PREV_OK[$key]'
        return 0
    fi
    if [[ -z "${PREV_OK[$key]:-}" ]] || (( DT_MS <= 0 )); then
        CELL="$UNAVAIL"
    else
        delta=$(( cur - PREV[$key] ))
        if (( delta < 0 )); then
            CELL="$UNAVAIL"
        else
            CELL=$(( delta * 1000 / DT_MS ))
        fi
    fi
    PREV[$key]="$cur"
    PREV_OK[$key]=1
    return 0
}

# ---- target process handling ----------------------------------------------
TARGET_PID=""
TARGET_STARTTIME=""
TARGET_DEAD=0
if [[ -n "$PIN_PID" ]]; then
    TARGET_PID="$PIN_PID"
fi

STAT_STARTTIME=""
read_starttime() {
    STAT_STARTTIME=""
    local pid="$1" content="" rest="" line=""
    local statfile="$ROOT/proc/$pid/stat"
    [[ -r "$statfile" ]] || return 0
    IFS= read -r line < "$statfile" 2>/dev/null || return 0
    content="$line"
    rest="${content##*) }"
    if [[ "$rest" == "$content" ]]; then return 0; fi
    local -a fields=()
    read -r -a fields <<< "$rest"
    if (( ${#fields[@]} > 19 )) && [[ "${fields[19]}" =~ ^[0-9]+$ ]]; then
        STAT_STARTTIME="${fields[19]}"
    fi
    return 0
}

detect_target() {
    TARGET_PID=""; TARGET_STARTTIME=""
    local entry="" pid="" comm_name="" best_pid=""
    for entry in "$ROOT"/proc/[0-9]*/comm; do
        comm_name=""
        IFS= read -r comm_name 2>/dev/null < "$entry" || continue
        [[ "$comm_name" == "${TARGET_NAMES[0]}" ]] || continue
        pid="${entry#"$ROOT"/proc/}"
        pid="${pid%/comm}"
        [[ "$pid" == *[!0-9]* ]] && continue
        if [[ -z "$best_pid" ]] || (( 10#$pid < 10#$best_pid )); then
            best_pid="$pid"
        fi
    done
    if [[ -n "$best_pid" ]]; then
        TARGET_PID="$best_pid"
        read_starttime "$TARGET_PID"
        TARGET_STARTTIME="$STAT_STARTTIME"
        printf '%s\n' "# evict-sampler: target pid $TARGET_PID (${TARGET_NAMES[0]})" >&2
    fi
    return 0
}

TARGET_OK=0
ensure_target() {
    TARGET_OK=0
    if [[ -n "$PIN_PID" ]]; then
        if (( TARGET_DEAD == 1 )); then return 0; fi
        if [[ ! -d "$ROOT/proc/$TARGET_PID" ]]; then return 0; fi
        read_starttime "$TARGET_PID"
        if [[ -z "$STAT_STARTTIME" ]]; then return 0; fi
        if [[ -z "$TARGET_STARTTIME" ]]; then
            TARGET_STARTTIME="$STAT_STARTTIME"
        elif [[ "$STAT_STARTTIME" != "$TARGET_STARTTIME" ]]; then
            TARGET_DEAD=1
            return 0
        fi
        TARGET_OK=1
        return 0
    fi
    if [[ -n "$TARGET_PID" ]]; then
        if [[ -d "$ROOT/proc/$TARGET_PID" ]]; then
            read_starttime "$TARGET_PID"
            if [[ -n "$STAT_STARTTIME" && "$STAT_STARTTIME" == "$TARGET_STARTTIME" ]]; then
                TARGET_OK=1
                return 0
            fi
        fi
        TARGET_PID=""; TARGET_STARTTIME=""
    fi
    detect_target
    if [[ -n "$TARGET_PID" ]]; then TARGET_OK=1; fi
    return 0
}

# ---- per-tick source snapshots ---------------------------------------------
declare -A SVM=()
declare -A SVM_OK=()
read_svm() {
    SVM=(); SVM_OK=()
    local k="" line="" key="" val=""
    if [[ "$SVM_MODE" == "combined" ]]; then
        [[ -r "$SVM_COMBINED" ]] || return 0
        while IFS= read -r line; do
            line="${line%%#*}"
            key=""; val=""
            if [[ "$line" =~ ^[[:space:]]*([A-Za-z0-9_]+)[[:space:]]*:?[[:space:]]+([0-9]+)[[:space:]]*$ ]]; then
                key="${BASH_REMATCH[1]}"; val="${BASH_REMATCH[2]}"
                SVM["$key"]="$val"; SVM_OK["$key"]=1
            fi
        done < "$SVM_COMBINED"
    elif [[ "$SVM_MODE" == "perkey" ]]; then
        for k in "${SVM_KEYS[@]}"; do
            if [[ -n "${SVM_PATH[$k]:-}" ]]; then
                read_int_file "${SVM_PATH[$k]}"
                if (( READ_OK == 1 )); then
                    SVM["$k"]="$READ_VAL"; SVM_OK["$k"]=1
                fi
            fi
        done
    fi
    return 0
}

VM_PGFAULT=""; VM_PGFAULT_OK=0
VM_PGMAJ=""; VM_PGMAJ_OK=0
read_vmstat() {
    VM_PGFAULT=""; VM_PGFAULT_OK=0; VM_PGMAJ=""; VM_PGMAJ_OK=0
    local key="" val="" extra=""
    [[ -r "$VMSTAT_FILE" ]] || return 0
    while read -r key val extra; do
        case "$key" in
            pgfault)    if [[ "$val" =~ ^[0-9]+$ ]]; then VM_PGFAULT="$val"; VM_PGFAULT_OK=1; fi ;;
            pgmajfault) if [[ "$val" =~ ^[0-9]+$ ]]; then VM_PGMAJ="$val"; VM_PGMAJ_OK=1; fi ;;
        esac
    done < "$VMSTAT_FILE"
    return 0
}

declare -A SM=()
SM_OK=0
STATUS_ANON_HUGE=""
STATUS_ANON_HUGE_OK=0
read_target_proc() {
    SM=(); SM_OK=0; STATUS_ANON_HUGE=""; STATUS_ANON_HUGE_OK=0
    local pid="$TARGET_PID"
    local base="$ROOT/proc/$pid"
    local line="" key="" val="" unit=""
    if [[ -r "$base/smaps_rollup" ]]; then
        while IFS= read -r line; do
            if [[ "$line" =~ ^([A-Za-z0-9_]+):[[:space:]]+([0-9]+)([[:space:]]+kB)?[[:space:]]*$ ]]; then
                SM["${BASH_REMATCH[1]}"]="${BASH_REMATCH[2]}"
            fi
        done < "$base/smaps_rollup"
        SM_OK=1
    elif [[ -r "$base/smaps" ]]; then
        while IFS= read -r line; do
            if [[ "$line" =~ ^([A-Za-z0-9_]+):[[:space:]]+([0-9]+)([[:space:]]+kB)?[[:space:]]*$ ]]; then
                key="${BASH_REMATCH[1]}"; val="${BASH_REMATCH[2]}"
                case "$key" in
                    Pss|Rss|Anonymous|AnonHugePages|ShmemPmdMapped)
                        SM["$key"]=$(( ${SM[$key]:-0} + val )) ;;
                esac
            fi
        done < "$base/smaps"
        SM_OK=1
    fi
    if [[ -r "$base/status" ]]; then
        while IFS= read -r line; do
            if [[ "$line" =~ ^AnonHugePages:[[:space:]]+([0-9]+) ]]; then
                STATUS_ANON_HUGE="${BASH_REMATCH[1]}"; STATUS_ANON_HUGE_OK=1
            fi
        done < "$base/status"
    fi
    return 0
}

CELL2=""
sm_cell() {
    if (( SM_OK == 1 )) && [[ -n "${SM[$1]:-}" ]]; then
        CELL2="${SM[$1]}"
    else
        CELL2="$UNAVAIL"
    fi
}

# ---- start line + header ----------------------------------------------------
printf '%s\n' "# evict-sampler start"
printf '%s\n' "$HEADER" >&3

# ---- main loop ----------------------------------------------------------------
update_now_ms
START_MS=$NOW_MS
NEXT_MS=$(( START_MS + INTERVAL_S * 1000 ))
FIRST_TICK=1

declare -a ROW=()
while true; do
    update_now_ms
    DT_MS=$(( NOW_MS - PREV_MS ))
    if (( FIRST_TICK == 1 )); then DT_MS=0; fi

    GTT_USED="$UNAVAIL"; GTT_USED_OK=0; GTT_USED_VAL=0
    VIS_USED="$UNAVAIL"; VIS_USED_OK=0; VIS_USED_VAL=0
    GTT_TOTAL="$UNAVAIL"; VIS_TOTAL="$UNAVAIL"
    VRAM_USED="$UNAVAIL"; VRAM_TOTAL="$UNAVAIL"
    GPU_BUSY="$UNAVAIL"
    if [[ -n "$CARD_DEV" ]]; then
        read_int_file "$CARD_DEV/mem_info_gtt_used"
        if (( READ_OK == 1 )); then GTT_USED="$READ_VAL"; GTT_USED_OK=1; GTT_USED_VAL="$READ_VAL"; fi
        read_int_file "$CARD_DEV/mem_info_vis_vram_used"
        if (( READ_OK == 0 )); then read_int_file "$CARD_DEV/mem_info_vis_used"; fi
        if (( READ_OK == 1 )); then VIS_USED="$READ_VAL"; VIS_USED_OK=1; VIS_USED_VAL="$READ_VAL"; fi
        read_int_file "$CARD_DEV/mem_info_gtt_total"
        if (( READ_OK == 1 )); then GTT_TOTAL="$READ_VAL"; fi
        read_int_file "$CARD_DEV/mem_info_vis_vram_total"
        if (( READ_OK == 0 )); then read_int_file "$CARD_DEV/mem_info_vis_total"; fi
        if (( READ_OK == 1 )); then VIS_TOTAL="$READ_VAL"; fi
        read_int_file "$CARD_DEV/mem_info_vram_used"
        if (( READ_OK == 1 )); then VRAM_USED="$READ_VAL"; fi
        read_int_file "$CARD_DEV/mem_info_vram_total"
        if (( READ_OK == 1 )); then VRAM_TOTAL="$READ_VAL"; fi
        read_int_file "$CARD_DEV/gpu_busy_percent"
        if (( READ_OK == 1 )); then GPU_BUSY="$READ_VAL"; fi
    fi

    read_svm
    read_vmstat
    ensure_target
    if (( TARGET_OK == 1 )); then
        read_target_proc
    else
        SM=(); SM_OK=0; STATUS_ANON_HUGE=""; STATUS_ANON_HUGE_OK=0
    fi

    printf -v TS '%(%Y-%m-%dT%H:%M:%S%z)T' "$EPOCHSECONDS"

    ROW[0]="$TS"
    ROW[1]="$GTT_USED"
    ROW[2]="$VIS_USED"
    ROW[3]="$GTT_TOTAL"
    ROW[4]="$VIS_TOTAL"
    compute_delta evict_count "${SVM_OK[evict_count]:-0}" "${SVM[evict_count]:-0}"; ROW[5]="$CELL"
    compute_delta restore_count "${SVM_OK[restore_count]:-0}" "${SVM[restore_count]:-0}"; ROW[6]="$CELL"
    compute_delta restore_pages "${SVM_OK[restore_pages]:-0}" "${SVM[restore_pages]:-0}"; ROW[7]="$CELL"
    compute_delta evict_pages "${SVM_OK[evict_pages]:-0}" "${SVM[evict_pages]:-0}"; ROW[8]="$CELL"
    compute_delta pgfault "$VM_PGFAULT_OK" "${VM_PGFAULT:-0}"; ROW[9]="$CELL"
    compute_delta pgmajfault "$VM_PGMAJ_OK" "${VM_PGMAJ:-0}"; ROW[10]="$CELL"
    ROW[11]="$GPU_BUSY"
    ROW[12]="$VRAM_USED"
    ROW[13]="$VRAM_TOTAL"
    sm_cell Pss; ROW[14]="$CELL2"
    compute_delta gtt_used "$GTT_USED_OK" "$GTT_USED_VAL"; ROW[15]="$CELL"
    compute_delta vis_used "$VIS_USED_OK" "$VIS_USED_VAL"; ROW[16]="$CELL"
    sm_cell Rss; ROW[17]="$CELL2"
    sm_cell Anonymous; ROW[18]="$CELL2"
    if (( STATUS_ANON_HUGE_OK == 1 )); then ROW[19]="$STATUS_ANON_HUGE"; else ROW[19]="$UNAVAIL"; fi
    compute_delta restore_calls "${SVM_OK[restore_calls]:-0}" "${SVM[restore_calls]:-0}"; ROW[20]="$CELL"
    compute_delta evict_calls "${SVM_OK[evict_calls]:-0}" "${SVM[evict_calls]:-0}"; ROW[21]="$CELL"
    sm_cell AnonHugePages; ROW[22]="$CELL2"
    sm_cell ShmemPmdMapped; ROW[23]="$CELL2"
    if [[ -n "${SVM_OK[svm_range_count]:-}" ]]; then ROW[24]="${SVM[svm_range_count]}"; else ROW[24]="$UNAVAIL"; fi
    compute_delta svm_restore_calls "${SVM_OK[svm_restore_calls]:-0}" "${SVM[svm_restore_calls]:-0}"; ROW[25]="$CELL"
    compute_delta svm_evict_calls "${SVM_OK[svm_evict_calls]:-0}" "${SVM[svm_evict_calls]:-0}"; ROW[26]="$CELL"
    ROW[27]="$GPU_BUSY"
    if [[ -n "${SVM_OK[svm_range_restore_work]:-}" ]]; then ROW[28]="${SVM[svm_range_restore_work]}"; else ROW[28]="$UNAVAIL"; fi
    if [[ -n "${SVM_OK[gem_userptr_count]:-}" ]]; then ROW[29]="${SVM[gem_userptr_count]}"; else ROW[29]="$UNAVAIL"; fi
    if [[ -n "${SVM_OK[gem_userptr_bytes]:-}" ]]; then ROW[30]="${SVM[gem_userptr_bytes]}"; else ROW[30]="$UNAVAIL"; fi
    compute_delta svm_range_restore_work "${SVM_OK[svm_range_restore_work]:-0}" "${SVM[svm_range_restore_work]:-0}"; ROW[31]="$CELL"

    PREV_MS=$NOW_MS
    FIRST_TICK=0

    _old_ifs="$IFS"; IFS=','
    printf '%s\n' "${ROW[*]}" >&3
    IFS="$_old_ifs"

    update_now_ms
    if (( NOW_MS - NEXT_MS >= INTERVAL_S * 1000 )); then
        NEXT_MS=$(( NOW_MS + INTERVAL_S * 1000 ))
    else
        _dur=$(( NEXT_MS - NOW_MS ))
        if (( _dur > 0 )); then
            printf -v _sleep_arg '%d.%03d' $(( _dur / 1000 )) $(( _dur % 1000 ))
            sleep "$_sleep_arg"
        fi
        NEXT_MS=$(( NEXT_MS + INTERVAL_S * 1000 ))
    fi
done

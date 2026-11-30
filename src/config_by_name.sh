#!/usr/bin/env bash
# cpu_dmc_config.ko 이름 모드 도우미. ALVIS를 실행하기 "전에" 모듈을 올려 두면
# 모듈이 이름이 NAME(기본 alvis)인 프로그램이 실행되는 순간 잡아서 CPU 4-7로 제한한다.
#
#   bash config_by_name.sh on     [--name NAME] [--module FILE]  # 적재 + 클럭 확인 (ALVIS 실행 전)
#   bash config_by_name.sh status [--name NAME]                  # 잡은 PID, 스레드별 CPU 범위, 클럭
#   bash config_by_name.sh off                                   # 해제 + 클럭 복원 확인
#   bash config_by_name.sh run    [--name NAME] [--module FILE] -- COMMAND [ARG ...]
#                                  # on → COMMAND 실행 → 끝나면 off (예: -- bash src/run.sh)
# PID는 입력하지 않는다.
set -Eeuo pipefail
export PATH="${PATH:-/usr/local/bin:/usr/bin:/bin}:/usr/local/sbin:/usr/sbin:/sbin"
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PARAMS=/sys/module/cpu_dmc_config/parameters
STATE="${XDG_RUNTIME_DIR:-/tmp}/cpu_dmc_config_by_name.before"

usage() { echo 'Usage: bash config_by_name.sh on|off|status|run [--name NAME] [--module FILE] [-- COMMAND ...]' >&2; exit 2; }
action="${1:-}"; (($#)) && shift
module="$HERE/cpu_dmc_config.ko"
name=alvis
while (($#)); do
  case "$1" in
    --name) name="$2"; shift 2 ;;
    --module) module="$2"; shift 2 ;;
    --) shift; break ;;
    *) usage ;;
  esac
done

readonly -a limits=(
  /sys/devices/system/cpu/cpufreq/policy4/scaling_min_freq
  /sys/devices/system/cpu/cpufreq/policy6/scaling_min_freq
  /sys/class/devfreq/dmc/min_freq
)
# 기기별 값 (같은 폴더의 cpu_dmc_clocks.h 와 같게 맞출 것)
readonly -a expected=(2304000 2304000 2400000000)
sudo_cmd=(); ((EUID == 0)) || sudo_cmd=(sudo)

current_limits() { local p; for p in "${limits[@]}"; do cat "$p"; done | paste -sd' '; }

# 스레드별 CPU 범위를 세어서 "4-7 x120" 처럼 출력
thread_affinity() {
  local t
  for t in /proc/"$1"/task/*/status; do
    awk '/^Cpus_allowed_list:/ {print $2}' "$t" 2>/dev/null
  done | sort | uniq -c | awk '{printf "%s x%s  ", $2, $1} END {print ""}'
}

# 수동 적재 버전 모듈인지 확인 (래퍼 버전 모듈에는 target_name 파라미터가 없음)
loaded_by_name() { [[ -r $PARAMS/target_name ]]; }

do_on() {
  [[ -f "$module" ]] || { echo "Build the module first: $module" >&2; exit 2; }
  for m in cpu_dmc_config cpu_dmc_freq; do
    [[ ! -d /sys/module/$m ]] || { echo "$m is already loaded; unload it first." >&2; exit 1; }
  done
  if pgrep -x -- "$name" >/dev/null; then
    echo "'$name' is already running (PID $(pgrep -x -- "$name" | paste -sd,)). Stop it, then load before starting it." >&2
    exit 1
  fi
  current_limits > "$STATE"
  "${sudo_cmd[@]}" insmod "$module" "target_name=$name"
  local i ok=0
  for ((i=0; i<60; i++)); do
    [[ "$(current_limits)" == "${expected[*]}" ]] && { ok=1; break; }
    sleep 0.05
  done
  if ((!ok)); then
    echo "Loaded, but min freq is $(current_limits), expected ${expected[*]}; unloading." >&2
    "${sudo_cmd[@]}" rmmod cpu_dmc_config || true
    exit 1
  fi
  echo "Loaded. min freq (policy4 policy6 dmc): $(current_limits)"
  echo "Now start '$name'; it is limited to CPUs 4-7 when it starts. Check with: bash config_by_name.sh status"
}

do_status() {
  local pids pid found
  if loaded_by_name; then
    found="$(cat $PARAMS/found_pid)"
    echo "module: loaded (target_name=$(cat $PARAMS/target_name), found_pid=$found)"
  elif [[ -d /sys/module/cpu_dmc_config ]]; then
    echo 'module: wrapper version loaded (run_with_config.sh)'
  else
    echo 'module: not loaded'
  fi
  echo "min freq (policy4 policy6 dmc): $(current_limits)"
  pids="$(pgrep -x -- "$name" || true)"
  [[ -n "$pids" ]] || { echo "process '$name': not running"; return 0; }
  for pid in $pids; do echo "process '$name' PID $pid threads: $(thread_affinity "$pid")"; done
}

do_off() {
  local pid before='' i
  [[ -d /sys/module/cpu_dmc_config ]] || { echo 'cpu_dmc_config is not loaded.'; return 0; }
  # 래퍼 버전(run_with_config.sh)이 올린 모듈은 그 스크립트가 직접 내리도록 건드리지 않음
  loaded_by_name || { echo 'Wrapper version was loaded by run_with_config.sh; not unloading.' >&2; return 1; }
  pid="$(cat $PARAMS/found_pid)"
  "${sudo_cmd[@]}" rmmod cpu_dmc_config
  if [[ -f "$STATE" ]]; then before="$(cat "$STATE")"; rm -f "$STATE"; fi
  # 주파수 갱신이 비동기라 잠시 기다림
  for ((i=0; i<60; i++)); do
    [[ -z "$before" || "$(current_limits)" == "$before" ]] && break
    sleep 0.05
  done
  echo "Unloaded. min freq: $(current_limits)"
  if [[ -n "$before" ]]; then
    if [[ "$(current_limits)" == "$before" ]]; then
      echo "  restored to pre-load values ($before)"
    else
      echo "  WARNING: pre-load values were $before" >&2
    fi
  fi
  if [[ "$pid" != 0 && -d /proc/$pid ]]; then echo "  PID $pid threads: $(thread_affinity "$pid")"; fi
}

case "$action" in
  on) do_on ;;
  status) do_status ;;
  off) do_off ;;
  run)
    (($#)) || usage
    do_on
    trap 'do_off' EXIT
    "$@"
    ;;
  *) usage ;;
esac

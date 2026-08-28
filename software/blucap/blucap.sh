#!/usr/bin/env bash
#
# blucap.sh -- one-command wrapper for running blucap from the source tree.
#
#   ./blucap.sh start [note]   start the engine (if needed) and begin recording
#   ./blucap.sh stop           stop the recording (engine stays up, ready to go again)
#   ./blucap.sh gui            open the GUI (starts the engine if needed)
#   ./blucap.sh status         one-shot status
#   ./blucap.sh watch          live status dashboard
#   ./blucap.sh logs           follow WARN+ events
#   ./blucap.sh sessions       list recorded sessions
#   ./blucap.sh verify [id]    verify a session (default: most recent)
#   ./blucap.sh doctor [--full] rig diagnostics
#   ./blucap.sh discover       regenerate the config from the cameras present now
#   ./blucap.sh shutdown       stop the recording AND the engine
#
# Everything the engine needs is set up automatically: socket directory, session
# root, and waiting for the control socket to actually appear before talking to
# it.
#
# Simulate mode (no cameras, runs anywhere):
#   BLUCAP_SIM=1 ./blucap.sh start
#
# Override the config:
#   BLUCAP_CFG=/etc/blucap/config.yaml ./blucap.sh start

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV="$ROOT/.venv/bin"

# --simulate swaps videotestsrc/x264enc in for v4l2src/NVENC with identical caps.
if [[ "${BLUCAP_SIM:-0}" == "1" ]]; then
    CFG="${BLUCAP_CFG:-$ROOT/examples/simulate.yaml}"
    ENGINE_FLAGS=(--simulate)
    MODE="simulate"
else
    # Prefer a config generated from the cameras actually present. /dev/videoN is
    # not stable -- a reboot that dropped four sensors renumbered the survivors
    # from video4/5 to video0/1 -- so a hardcoded bench config can silently point
    # at the wrong sensor or at nothing. Regenerate with: ./blucap.sh discover
    if [[ -z "${BLUCAP_CFG:-}" && -f "$ROOT/examples/hardware-live.yaml" ]]; then
        CFG="$ROOT/examples/hardware-live.yaml"
        LIVE_CFG=1
    else
        CFG="${BLUCAP_CFG:-$ROOT/examples/hardware-bench.yaml}"
        LIVE_CFG=0
    fi
    ENGINE_FLAGS=()
    MODE="hardware"
fi

# Running from the source tree as your own user, there is no 'blucap' group to
# own the sockets. After install.sh this is dropped and systemd owns the engine.
ENGINE_FLAGS+=(--socket-group "")

BLUCAP=("$VENV/blucap" --config "$CFG")

# Per-UID log path. A single shared /tmp/blucap-engine.log breaks the moment two
# different users run this: Linux's fs.protected_regular sysctl (=2 on Ubuntu)
# refuses to open a file for writing in a world-writable sticky directory when
# it is owned by another user -- and that refusal applies to root as well. The
# symptom was "sudo ./blucap.sh start" failing with "Permission denied" on a log
# owned by the normal user, then sitting through the full startup timeout.
ENGINE_LOG="${BLUCAP_ENGINE_LOG:-/tmp/blucap-engine-$(id -u).log}"

# How long to wait for the control socket after launching the engine. Six
# 1920x1536 pipelines take ~10 s to build and preroll on this hardware.
READY_TIMEOUT=45

c_red()  { printf '\033[31m%s\033[0m\n' "$*"; }
c_grn()  { printf '\033[32m%s\033[0m\n' "$*"; }
c_dim()  { printf '\033[2m%s\033[0m\n' "$*"; }
die()    { c_red "blucap.sh: $*" >&2; exit 1; }

# Refuse a pointless sudo. Capture is gated purely by membership of the 'video'
# group -- the camera nodes are 0660 root:video -- so if the invoking user
# already has that, root buys nothing and costs something real: every session
# file, socket and log lands owned by root, and the operator can no longer read
# or delete their own recordings without sudo for the rest of time.
#
# Root is still permitted when the invoking user genuinely lacks video access,
# which is the only case where it helps.
check_not_pointless_sudo() {
    [[ "${EUID:-$(id -u)}" -eq 0 ]] || return 0
    local invoker="${SUDO_USER:-}"
    [[ -n "$invoker" ]] || return 0            # a real root login, not sudo
    id -nG "$invoker" 2>/dev/null | tr ' ' '\n' | grep -qx video || {
        c_dim "note: running as root because $invoker is not in the 'video' group."
        c_dim "      Better: sudo usermod -aG video $invoker   (then log out and back in)"
        return 0
    }
    die "do not run this with sudo.

  $invoker is already in the 'video' group, which is the only privilege capture
  needs (/dev/video* are 0660 root:video). Running as root gains nothing and
  writes root-owned sessions, sockets and logs that $invoker cannot then read or
  delete.

  Run it as yourself:
      ./blucap.sh ${1:-start}

  For a real service install, use systemd instead:
      sudo ./install.sh && sudo systemctl start blucap-engine"
}

preflight() {
    [[ -x "$VENV/blucap" ]] || die "venv not found at $VENV
  create it with:
    python3 -m venv --system-site-packages $ROOT/.venv
    $ROOT/.venv/bin/pip install -e $ROOT"
    [[ -f "$CFG" ]] || die "config not found: $CFG"

    # Read the paths back out of the config so this script can never drift from
    # it -- the engine is the authority on where things live.
    eval "$("$VENV/python" - "$CFG" <<'PY'
import sys
from blucap.config import load_config
c = load_config(sys.argv[1])
print(f'SOCK_DIR={c.runtime.runtime_dir}')
print(f'CTRL_SOCK={c.runtime.control_socket}')
print(f'STORE={c.storage.root}')
PY
)"
    mkdir -p "$SOCK_DIR" "$STORE"

    # AF_UNIX addresses are capped at ~108 bytes; a long path fails at bind()
    # with a message that does not obviously point at path length.
    if (( ${#CTRL_SOCK} > 100 )); then
        die "control socket path is ${#CTRL_SOCK} chars, too long for AF_UNIX (~108 max):
  $CTRL_SOCK
  point runtime.control_socket at something under /tmp"
    fi
}

# Find the running engine for this config. Two details, both learned the hard
# way, and both with the same failure mode: the script concludes no engine is
# running and starts a SECOND one competing for the same six cameras.
#
#  1. Match the config BASENAME, not the full path. The engine may have been
#     launched with a relative path while this script resolves an absolute one.
#  2. Filter by EXCLUDING shells, not by allow-listing interpreters. The obvious
#     version -- accept comm matching python* -- is wrong, because the console
#     script renames the process and /proc/<pid>/comm reads "blucap-engine".
#     Shells must still be skipped: a shell that launched the engine carries the
#     same text on its own command line, and returning its pid would make
#     'shutdown' kill the wrapper while the engine kept running.
#  3. Skip processes that are exiting. A zombie, or one that vanishes between
#     pgrep and the /proc read, still matches the pattern; treating it as a live
#     engine made start_engine sit and "wait for its socket" until the timeout
#     while never launching anything.
engine_pid() {
    local pid comm state
    for pid in $(pgrep -f "blucap-engine .*$(basename "$CFG")" 2>/dev/null); do
        [[ "$pid" == "$$" ]] && continue
        comm="$(cat "/proc/$pid/comm" 2>/dev/null || true)"
        case "$comm" in
            bash|sh|dash|zsh|ksh|"") continue ;;
        esac
        # Field 3 of /proc/<pid>/stat is the state character; Z is a zombie and
        # X/x is dead. Neither can ever open a socket.
        state="$(awk '{print $3}' "/proc/$pid/stat" 2>/dev/null || true)"
        case "$state" in
            Z|X|x|"") continue ;;
        esac
        echo "$pid"
        return 0
    done
    return 1
}

# The socket is the authoritative readiness signal -- a process can exist while
# still building pipelines -- so both must hold.
engine_up() { [[ -S "$CTRL_SOCK" ]] && [[ -n "$(engine_pid)" ]]; }

start_engine() {
    if engine_up; then
        c_dim "engine already running (pid $(engine_pid))"
        return 0
    fi
    # An engine may be alive but not yet listening (still building pipelines).
    # Starting another would put two daemons on the same six cameras, so wait for
    # the existing one instead of racing it.
    local launched=0 existing
    existing="$(engine_pid || true)"
    if [[ -n "$existing" ]]; then
        c_dim "engine pid $existing is starting up; waiting for its socket ..."
    else
        _launch_engine; launched=1
    fi

    local waited=0
    while (( waited < READY_TIMEOUT )); do
        [[ -S "$CTRL_SOCK" ]] && { c_grn "engine ready (pid $(engine_pid || echo '?'))"; return 0; }

        if ! engine_pid >/dev/null 2>&1; then
            if (( launched == 0 )); then
                # We deferred to an engine that has since died. Stop waiting on a
                # ghost and start one ourselves, rather than timing out having
                # never launched anything.
                c_dim "  that engine exited without listening; starting a fresh one"
                _launch_engine; launched=1; waited=0; continue
            fi
            # Our own engine died during startup -- almost always preflight
            # rejecting the config. Its log already says exactly why, so surface
            # that now instead of counting silently to the full timeout.
            break
        fi

        sleep 1; waited=$((waited + 1))
        (( waited % 5 == 0 )) && c_dim "  waiting for engine ... ${waited}s"
    done

    if engine_pid >/dev/null 2>&1; then
        c_red "engine did not start listening within ${READY_TIMEOUT}s."
    else
        c_red "the engine exited during startup."
    fi
    if [[ -s "$ENGINE_LOG" ]]; then
        c_red "last lines of $ENGINE_LOG:"
        tail -20 "$ENGINE_LOG" >&2
    else
        c_red "no engine log at $ENGINE_LOG -- the engine was never launched, or could not write there."
        c_red "try running it in the foreground to see the error:"
        c_red "  $VENV/blucap-engine --config $CFG ${ENGINE_FLAGS[*]}"
    fi
    exit 1
}

_launch_engine() {
    # A socket left behind by a killed engine makes bind() fail with EADDRINUSE
    # even though nothing is listening.
    rm -f "$CTRL_SOCK" "${CTRL_SOCK%/*}/events.sock"
    echo "starting engine ($MODE) ..."
    if ! : >"$ENGINE_LOG" 2>/dev/null; then
        die "cannot write the engine log at $ENGINE_LOG
  If another user owns that file, Linux's fs.protected_regular sysctl blocks the
  write even for root. Remove it, or set BLUCAP_ENGINE_LOG to a path you own."
    fi
    nohup "$VENV/blucap-engine" --config "$CFG" "${ENGINE_FLAGS[@]}" >"$ENGINE_LOG" 2>&1 &
    disown
}

cmd="${1:-}"; shift || true
check_not_pointless_sudo "$cmd"
preflight

case "$cmd" in
  start)
    start_engine
    note="${*:-$(date -u +%Y-%m-%dT%H:%M:%SZ) $MODE run}"
    echo "starting recording ..."
    # Can legitimately take 30-60 s: every pipeline must reach PLAYING.
    "${BLUCAP[@]}" start --note "$note"
    echo
    c_dim "recording to $STORE"
    c_dim "stop with:  $0 stop"
    ;;

  stop)
    engine_up || die "engine is not running -- nothing to stop"
    "${BLUCAP[@]}" stop
    ;;

  shutdown)
    if engine_up; then
        "${BLUCAP[@]}" stop 2>/dev/null || true
        pid="$(engine_pid)"
        [[ -n "$pid" ]] && { kill -TERM "$pid"; while kill -0 "$pid" 2>/dev/null; do sleep 0.2; done; }
    fi
    c_grn "engine stopped"
    ;;

  gui)
    start_engine
    # Fall back to the seat's display when invoked from a context that has none
    # (a cron job, or a shell that lost DISPLAY).
    if [[ -z "${DISPLAY:-}" && -z "${WAYLAND_DISPLAY:-}" ]]; then
        for sock in /tmp/.X11-unix/X*; do
            [[ -e "$sock" ]] && { export DISPLAY=":${sock##*/X}"; break; }
        done
        [[ -n "${DISPLAY:-}" ]] || die "no display found. Over SSH use 'ssh -X', or set DISPLAY."
        c_dim "using DISPLAY=$DISPLAY"
    fi
    exec "$VENV/blucap-gui" --config "$CFG"
    ;;

  discover)
    exec "$VENV/python" "$ROOT/tools/discover_cameras.py" "$@"
    ;;

  status)   exec "${BLUCAP[@]}" status "$@" ;;
  watch)    exec "${BLUCAP[@]}" status --watch ;;
  logs)     exec "${BLUCAP[@]}" logs --follow --severity "${1:-WARN}" ;;
  sessions) exec "${BLUCAP[@]}" sessions ;;
  doctor)   exec "${BLUCAP[@]}" doctor "$@" ;;

  verify)
    id="${1:-}"
    if [[ -z "$id" ]]; then
        id="$(ls -1 "$STORE" 2>/dev/null | sort | tail -1)"
        [[ -n "$id" ]] || die "no sessions found in $STORE"
        c_dim "verifying most recent: $id"
    fi
    exec "${BLUCAP[@]}" verify "$id"
    ;;

  ""|-h|--help|help)
    # Print the usage block: every leading-# line after the shebang, stopping at
    # the first blank non-comment line so the code below never leaks into help.
    awk 'NR>1 && /^#/ {sub(/^# ?/,""); print; next} NR>1 {exit}' "${BASH_SOURCE[0]}"
    echo
    echo "current mode : $MODE"
    echo "config       : $CFG"
    echo "sessions     : $STORE"
    engine_up && c_grn "engine       : running (pid $(engine_pid))" \
              || c_dim "engine       : not running"
    ;;

  *) die "unknown command '$cmd' -- run '$0 help'" ;;
esac

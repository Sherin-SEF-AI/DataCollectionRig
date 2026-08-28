#!/usr/bin/env bash
#
# blucap installer -- NVIDIA Jetson AGX Orin / JetPack 7.2 (L4T R39.2.0)
#
# Installs the recording engine as a systemd service with a dedicated system
# account, stable camera symlinks and a default configuration.
#
# IDEMPOTENT: safe to run repeatedly. Re-running upgrades the code and refreshes
# the packaging files, and NEVER overwrites /etc/blucap/config.yaml or touches
# recorded sessions under /data.
#
# DOES NOT START THE SERVICE. It is enabled but left stopped, because the
# camera position mapping ships UNVERIFIED (see docs/device-mapping.md) and
# recording against a wrong map produces data that is worse than no data. The
# operator starts it after `blucap doctor` passes.
#
# Usage:
#     sudo ./install.sh
#
set -euo pipefail

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
readonly REPO_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
readonly PKG_DIR="${REPO_DIR}/packaging"
readonly DOCS_SRC="${REPO_DIR}/docs"

readonly SERVICE_USER="blucap"
readonly SERVICE_GROUP="blucap"
readonly VIDEO_GROUP="video"

readonly PREFIX="/opt/blucap"
readonly VENV_DIR="${PREFIX}"
readonly VENV_BIN="${VENV_DIR}/bin"
readonly DOCS_DIR="${PREFIX}/docs"

readonly CONFIG_DIR="/etc/blucap"
readonly CONFIG_FILE="${CONFIG_DIR}/config.yaml"

readonly DATA_ROOT="/data"
readonly SESSION_ROOT="${DATA_ROOT}/sessions"
readonly LOG_DIR="/var/log/blucap"
readonly STATE_DIR="/var/lib/blucap"

readonly UNIT_NAME="blucap-engine.service"
readonly UNIT_DEST="/etc/systemd/system/${UNIT_NAME}"
readonly UDEV_DEST="/etc/udev/rules.d/99-blucap-cameras.rules"
readonly TMPFILES_DEST="/etc/tmpfiles.d/blucap.conf"
readonly LOGROTATE_DEST="/etc/logrotate.d/blucap"

readonly BIN_LINK_DIR="/usr/local/bin"
readonly ENTRY_POINTS=(blucap blucap-engine blucap-gui)

# Camera device paths the engine will actually open.
#
# DELIBERATELY NOT A HARDCODED LIST. It is read from the live
# /etc/blucap/config.yaml at verification time, because docs/device-mapping.md
# §6.5 instructs the operator to RENAME these symlinks in both config.yaml and
# 99-blucap-cameras.rules once the physical positions have been confirmed. A
# third hardcoded copy of the names here would go stale the moment that
# procedure is followed, and a later re-run of this installer would then report
# "only 2/6 camera symlinks appeared" on a unit whose mapping had just been
# verified correctly -- an alarming and completely false failure, pointing the
# operator at a hardware fault that does not exist.
EXPECTED_SYMLINKS=()

# Actions taken, printed as a summary at the end.
ACTIONS=()
WARNINGS=()

# ---------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------
if [[ -t 1 ]]; then
  readonly C_RESET=$'\033[0m'
  readonly C_BOLD=$'\033[1m'
  readonly C_RED=$'\033[31m'
  readonly C_GREEN=$'\033[32m'
  readonly C_YELLOW=$'\033[33m'
  readonly C_BLUE=$'\033[34m'
else
  readonly C_RESET='' C_BOLD='' C_RED='' C_GREEN='' C_YELLOW='' C_BLUE=''
fi

step()  { printf '%s==>%s %s\n' "${C_BLUE}${C_BOLD}" "${C_RESET}" "$*"; }
info()  { printf '    %s\n' "$*"; }
ok()    { printf '    %s+%s %s\n' "${C_GREEN}" "${C_RESET}" "$*"; ACTIONS+=("$*"); }
skip()  { printf '    %s=%s %s\n' "${C_BLUE}" "${C_RESET}" "$*"; ACTIONS+=("$*"); }
warn()  { printf '    %s!%s %s\n' "${C_YELLOW}${C_BOLD}" "${C_RESET}" "$*" >&2; WARNINGS+=("$*"); }
die()   { printf '\n%sERROR:%s %s\n\n' "${C_RED}${C_BOLD}" "${C_RESET}" "$*" >&2; exit 1; }

# ---------------------------------------------------------------------------
# Pre-flight
# ---------------------------------------------------------------------------
require_root() {
  if [[ ${EUID} -ne 0 ]]; then
    printf '\n%sERROR: install.sh must be run as root.%s\n\n' "${C_RED}${C_BOLD}" "${C_RESET}" >&2
    cat >&2 <<EOF
It needs root to:
  - create the '${SERVICE_USER}' system user and group
  - write to ${PREFIX}, ${CONFIG_DIR}, /etc/systemd/system and /etc/udev/rules.d
  - create ${SESSION_ROOT} and ${LOG_DIR}

Re-run it as:

    sudo ${BASH_SOURCE[0]}

EOF
    exit 1
  fi
}

require_sources() {
  local missing=()
  local required=(
    "${PKG_DIR}/blucap-engine.service"
    "${PKG_DIR}/99-blucap-cameras.rules"
    "${PKG_DIR}/blucap-tmpfiles.conf"
    "${PKG_DIR}/blucap.logrotate"
    "${PKG_DIR}/config.yaml"
    "${REPO_DIR}/pyproject.toml"
  )
  local path
  for path in "${required[@]}"; do
    [[ -f "${path}" ]] || missing+=("${path}")
  done
  if ((${#missing[@]})); then
    die "missing required file(s) -- is this the blucap repo root?
$(printf '  %s\n' "${missing[@]}")"
  fi
}

require_tools() {
  local missing=()
  local tool
  # useradd/groupadd/usermod live in /usr/sbin and are NOT on a non-root PATH.
  # They are checked here, while we already know we are root (require_root runs
  # first), because `set -e` would otherwise abort create_account with bare
  # "command not found" and no remedy, halfway through an install.
  for tool in python3 systemctl udevadm systemd-tmpfiles install getent \
              useradd groupadd usermod df readlink; do
    command -v "${tool}" >/dev/null 2>&1 || missing+=("${tool}")
  done
  if ((${#missing[@]})); then
    die "required command(s) not found: ${missing[*]}"
  fi

  # venv is a separate Debian package (python3-venv) and its absence is the
  # single most common install failure on a stock image. Detect it here with a
  # clear remedy rather than letting `python3 -m venv` fail cryptically.
  if ! python3 -c 'import venv' >/dev/null 2>&1; then
    die "python3 venv module not available. Install it with:
    sudo apt-get install -y python3-venv"
  fi

  local pyver
  pyver="$(python3 -c 'import sys; print("%d.%d" % sys.version_info[:2])')"
  info "system python3 is ${pyver} ($(command -v python3))"
  if ! python3 -c 'import sys; sys.exit(0 if sys.version_info >= (3, 12) else 1)'; then
    die "blucap requires Python >= 3.12, found ${pyver}"
  fi
}

# ---------------------------------------------------------------------------
# 1. Service account
# ---------------------------------------------------------------------------
create_account() {
  step "Service account"

  if getent group "${SERVICE_GROUP}" >/dev/null; then
    skip "group '${SERVICE_GROUP}' already exists"
  else
    groupadd --system "${SERVICE_GROUP}"
    ok "created system group '${SERVICE_GROUP}'"
  fi

  if getent passwd "${SERVICE_USER}" >/dev/null; then
    skip "user '${SERVICE_USER}' already exists"
  else
    # --system            : no ageing, uid from the system range
    # --no-create-home    : the engine keeps no per-user state; HOME is pointed
    #                       at ${STATE_DIR} by the unit file so that GStreamer's
    #                       plugin registry cache has somewhere to live.
    # --shell /usr/sbin/nologin : the account exists to own files and run one
    #                       service. It must not be a login path.
    useradd --system \
            --gid "${SERVICE_GROUP}" \
            --no-create-home \
            --home-dir "${STATE_DIR}" \
            --shell /usr/sbin/nologin \
            --comment "blucap recording engine" \
            "${SERVICE_USER}"
    ok "created system user '${SERVICE_USER}' (nologin, no home)"
  fi

  if ! getent group "${VIDEO_GROUP}" >/dev/null; then
    die "group '${VIDEO_GROUP}' does not exist -- cannot grant camera access.
This is unexpected on JetPack; investigate before continuing."
  fi

  # Membership of 'video' is the ONLY privilege the engine needs: the camera
  # nodes are 0660 root:video. Without it every camera open returns EACCES.
  if id -nG "${SERVICE_USER}" | tr ' ' '\n' | grep -qx "${VIDEO_GROUP}"; then
    skip "user '${SERVICE_USER}' already in group '${VIDEO_GROUP}'"
  else
    usermod --append --groups "${VIDEO_GROUP}" "${SERVICE_USER}"
    ok "added '${SERVICE_USER}' to group '${VIDEO_GROUP}' (camera access)"
  fi
}

# ---------------------------------------------------------------------------
# 2. Directories
# ---------------------------------------------------------------------------
ensure_dir() {
  # ensure_dir <path> <mode> <owner:group> <description>
  local path="$1" mode="$2" owner="$3" desc="$4"
  if [[ -d "${path}" ]]; then
    chmod "${mode}" "${path}"
    chown "${owner}" "${path}"
    skip "${desc} ${path} exists (ownership/mode reasserted: ${owner} ${mode})"
  else
    install -d -m "${mode}" -o "${owner%:*}" -g "${owner#*:}" "${path}"
    ok "created ${desc} ${path} (${owner} ${mode})"
  fi
}

create_directories() {
  step "Directories"

  # /data itself stays root-owned and world-traversable: it is a mount point in
  # many fleet configurations and must not be owned by a service account.
  ensure_dir "${DATA_ROOT}"    0755 "root:root"                        "storage root"
  ensure_dir "${SESSION_ROOT}" 0750 "${SERVICE_USER}:${SERVICE_GROUP}" "session storage"
  ensure_dir "${LOG_DIR}"      0750 "${SERVICE_USER}:${SERVICE_GROUP}" "log directory"
  ensure_dir "${STATE_DIR}"    0750 "${SERVICE_USER}:${SERVICE_GROUP}" "state directory"
  ensure_dir "${CONFIG_DIR}"   0755 "root:root"                        "config directory"

  # Report the headroom now: min_free_gb in the default config is 50 GiB, and an
  # operator who sees the number here is not surprised by a refusal later.
  local avail
  avail="$(df -BG --output=avail "${DATA_ROOT}" 2>/dev/null | tail -1 | tr -d ' G' || echo '')"
  if [[ -n "${avail}" ]]; then
    # Six cameras at 25 Mbit/s = 18.76 MB/s = ~67.5 GB/hour. Converting GiB to
    # decimal GB (x1.0737) and dividing by 67.5 GB/h then x60 min/h collapses
    # to almost exactly x0.954, i.e. one GiB free is a little under one minute.
    info "free space on ${DATA_ROOT}: ${avail} GiB (~$((avail * 954 / 1000)) min of 6-camera capture at 25 Mbit/s)"
    if ((avail < 50)); then
      warn "only ${avail} GiB free on ${DATA_ROOT}; the engine refuses to start a session below storage.min_free_gb (50 GiB by default)"
    fi
  fi
}

# ---------------------------------------------------------------------------
# 3. Python virtualenv + package
# ---------------------------------------------------------------------------
install_package() {
  step "Python environment (${VENV_DIR})"

  # --system-site-packages IS REQUIRED. Do not remove it.
  #
  # The engine imports PyGObject (`import gi`) and, through it, the GStreamer
  # 1.0 GObject-introspection typelibs -- including NVIDIA's nvvidconv,
  # nvv4l2h265enc and the rest of the Tegra multimedia stack. Those are SYSTEM
  # packages installed by JetPack (python3-gi, gir1.2-gst-plugins-base-1.0,
  # nvidia-l4t-gstreamer). They are NOT on PyPI:
  #   * `pip install PyGObject` builds a fresh binding against whatever
  #     GStreamer headers it finds and does NOT include the NVIDIA typelibs, so
  #     `Gst.ElementFactory.make("nvv4l2h265enc")` returns None and every
  #     pipeline fails to build;
  #   * the NVIDIA elements are closed-source binaries shipped only in the L4T
  #     debs.
  # An isolated venv therefore cannot see the encoder at all, and the failure
  # appears at pipeline-build time as a missing element rather than as an
  # import error -- i.e. late and confusingly.
  #
  # pydantic and PyYAML still come from pip into this venv, so the application's
  # own dependencies remain pinned and isolated from the system Python.
  if [[ -x "${VENV_BIN}/python" ]]; then
    skip "virtualenv already present at ${VENV_DIR}"
  else
    python3 -m venv --system-site-packages "${VENV_DIR}"
    ok "created virtualenv ${VENV_DIR} (--system-site-packages: PyGObject and the NVIDIA GStreamer typelibs are system packages)"
  fi

  # Confirm the venv really can see the system GStreamer bindings. This is the
  # check that catches a venv accidentally rebuilt without
  # --system-site-packages, which is otherwise invisible until a recording is
  # attempted.
  if "${VENV_BIN}/python" - <<'PY' >/dev/null 2>&1; then
import gi
gi.require_version("Gst", "1.0")
from gi.repository import Gst
Gst.init(None)
raise SystemExit(0 if Gst.ElementFactory.find("nvv4l2h265enc") else 1)
PY
    ok "venv can import PyGObject and sees the NVIDIA h265 encoder"
  else
    warn "venv cannot see PyGObject and/or the nvv4l2h265enc element.
      Recording will fail to build its pipelines. Check that these system
      packages are installed, then re-run this script:
          sudo apt-get install -y python3-gi gir1.2-gst-plugins-base-1.0
      and confirm the venv was created with --system-site-packages."
  fi

  # NETWORK: the two pip calls below reach PyPI for pydantic, PyYAML and the
  # build backend. On an air-gapped unit, pre-populate a local wheelhouse and
  # export PIP_FIND_LINKS=/path/to/wheels PIP_NO_INDEX=1 before running this
  # script; both calls honour those environment variables.
  #
  # Upgrade pip quietly; an ancient pip cannot resolve modern wheels.
  if ! "${VENV_BIN}/python" -m pip install --quiet --upgrade pip setuptools wheel; then
    die "could not update the pip toolchain in ${VENV_DIR}.
If this unit has no network access, see the wheelhouse note in install.sh."
  fi
  info "pip toolchain up to date"

  # Install the repo. Not editable: /opt must be a self-contained artefact that
  # does not break if the source checkout is moved or deleted.
  if ! "${VENV_BIN}/python" -m pip install --quiet --upgrade "${REPO_DIR}"; then
    die "pip failed to install blucap from ${REPO_DIR}. See the output above."
  fi
  ok "installed blucap from ${REPO_DIR} into ${VENV_DIR}"

  local installed
  installed="$("${VENV_BIN}/python" -c 'import blucap; print(blucap.__version__)' 2>/dev/null || echo 'unknown')"
  info "blucap version ${installed}"
}

# ---------------------------------------------------------------------------
# 4. /usr/local/bin symlinks
# ---------------------------------------------------------------------------
# Module each console script dispatches to, from [project.scripts] in
# pyproject.toml. Kept here so the wrapper can be checked for more than its own
# existence -- see entry_point_module() below.
entry_point_module() {
  case "$1" in
    blucap)        printf 'blucap.cli.main' ;;
    blucap-engine) printf 'blucap.engine.__main__' ;;
    blucap-gui)    printf 'blucap.gui.main' ;;
    *)             printf '' ;;
  esac
}

# Remove a /usr/local/bin link we created on a previous run but are declining to
# create now. Without this, an upgrade that drops an entry point leaves a link
# to a wrapper that ModuleNotFoundErrors -- the exact "looks installed, is not"
# trap this section exists to prevent. Only OUR links are touched: a symlink
# that does not point into the venv belongs to someone else.
remove_stale_link() {
  local link="$1" reason="$2" resolved
  [[ -L "${link}" ]] || return 0
  resolved="$(readlink -f "${link}" 2>/dev/null || printf '')"
  case "${resolved}" in
    "${VENV_BIN}"/*) rm -f "${link}"; ok "removed stale ${link} (${reason})" ;;
    *)               warn "${link} is a symlink to ${resolved:-<unresolvable>}, not into ${VENV_BIN}; left alone" ;;
  esac
}

install_symlinks() {
  step "Command-line entry points"

  install -d -m 0755 "${BIN_LINK_DIR}"

  local name target link module
  for name in "${ENTRY_POINTS[@]}"; do
    target="${VENV_BIN}/${name}"
    link="${BIN_LINK_DIR}/${name}"

    if [[ ! -x "${target}" ]]; then
      warn "${target} was not created by pip; check the install output above"
      remove_stale_link "${link}" "${target} no longer exists"
      continue
    fi

    # EXISTENCE OF THE WRAPPER PROVES NOTHING. pip generates a console script
    # for every [project.scripts] entry unconditionally -- it never checks that
    # the target module exists, and extras do not gate script generation. So an
    # entry point whose module is absent (blucap-gui on a headless unit with no
    # PySide6, or a subpackage that did not ship) yields a perfectly executable
    # wrapper that dies with ModuleNotFoundError the first time an operator runs
    # it. Import the module instead, which is the thing that actually has to
    # work.
    module="$(entry_point_module "${name}")"
    if [[ -n "${module}" ]] && ! "${VENV_BIN}/python" -c "
import importlib.util, sys
try:
    sys.exit(0 if importlib.util.find_spec('${module}') else 1)
except ImportError:
    sys.exit(1)
" >/dev/null 2>&1; then
      if [[ "${name}" == "blucap-gui" ]]; then
        info "${name} wrapper exists but ${module} is not importable (PySide6 'gui' extra absent) -- expected on a headless unit; not linked"
      else
        warn "${name} wrapper exists but ${module} is NOT importable.
      ${link} would fail with ModuleNotFoundError. Not linking it.
      Check the pip output above and re-run this script."
      fi
      remove_stale_link "${link}" "${module} is not importable"
      continue
    fi

    # ln -sfn replaces an existing symlink atomically. Refuse to clobber a real
    # file, which would be someone else's binary.
    if [[ -e "${link}" && ! -L "${link}" ]]; then
      warn "${link} exists and is NOT a symlink; leaving it alone. Remove it by hand if it should point at ${target}"
      continue
    fi
    ln -sfn "${target}" "${link}"
    ok "linked ${link} -> ${target}"
  done
}

# ---------------------------------------------------------------------------
# 5. Configuration (never clobbered)
# ---------------------------------------------------------------------------
install_config() {
  step "Configuration"

  # Always refresh the reference copy so an operator can diff their live config
  # against the current defaults after an upgrade.
  install -m 0644 -o root -g root "${PKG_DIR}/config.yaml" "${CONFIG_DIR}/config.yaml.default"
  info "reference defaults written to ${CONFIG_DIR}/config.yaml.default"

  if [[ -e "${CONFIG_FILE}" ]]; then
    printf '    %sNOTICE:%s %s already exists and was NOT modified.\n' \
      "${C_YELLOW}${C_BOLD}" "${C_RESET}" "${CONFIG_FILE}"
    info "A live configuration is never overwritten -- it holds this vehicle's"
    info "verified camera mapping, which the shipped defaults do not."
    info "To review what changed in this release:"
    info "    diff -u ${CONFIG_FILE} ${CONFIG_DIR}/config.yaml.default"
    ACTIONS+=("left existing ${CONFIG_FILE} untouched")
  else
    # 0640 root:blucap -- the engine reads it, nobody else needs to.
    install -m 0640 -o root -g "${SERVICE_GROUP}" "${PKG_DIR}/config.yaml" "${CONFIG_FILE}"
    ok "installed default ${CONFIG_FILE} (0640 root:${SERVICE_GROUP})"
    warn "the camera POSITION MAPPING in ${CONFIG_FILE} is UNVERIFIED.
      Confirm it with the procedure in ${DOCS_DIR}/device-mapping.md
      BEFORE the first real collection."
  fi

  # Validate whatever is now live. A config that fails validation makes the
  # service fail at start, so catching it here saves a confusing journal hunt.
  local check_err
  check_err="$(mktemp)"
  local summary
  if summary="$("${VENV_BIN}/python" -c "
import sys
from blucap.config import load_config, ConfigError
try:
    cfg = load_config('${CONFIG_FILE}')
except ConfigError as exc:
    print(exc, file=sys.stderr)
    sys.exit(1)
print(f'{len(cfg.cameras)} cameras, {len(cfg.enabled_cameras)} enabled, '
      f'{cfg.estimated_bytes_per_second() * 3600 / 1e9:.1f} GB/hour')
" 2>"${check_err}")"; then
    info "config validates: ${summary}"
    ok "validated ${CONFIG_FILE}"
  else
    warn "${CONFIG_FILE} FAILED validation:
$(sed 's/^/      /' "${check_err}" 2>/dev/null)
      The service will not start until this is fixed."
  fi
  rm -f "${check_err}"
}

# ---------------------------------------------------------------------------
# 6. Documentation
# ---------------------------------------------------------------------------
install_docs() {
  step "Documentation"

  install -d -m 0755 "${DOCS_DIR}"
  if [[ -d "${DOCS_SRC}" ]]; then
    local doc count=0
    for doc in "${DOCS_SRC}"/*.md; do
      [[ -f "${doc}" ]] || continue
      install -m 0644 "${doc}" "${DOCS_DIR}/$(basename "${doc}")"
      count=$((count + 1))
    done
    if ((count > 0)); then
      ok "installed ${count} document(s) into ${DOCS_DIR}"
    else
      warn "no .md files found in ${DOCS_SRC}"
    fi
  else
    warn "${DOCS_SRC} not found; device-mapping.md will not be available on this unit"
  fi
}

# ---------------------------------------------------------------------------
# 7. udev rules
# ---------------------------------------------------------------------------
install_udev_rules() {
  step "udev rules (stable camera symlinks)"

  install -m 0644 -o root -g root "${PKG_DIR}/99-blucap-cameras.rules" "${UDEV_DEST}"
  ok "installed ${UDEV_DEST}"

  # Syntax-check before asking udev to load them. `udevadm verify` exists on
  # systemd >= 254; older releases simply skip this.
  if udevadm verify --help >/dev/null 2>&1; then
    if udevadm verify "${UDEV_DEST}" >/dev/null 2>&1; then
      info "rules file parses cleanly"
    else
      warn "udevadm verify reported problems in ${UDEV_DEST}:
$(udevadm verify "${UDEV_DEST}" 2>&1 | sed 's/^/      /')"
    fi
  else
    info "udevadm verify not available on this systemd; skipping syntax check"
  fi

  udevadm control --reload-rules
  ok "reloaded udev rules"

  # Restrict the trigger to video4linux: a bare `udevadm trigger` re-processes
  # every device on the system, which on a Jetson can bounce unrelated hardware.
  udevadm trigger --subsystem-match=video4linux --action=change
  udevadm settle --timeout=10 || true
  ok "triggered video4linux devices"
}

# Populate EXPECTED_SYMLINKS from the enabled cameras in the live config, and
# cross-check those names against the SYMLINK+= values in the installed udev
# rules. The two files are edited by hand together during position verification,
# and an edit applied to only one of them is the single most likely way to end
# up with a working-looking install that cannot open a camera.
load_expected_symlinks() {
  local raw
  if ! raw="$("${VENV_BIN}/python" -c "
from blucap.config import load_config
for cam in load_config('${CONFIG_FILE}').enabled_cameras:
    print(cam.device)
" 2>/dev/null)"; then
    warn "could not read the camera list from ${CONFIG_FILE}; skipping symlink verification.
      Fix the configuration (see the validation error above) and re-run this script."
    return 1
  fi
  if [[ -z "${raw}" ]]; then
    warn "${CONFIG_FILE} has no enabled cameras; skipping symlink verification"
    return 1
  fi
  mapfile -t EXPECTED_SYMLINKS <<<"${raw}"
  return 0
}

check_rules_match_config() {
  # Names the installed rules file will create, as absolute device paths.
  local rule_links=()
  mapfile -t rule_links < <(
    grep -oE 'SYMLINK\+="[^"]+"' "${UDEV_DEST}" 2>/dev/null \
      | sed -e 's/^SYMLINK+="//' -e 's/"$//' -e 's|^|/dev/|' | sort -u
  )

  local link
  local config_only=() rules_only=()
  for link in "${EXPECTED_SYMLINKS[@]}"; do
    printf '%s\n' "${rule_links[@]}" | grep -qxF "${link}" || config_only+=("${link}")
  done
  for link in "${rule_links[@]}"; do
    printf '%s\n' "${EXPECTED_SYMLINKS[@]}" | grep -qxF "${link}" || rules_only+=("${link}")
  done

  if ((${#config_only[@]} == 0 && ${#rules_only[@]} == 0)); then
    info "config.yaml and ${UDEV_DEST} name the same ${#EXPECTED_SYMLINKS[@]} devices"
    return 0
  fi

  local message="${CONFIG_FILE} and ${UDEV_DEST} DISAGREE about camera device names."
  if ((${#config_only[@]})); then
    message+="
      Requested by config.yaml but created by no udev rule:
$(printf '        %s\n' "${config_only[@]}")"
  fi
  if ((${#rules_only[@]})); then
    message+="
      Created by a udev rule but not referenced by config.yaml:
$(printf '        %s\n' "${rules_only[@]}")"
  fi
  warn "${message}
      Every device in config.yaml must be produced by a rule or the engine
      fails preflight on it. Edit BOTH files (see ${DOCS_DIR}/device-mapping.md)
      and re-run this script."
}

verify_symlinks() {
  step "Camera symlink verification"

  load_expected_symlinks || return 0
  check_rules_match_config

  local found=0 missing=()
  local link target
  for link in "${EXPECTED_SYMLINKS[@]}"; do
    if [[ -e "${link}" ]]; then
      target="$(readlink -f "${link}" 2>/dev/null || echo '?')"
      info "$(printf '%-24s -> %s' "${link}" "${target}")"
      found=$((found + 1))
    else
      missing+=("${link}")
    fi
  done

  if ((found == ${#EXPECTED_SYMLINKS[@]})); then
    ok "all ${found}/${#EXPECTED_SYMLINKS[@]} camera symlinks present"
    warn "PRESENT does not mean CORRECT. Which physical camera sits behind each
      symlink is UNVERIFIED. Confirm it before collecting:
          ${DOCS_DIR}/device-mapping.md"
  else
    # Deliberately a WARNING and not a failure: everything else installed
    # correctly, and the operator can fix the mapping and re-trigger udev
    # without re-running the whole installer.
    warn "only ${found}/${#EXPECTED_SYMLINKS[@]} camera symlinks appeared. MISSING:
$(printf '        %s\n' "${missing[@]}")
      The engine will fail preflight for each missing camera.

      This usually means one of:
        * a camera is not powered, or its GMSL link has not trained;
        * the ATTR{name} values on this rig differ from those in
          ${UDEV_DEST} (a different harness build or I2C addressing);
        * the isx031_camera kernel module did not load.

      Diagnose with:
          v4l2-ctl --list-devices
          for d in /dev/video*; do echo -n \"\$d \"; \\
            udevadm info -a -n \"\$d\" | grep -m1 'ATTR{name}'; done
          lsmod | grep isx031

      Then follow: ${DOCS_DIR}/device-mapping.md"
  fi
}

# ---------------------------------------------------------------------------
# 8. tmpfiles + logrotate
# ---------------------------------------------------------------------------
install_tmpfiles() {
  step "tmpfiles.d"
  install -m 0644 -o root -g root "${PKG_DIR}/blucap-tmpfiles.conf" "${TMPFILES_DEST}"
  ok "installed ${TMPFILES_DEST}"

  # --create is idempotent and will not modify an existing directory's contents.
  if systemd-tmpfiles --create "${TMPFILES_DEST}"; then
    ok "applied tmpfiles (created /run/blucap and ${LOG_DIR} as needed)"
  else
    warn "systemd-tmpfiles --create reported an error for ${TMPFILES_DEST}"
  fi
}

install_logrotate() {
  step "logrotate"
  install -m 0644 -o root -g root "${PKG_DIR}/blucap.logrotate" "${LOGROTATE_DEST}"
  ok "installed ${LOGROTATE_DEST}"

  if command -v logrotate >/dev/null 2>&1; then
    if logrotate --debug "${LOGROTATE_DEST}" >/dev/null 2>&1; then
      info "logrotate config parses cleanly"
    else
      warn "logrotate rejected ${LOGROTATE_DEST}:
$(logrotate --debug "${LOGROTATE_DEST}" 2>&1 | sed 's/^/      /' | head -20)"
    fi
  else
    info "logrotate not installed; ${LOGROTATE_DEST} will take effect if it is added later"
  fi
}

# ---------------------------------------------------------------------------
# 9. systemd unit
# ---------------------------------------------------------------------------
install_service() {
  step "systemd unit"

  install -m 0644 -o root -g root "${PKG_DIR}/blucap-engine.service" "${UNIT_DEST}"
  ok "installed ${UNIT_DEST}"

  systemctl daemon-reload
  ok "systemctl daemon-reload"

  # systemd-analyze verify exits non-zero merely because it also checks that
  # ExecStart is executable and reports on unrelated units already on the
  # system. Surface its output without treating it as fatal.
  if command -v systemd-analyze >/dev/null 2>&1; then
    local verify_out
    verify_out="$(systemd-analyze verify "${UNIT_DEST}" 2>&1 | grep -F 'blucap-engine' || true)"
    if [[ -n "${verify_out}" ]]; then
      info "systemd-analyze verify notes:"
      printf '      %s\n' "${verify_out}"
    else
      info "systemd-analyze verify: no complaints about ${UNIT_NAME}"
    fi
  fi

  # ENABLE but do NOT START. The operator starts it once doctor passes and the
  # camera mapping has been verified.
  systemctl enable "${UNIT_NAME}" >/dev/null 2>&1
  ok "enabled ${UNIT_NAME} (starts on boot)"

  if systemctl is-active --quiet "${UNIT_NAME}"; then
    warn "${UNIT_NAME} is currently RUNNING an older build.
      It was NOT restarted, so the running engine still has the old code and
      any in-progress recording is intact. Restart it when convenient:
          sudo systemctl restart ${UNIT_NAME}"
  else
    info "${UNIT_NAME} is enabled but stopped -- this is intentional"
  fi
}

# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
print_summary() {
  printf '\n%s========================================================================%s\n' "${C_BOLD}" "${C_RESET}"
  printf '%s blucap installation summary%s\n' "${C_BOLD}" "${C_RESET}"
  printf '%s========================================================================%s\n\n' "${C_BOLD}" "${C_RESET}"

  printf '%sWhat was done:%s\n' "${C_BOLD}" "${C_RESET}"
  local item
  for item in "${ACTIONS[@]}"; do
    printf '  %s-%s %s\n' "${C_GREEN}" "${C_RESET}" "${item}"
  done

  printf '\n%sPaths:%s\n' "${C_BOLD}" "${C_RESET}"
  printf '  %-22s %s\n' "engine venv"     "${VENV_DIR}"
  printf '  %-22s %s\n' "configuration"   "${CONFIG_FILE}"
  printf '  %-22s %s\n' "shipped defaults" "${CONFIG_DIR}/config.yaml.default"
  printf '  %-22s %s\n' "session storage" "${SESSION_ROOT}"
  printf '  %-22s %s\n' "logs"            "${LOG_DIR}"
  printf '  %-22s %s\n' "runtime sockets" "/run/blucap"
  printf '  %-22s %s\n' "systemd unit"    "${UNIT_DEST}"
  printf '  %-22s %s\n' "udev rules"      "${UDEV_DEST}"
  printf '  %-22s %s\n' "documentation"   "${DOCS_DIR}"

  if ((${#WARNINGS[@]})); then
    printf '\n%s%d WARNING(S):%s\n' "${C_YELLOW}${C_BOLD}" "${#WARNINGS[@]}" "${C_RESET}"
    for item in "${WARNINGS[@]}"; do
      printf '  %s!%s %s\n' "${C_YELLOW}${C_BOLD}" "${C_RESET}" "${item}"
    done
  fi

  cat <<EOF

${C_BOLD}========================================================================${C_RESET}
${C_BOLD} THE SERVICE IS ENABLED BUT NOT STARTED. DO THIS NEXT:${C_RESET}
${C_BOLD}========================================================================${C_RESET}

  ${C_BOLD}1.${C_RESET} Verify the platform, cameras, disk and clock:

         sudo -u ${SERVICE_USER} ${BIN_LINK_DIR}/blucap doctor

  ${C_BOLD}2.${C_RESET} Confirm WHICH PHYSICAL CAMERA is behind each /dev/cam_* symlink.
     ${C_YELLOW}The shipped mapping is a convention, not a measurement.${C_RESET}
     Follow the one-camera-at-a-time procedure in:

         ${DOCS_DIR}/device-mapping.md

     Then correct ${UDEV_DEST}
     and the 'device:' entries in ${CONFIG_FILE}, and reload:

         sudo udevadm control --reload-rules && sudo udevadm trigger

  ${C_BOLD}3.${C_RESET} Capture the known-good software baseline, then enable enforcement
     by setting 'enforce: true' under 'baseline:' in ${CONFIG_FILE}:

         sudo -u ${SERVICE_USER} ${BIN_LINK_DIR}/blucap doctor --capture-baseline

  ${C_BOLD}4.${C_RESET} Start the engine:

         sudo systemctl start ${UNIT_NAME}
         systemctl status ${UNIT_NAME}
         journalctl -u ${UNIT_NAME} -f

  ${C_BOLD}5.${C_RESET} Record a short proving session and confirm all six cameras appear
     in its manifest:

         ${BIN_LINK_DIR}/blucap record --seconds 60
         ${BIN_LINK_DIR}/blucap sessions

  Note: to use the CLI as a non-root user, add them to the '${SERVICE_GROUP}'
  group (the control socket is 0660 ${SERVICE_USER}:${SERVICE_GROUP}):

         sudo usermod -aG ${SERVICE_GROUP} \$USER      # then log out and back in

EOF
}

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
main() {
  printf '\n%sblucap installer%s -- %s\n\n' "${C_BOLD}" "${C_RESET}" "${REPO_DIR}"

  require_root
  require_sources

  step "Pre-flight checks"
  require_tools

  create_account
  create_directories
  install_package
  install_symlinks
  install_docs
  install_config
  install_udev_rules
  install_tmpfiles
  install_logrotate
  install_service
  verify_symlinks

  print_summary
}

main "$@"

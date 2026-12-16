#!/usr/bin/env bash
# Package an extracted MuJoCo simulation diagnostic bundle into a verified .tar.xz
# archive, upload it to a remote training server (verifying Docker bind mounts and
# remote SHA-256), and safely dispatch an investigation prompt to a remote
# tmux AI TUI session via bracketed paste.

set -euo pipefail

usage() {
  cat <<'EOF'
Usage:
  dispatch_to_server_ai.sh [options]

Options:
  --bundle-dir <path>       Extracted bundle directory to pack (produces <bundle-dir>.tar.xz)
  --archive <path>          Explicit .tar.xz archive path (optional; overrides default <bundle-dir>.tar.xz)
  --xz-level <0-9>          xz compression level (default: 6)
  --host <ssh_host>         Remote SSH host alias or user@host (required for upload/notify)
  --remote-host-dir <dir>   Host-side upload directory on remote server
  --container <name>        Optional Docker container name to verify bind-mount mapping
  --container-dir <dir>     Optional in-container directory mapped to --remote-host-dir
  --tmux-target <pane>      Remote tmux target pane (e.g. go2:1.4)
  --prompt-file <path>      Local text/markdown file containing multi-line prompt for remote AI
  --buffer-name <name>      Temporary tmux paste buffer name (default: handoff_prompt_<pid>)
  --pack-only               Only pack + sha256 + tar -tJf verify (no SSH)
  --upload-only             Only upload existing archive + remote sha256 verify (no pack, no tmux)
  --notify-only             Only inspect tmux pane + send prompt (no pack, no upload)
  --skip-pack               Skip packing and use existing --archive / <bundle-dir>.tar.xz
  --ssh-retries <N>         Reconnect attempts on transient SSH/rsync drops (default: 3)
  --ssh-retry-delay <s>     Initial retry backoff in seconds, doubles each retry (default: 5)
  --no-ssh-mux              Disable temporary SSH ControlMaster multiplexing (default: enabled)
  --dry-run                 Print planned steps without modifying remote server or tmux
  -h, --help                Show this help message
EOF
}

BUNDLE_DIR=""
ARCHIVE_PATH=""
XZ_LEVEL="6"
SSH_HOST=""
REMOTE_HOST_DIR=""
CONTAINER=""
CONTAINER_DIR=""
TMUX_TARGET=""
PROMPT_FILE=""
BUFFER_NAME="handoff_prompt_$$"
DO_PACK=1
DO_UPLOAD=1
DO_NOTIFY=1
DRY_RUN=0
SSH_RETRIES="3"
SSH_RETRY_DELAY="5"
USE_SSH_MUX=1

SSH_CTRL_DIR=""
SSH_CTRL_PATH=""
SSH_MASTER_OPEN=0
SSH_OPTS=()

cleanup_ssh_mux() {
  if [[ "$USE_SSH_MUX" -eq 1 && -n "$SSH_CTRL_PATH" ]]; then
    if [[ "$SSH_MASTER_OPEN" -eq 1 && -n "$SSH_HOST" ]]; then
      ssh -O exit -o "ControlPath=${SSH_CTRL_PATH}" "$SSH_HOST" >/dev/null 2>&1 || true
    fi
    rm -f "$SSH_CTRL_PATH"
  fi
  if [[ -n "$SSH_CTRL_DIR" && -d "$SSH_CTRL_DIR" ]]; then
    rm -rf "$SSH_CTRL_DIR"
  fi
}
trap cleanup_ssh_mux EXIT

build_ssh_opts() {
  SSH_OPTS=(
    -o ConnectTimeout=15
    -o ServerAliveInterval=15
    -o ServerAliveCountMax=3
    -o TCPKeepAlive=yes
  )
  if [[ "$USE_SSH_MUX" -eq 1 ]]; then
    SSH_OPTS+=(
      -o ControlMaster=auto
      -o "ControlPath=${SSH_CTRL_PATH}"
      -o ControlPersist=120
    )
  fi
}

ssh_reset_master() {
  if [[ "$USE_SSH_MUX" -eq 1 && -n "$SSH_CTRL_PATH" ]]; then
    if [[ -n "$SSH_HOST" ]]; then
      ssh -O exit -o "ControlPath=${SSH_CTRL_PATH}" "$SSH_HOST" >/dev/null 2>&1 || true
    fi
    rm -f "$SSH_CTRL_PATH"
  fi
  SSH_MASTER_OPEN=0
}

ssh_ensure_master() {
  if [[ "$USE_SSH_MUX" -ne 1 ]]; then
    build_ssh_opts
    return 0
  fi
  if [[ -z "$SSH_CTRL_DIR" ]]; then
    SSH_CTRL_DIR="$(mktemp -d /tmp/dssh.XXXXXX)"
    SSH_CTRL_PATH="${SSH_CTRL_DIR}/m"
  fi
  build_ssh_opts

  if ssh -O check -o "ControlPath=${SSH_CTRL_PATH}" "$SSH_HOST" >/dev/null 2>&1; then
    SSH_MASTER_OPEN=1
    return 0
  fi

  local attempt=1
  local max_attempts=$((SSH_RETRIES + 1))
  local delay="$SSH_RETRY_DELAY"
  local rc=0
  local err_file="${SSH_CTRL_DIR}/master.err"

  while [[ "$attempt" -le "$max_attempts" ]]; do
    rm -f "$SSH_CTRL_PATH" "$err_file"
    rc=0
    ssh -MNf \
      -o ControlMaster=yes \
      -o "ControlPath=${SSH_CTRL_PATH}" \
      -o ControlPersist=120 \
      -o ConnectTimeout=15 \
      -o ServerAliveInterval=15 \
      -o ServerAliveCountMax=3 \
      -o TCPKeepAlive=yes \
      "$SSH_HOST" </dev/null >/dev/null 2>"$err_file" && rc=0 || rc=$?

    if [[ "$rc" -eq 0 ]]; then
      SSH_MASTER_OPEN=1
      rm -f "$err_file"
      if [[ "$attempt" -gt 1 ]]; then
        echo "[ssh] Reconnected multiplexed master to ${SSH_HOST} (attempt ${attempt}/${max_attempts})." >&2
      fi
      return 0
    fi

    if [[ -s "$err_file" ]]; then
      cat "$err_file" >&2
    fi
    rm -f "$SSH_CTRL_PATH" "$err_file"
    if [[ "$attempt" -ge "$max_attempts" ]]; then
      echo "ERROR: Failed to establish SSH connection to ${SSH_HOST} after ${max_attempts} attempt(s) (exit ${rc})." >&2
      return "$rc"
    fi
    echo "[ssh] Connection to ${SSH_HOST} failed (exit ${rc}); reconnecting in ${delay}s (${attempt}/${SSH_RETRIES}) ..." >&2
    sleep "$delay"
    delay=$((delay * 2))
    attempt=$((attempt + 1))
  done
}

ssh_run() {
  local remote_cmd="$1"
  local attempt=1
  local max_attempts=$((SSH_RETRIES + 1))
  local delay="$SSH_RETRY_DELAY"
  local rc=0

  while [[ "$attempt" -le "$max_attempts" ]]; do
    ssh_ensure_master
    rc=0
    ssh "${SSH_OPTS[@]}" "$SSH_HOST" "$remote_cmd" </dev/null && rc=0 || rc=$?
    if [[ "$rc" -eq 0 ]]; then
      return 0
    fi
    if [[ "$rc" -eq 255 && "$attempt" -lt "$max_attempts" ]]; then
      echo "[ssh] Transport dropped (exit 255); resetting connection and retrying in ${delay}s (${attempt}/${SSH_RETRIES}) ..." >&2
      ssh_reset_master
      sleep "$delay"
      delay=$((delay * 2))
      attempt=$((attempt + 1))
      continue
    fi
    return "$rc"
  done
}

ssh_run_with_stdin() {
  local stdin_file="$1"
  local remote_cmd="$2"
  local attempt=1
  local max_attempts=$((SSH_RETRIES + 1))
  local delay="$SSH_RETRY_DELAY"
  local rc=0

  while [[ "$attempt" -le "$max_attempts" ]]; do
    ssh_ensure_master
    rc=0
    ssh "${SSH_OPTS[@]}" "$SSH_HOST" "$remote_cmd" < "$stdin_file" && rc=0 || rc=$?
    if [[ "$rc" -eq 0 ]]; then
      return 0
    fi
    if [[ "$rc" -eq 255 && "$attempt" -lt "$max_attempts" ]]; then
      echo "[ssh] Transport dropped while streaming stdin (exit 255); reconnecting in ${delay}s (${attempt}/${SSH_RETRIES}) ..." >&2
      ssh_reset_master
      sleep "$delay"
      delay=$((delay * 2))
      attempt=$((attempt + 1))
      continue
    fi
    return "$rc"
  done
}

rsync_run() {
  local attempt=1
  local max_attempts=$((SSH_RETRIES + 1))
  local delay="$SSH_RETRY_DELAY"
  local rc=0
  local rsh_cmd=""

  while [[ "$attempt" -le "$max_attempts" ]]; do
    ssh_ensure_master
    rsh_cmd="ssh ${SSH_OPTS[*]}"
    rc=0
    rsync -ah --partial --info=progress2 -e "$rsh_cmd" "$@" && rc=0 || rc=$?
    if [[ "$rc" -eq 0 ]]; then
      return 0
    fi
    # Retry only transient network/SSH transport errors (10, 12, 30, 35, 255)
    if [[ ( "$rc" -eq 10 || "$rc" -eq 12 || "$rc" -eq 30 || "$rc" -eq 35 || "$rc" -eq 255 ) && "$attempt" -lt "$max_attempts" ]]; then
      echo "[rsync] Transfer interrupted (exit ${rc}); reconnecting and resuming in ${delay}s (${attempt}/${SSH_RETRIES}) ..." >&2
      ssh_reset_master
      sleep "$delay"
      delay=$((delay * 2))
      attempt=$((attempt + 1))
      continue
    fi
    return "$rc"
  done
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --bundle-dir) BUNDLE_DIR="$2"; shift 2 ;;
    --archive) ARCHIVE_PATH="$2"; shift 2 ;;
    --xz-level) XZ_LEVEL="$2"; shift 2 ;;
    --host) SSH_HOST="$2"; shift 2 ;;
    --remote-host-dir) REMOTE_HOST_DIR="$2"; shift 2 ;;
    --container) CONTAINER="$2"; shift 2 ;;
    --container-dir) CONTAINER_DIR="$2"; shift 2 ;;
    --tmux-target) TMUX_TARGET="$2"; shift 2 ;;
    --prompt-file) PROMPT_FILE="$2"; shift 2 ;;
    --buffer-name) BUFFER_NAME="$2"; shift 2 ;;
    --ssh-retries) SSH_RETRIES="$2"; shift 2 ;;
    --ssh-retry-delay) SSH_RETRY_DELAY="$2"; shift 2 ;;
    --no-ssh-mux) USE_SSH_MUX=0; shift ;;
    --pack-only) DO_PACK=1; DO_UPLOAD=0; DO_NOTIFY=0; shift ;;
    --upload-only) DO_PACK=0; DO_UPLOAD=1; DO_NOTIFY=0; shift ;;
    --notify-only) DO_PACK=0; DO_UPLOAD=0; DO_NOTIFY=1; shift ;;
    --skip-pack) DO_PACK=0; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if ! [[ "$SSH_RETRIES" =~ ^[0-9]+$ && "$SSH_RETRY_DELAY" =~ ^[0-9]+$ ]]; then
  echo "ERROR: --ssh-retries and --ssh-retry-delay must be non-negative integers." >&2
  exit 2
fi

if [[ -n "$BUNDLE_DIR" ]]; then
  BUNDLE_DIR="$(realpath "$BUNDLE_DIR")"
fi

if [[ -z "$ARCHIVE_PATH" && -n "$BUNDLE_DIR" ]]; then
  ARCHIVE_PATH="${BUNDLE_DIR}.tar.xz"
elif [[ -n "$ARCHIVE_PATH" ]]; then
  ARCHIVE_PATH="$(realpath -m "$ARCHIVE_PATH")"
fi

# ---------------------------------------------------------------------------
# Stage 1: Pack & verify .tar.xz + .sha256
# ---------------------------------------------------------------------------
if [[ "$DO_PACK" -eq 1 ]]; then
  if [[ -z "$BUNDLE_DIR" || ! -d "$BUNDLE_DIR" ]]; then
    echo "ERROR: --bundle-dir must point to an existing directory when packing." >&2
    exit 1
  fi
  PARENT_DIR="$(dirname "$BUNDLE_DIR")"
  BUNDLE_NAME="$(basename "$BUNDLE_DIR")"
  ARCHIVE_DIR="$(dirname "$ARCHIVE_PATH")"
  ARCHIVE_BASE="$(basename "$ARCHIVE_PATH")"
  SHA_PATH="${ARCHIVE_PATH}.sha256"

  echo "[1/4] Packing ${BUNDLE_NAME} -> ${ARCHIVE_PATH} (xz -T0 -${XZ_LEVEL}) ..."
  if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "  [dry-run] tar -C '${PARENT_DIR}' -cf - '${BUNDLE_NAME}' | xz -T0 -${XZ_LEVEL} -c > '${ARCHIVE_PATH}'"
    echo "  [dry-run] (cd '${ARCHIVE_DIR}' && sha256sum '${ARCHIVE_BASE}' > '${ARCHIVE_BASE}.sha256')"
    echo "  [dry-run] tar -tJf '${ARCHIVE_PATH}' > /dev/null"
  else
    mkdir -p "$ARCHIVE_DIR"
    tar -C "$PARENT_DIR" -cf - "$BUNDLE_NAME" | xz -T0 "-${XZ_LEVEL}" -c > "$ARCHIVE_PATH"
    (cd "$ARCHIVE_DIR" && sha256sum "$ARCHIVE_BASE" > "${ARCHIVE_BASE}.sha256")
    echo "[1/4] Verifying archive integrity via tar -tJf ..."
    tar -tJf "$ARCHIVE_PATH" > /dev/null
    ls -lh "$ARCHIVE_PATH" "$SHA_PATH"
    cat "$SHA_PATH"
  fi
fi

# ---------------------------------------------------------------------------
# Stage 2: Pre-flight remote checks & rsync upload + remote sha256sum -c
# ---------------------------------------------------------------------------
if [[ "$DO_UPLOAD" -eq 1 ]]; then
  if [[ -z "$SSH_HOST" || -z "$REMOTE_HOST_DIR" ]]; then
    echo "ERROR: --host and --remote-host-dir are required for upload." >&2
    exit 1
  fi
  if [[ -z "$ARCHIVE_PATH" ]]; then
    echo "ERROR: --bundle-dir or --archive is required for upload." >&2
    exit 1
  fi
  SHA_PATH="${ARCHIVE_PATH}.sha256"
  ARCHIVE_BASE="$(basename "$ARCHIVE_PATH")"

  if [[ "$DRY_RUN" -eq 0 ]]; then
    [[ -f "$ARCHIVE_PATH" ]] || { echo "ERROR: Archive not found: $ARCHIVE_PATH" >&2; exit 1; }
    if [[ ! -f "$SHA_PATH" ]]; then
      (cd "$(dirname "$ARCHIVE_PATH")" && sha256sum "$ARCHIVE_BASE" > "${ARCHIVE_BASE}.sha256")
    fi
  fi

  if [[ -n "$CONTAINER" ]]; then
    echo "[2/4] Verifying Docker mounts on ${SSH_HOST} (container: ${CONTAINER}) ..."
    ssh_run "docker inspect --format '{{range .Mounts}}{{.Source}} -> {{.Destination}}{{\"\\n\"}}{{end}}' '${CONTAINER}'"
    if [[ -n "$CONTAINER_DIR" ]]; then
      ssh_run "docker exec '${CONTAINER}' ls -ld '${CONTAINER_DIR}'"
    fi
  fi

  echo "[2/4] Uploading ${ARCHIVE_BASE} + .sha256 to ${SSH_HOST}:${REMOTE_HOST_DIR}/ ..."
  if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "  [dry-run] ssh '${SSH_HOST}' \"mkdir -p '${REMOTE_HOST_DIR}'\""
    echo "  [dry-run] rsync -ah --partial --info=progress2 '${ARCHIVE_PATH}' '${SHA_PATH}' '${SSH_HOST}:${REMOTE_HOST_DIR}/'"
    echo "  [dry-run] ssh '${SSH_HOST}' \"cd '${REMOTE_HOST_DIR}' && sha256sum -c '${ARCHIVE_BASE}.sha256'\""
  else
    ssh_run "mkdir -p '${REMOTE_HOST_DIR}'"
    rsync_run "$ARCHIVE_PATH" "$SHA_PATH" "${SSH_HOST}:${REMOTE_HOST_DIR}/"
    echo "[2/4] Verifying remote SHA-256 on ${SSH_HOST} ..."
    ssh_run "cd '${REMOTE_HOST_DIR}' && sha256sum -c '${ARCHIVE_BASE}.sha256' && ls -lh '${ARCHIVE_BASE}' '${ARCHIVE_BASE}.sha256'"
  fi
fi

# ---------------------------------------------------------------------------
# Stage 3 & 4: Inspect target tmux pane & bracketed-paste prompt dispatch
# ---------------------------------------------------------------------------
if [[ "$DO_NOTIFY" -eq 1 ]]; then
  if [[ -z "$SSH_HOST" || -z "$TMUX_TARGET" || -z "$PROMPT_FILE" ]]; then
    echo "ERROR: --host, --tmux-target, and --prompt-file are required to notify remote AI." >&2
    exit 1
  fi
  PROMPT_FILE="$(realpath "$PROMPT_FILE")"
  [[ -f "$PROMPT_FILE" ]] || { echo "ERROR: Prompt file not found: $PROMPT_FILE" >&2; exit 1; }

  echo "[3/4] Inspecting remote tmux pane ${SSH_HOST} ${TMUX_TARGET} ..."
  ssh_run "
    tmux display-message -p -t '${TMUX_TARGET}' 'pane=#{session_name}:#{window_index}.#{pane_index} cmd=#{pane_current_command} path=#{pane_current_path} pid=#{pane_pid}'
    tmux capture-pane -t '${TMUX_TARGET}' -p -S -25
  "

  echo "[4/4] Injecting prompt via tmux load-buffer + bracketed paste into ${TMUX_TARGET} ..."
  if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "  [dry-run] Would load $(wc -c < "$PROMPT_FILE") bytes from ${PROMPT_FILE} into tmux buffer '${BUFFER_NAME}', paste -p into '${TMUX_TARGET}', and press Enter."
  else
    ssh_run_with_stdin "$PROMPT_FILE" "tmux load-buffer -b '${BUFFER_NAME}' -"
    ssh_run "
      if tmux list-buffers -F '#{buffer_name}' 2>/dev/null | grep -Fxq '${BUFFER_NAME}'; then
        tmux paste-buffer -p -b '${BUFFER_NAME}' -t '${TMUX_TARGET}'
        tmux delete-buffer -b '${BUFFER_NAME}' 2>/dev/null || true
        sleep 0.5
        tmux send-keys -t '${TMUX_TARGET}' Enter
        sleep 3
      else
        echo '[tmux] Buffer ${BUFFER_NAME} was already consumed before reconnect; skipping duplicate paste.'
      fi
      echo '=== Post-send capture (${TMUX_TARGET}) ==='
      tmux capture-pane -t '${TMUX_TARGET}' -p -S -35
    "
    echo "NOTE: If the remote agy TUI was scrolled up earlier, new turns appear below the viewport (look for 'Loading...' or '↓ N lines · M turns' on the bottom status line)."
  fi
fi

echo "DISPATCH_WORKFLOW_DONE"

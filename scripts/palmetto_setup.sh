#!/usr/bin/env bash
# Lightweight setup only: no weights, dataset packs, inference, commits or pushes.
set -euo pipefail
umask 077
MODE="${1:-prepare}"
case "$MODE" in prepare|verify-access|dependencies|status) ;; *) echo 'Usage: bash scripts/palmetto_setup.sh {prepare|verify-access|dependencies|status}' >&2; exit 2;; esac
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
HOST="$(hostname -f)"
if [[ "$(uname -s)" != Linux ]]; then
    echo "Refusing setup on $HOST: this is not a Linux Palmetto host." >&2; exit 2
fi
case "$HOST" in
    *palmetto*.clemson.edu|vm-slurm-p-login[0-9]*|vm-slurm-p-login[0-9]*.*) ;;
    *)
        if ! command -v scontrol >/dev/null 2>&1 || ! scontrol show config | awk '$1 == "ClusterName" {print $3}' | grep -qi palmetto; then
            echo "Refusing setup: $HOST is not verified as Palmetto." >&2; exit 2
        fi ;;
esac
for TOOL in git sinfo sbatch; do
    command -v "$TOOL" >/dev/null 2>&1 || { echo "Required tool missing: $TOOL" >&2; exit 2; }
done
USER_NAME="$(id -un)"
export HF_HOME="/scratch/$USER_NAME/huggingface"
SETUP_ROOT="${STUDENT_A_SETUP_ROOT:-/scratch/$USER_NAME/student-a-setup}"
[[ "$SETUP_ROOT" == /* ]] || { echo 'STUDENT_A_SETUP_ROOT must be an absolute path' >&2; exit 2; }
export UV_CACHE_DIR="$SETUP_ROOT/uv-cache"
export UV_PYTHON_INSTALL_DIR="$SETUP_ROOT/python"
export UV_TOOL_DIR="$SETUP_ROOT/uv-tools"
export UV_TOOL_BIN_DIR="$SETUP_ROOT/bin"
export PATH="$SETUP_ROOT/bin:$HOME/.local/bin:$PATH"
export HF_HUB_DISABLE_TELEMETRY=1
export UV_CONCURRENT_BUILDS=1
export UV_CONCURRENT_DOWNLOADS=4
mkdir -p "$SETUP_ROOT" "$HF_HOME"
# The directory can contain credentials; never print its contents or tokens.
chmod 700 "$HF_HOME"
printf 'Verified host: %s\nUser: %s\nHF_HOME: %s\n' "$HOST" "$USER_NAME" "$HF_HOME"
git --version
partition_status() {
    echo 'Checking partition access (no job will be submitted).'
    sinfo --Format=PartitionName || true
    if sbatch --test-only --partition=work1 --time=00:05:00 --cpus-per-task=1 --mem=1GB --wrap=hostname; then
        echo 'work1 test accepted. GPU suitability still requires a separate test.'
    else
        echo 'Partition test failed; continuing lightweight setup. Save the Slurm error for the allocation owner.'
    fi
}
if [[ "$MODE" == status ]]; then
    partition_status
    command -v uv >/dev/null 2>&1 && uv --version || true
    command -v hf >/dev/null 2>&1 && hf version || true
    exit 0
fi
if ! command -v uv >/dev/null 2>&1; then
    command -v curl >/dev/null 2>&1 || { echo 'curl is required to install uv.' >&2; exit 2; }
    INSTALLER="$(mktemp "$SETUP_ROOT/uv-installer.XXXXXX")"
    trap 'rm -f "$INSTALLER"' EXIT
    curl --proto '=https' --proto-redir '=https' --tlsv1.2 -fsSL https://astral.sh/uv/install.sh -o "$INSTALLER"
    UV_INSTALL_DIR="$SETUP_ROOT/bin" UV_NO_MODIFY_PATH=1 sh "$INSTALLER"
    rm -f "$INSTALLER"
    trap - EXIT
fi
uv --version
uv python install --no-bin 3.12
verify_python() {
    [[ -x "$1" ]] && "$1" -c 'import sys; sys.exit(0 if sys.version_info[:2] == (3, 12) else 1)' || {
        echo "Expected an intact Python 3.12 environment at $1. Existing files were not replaced; inspect it or use a fresh setup directory." >&2
        return 2
    }
}
TOOLS_ENV="$SETUP_ROOT/tools-venv"
if [[ ! -e "$TOOLS_ENV" && ! -L "$TOOLS_ENV" ]]; then
    uv venv --python 3.12 "$TOOLS_ENV"
fi
verify_python "$TOOLS_ENV/bin/python"
# Keep CLI dependencies isolated from the inference packages' pinned HF version.
if ! command -v hf >/dev/null 2>&1; then
    uv pip install --python "$TOOLS_ENV/bin/python" --only-binary=:all: huggingface_hub
    export PATH="$TOOLS_ENV/bin:$PATH"
fi
# The verification helper always needs the HF Python package in this tools env.
if ! "$TOOLS_ENV/bin/python" -c 'import huggingface_hub' >/dev/null 2>&1; then
    uv pip install --python "$TOOLS_ENV/bin/python" --only-binary=:all: huggingface_hub
fi
{
    printf 'export HF_HOME=%q\n' "$HF_HOME"
    printf 'export UV_CACHE_DIR=%q\n' "$UV_CACHE_DIR"
    printf 'export UV_PYTHON_INSTALL_DIR=%q\n' "$UV_PYTHON_INSTALL_DIR"
    printf 'export PATH=%q:"$PATH"\n' "$TOOLS_ENV/bin:$SETUP_ROOT/bin"
} > "$SETUP_ROOT/activate-tools.sh"
clone_official() {
    local NAME="$1" URL="https://github.com/NVlabs/$1.git" DEST="$SETUP_ROOT/$1" REMOTE
    if [[ -d "$DEST" ]]; then
        [[ -d "$DEST/.git" ]] || { echo "Existing directory is not a git checkout: $DEST" >&2; return 2; }
        REMOTE="$(git -C "$DEST" remote get-url origin)"
        case "$REMOTE" in "$URL"|"https://github.com/NVlabs/$NAME"|"git@github.com:NVlabs/$NAME.git") ;;
            *) echo "Unexpected origin in $DEST; inspect it manually. No changes made." >&2; return 2;; esac
        echo "Reusing checkout without resetting, pulling or changing branches: $DEST"
    else
        git clone -- "$URL" "$DEST"
    fi
    git -C "$DEST" rev-parse HEAD
    git -C "$DEST" status --short
}
if [[ "$MODE" == prepare ]]; then
    partition_status
    clone_official alpamayo1.5
    clone_official alpamayo
    for REPO in alpamayo1.5 alpamayo; do
        if [[ ! -e "$SETUP_ROOT/$REPO/.venv" && ! -L "$SETUP_ROOT/$REPO/.venv" ]]; then
            uv venv --python 3.12 "$SETUP_ROOT/$REPO/.venv"
        fi
        verify_python "$SETUP_ROOT/$REPO/.venv/bin/python"
        "$SETUP_ROOT/$REPO/.venv/bin/python" --version
    done
    echo "Lightweight preparation finished. For this shell: source $SETUP_ROOT/activate-tools.sh"
    if ! hf auth whoami >/dev/null 2>&1; then
        echo 'Private login is required. Run hf auth login yourself; enter the Read token only at its hidden terminal prompt.'
        echo 'Decline saving the token as a Git credential. Never paste it into chat or a source file.'
        echo 'After login: bash scripts/palmetto_setup.sh verify-access'
        exit 3
    fi
    echo 'A cached login is present. Next run: bash scripts/palmetto_setup.sh verify-access'
    exit 0
fi
if [[ "$MODE" == verify-access ]]; then
    "$TOOLS_ENV/bin/python" "$SCRIPT_DIR/verify_hf_access.py" --output "$SETUP_ROOT/access-check.json"
    exit $?
fi
# Require third-party wheels except the known tiny pure-Python ANTLR runtime.
# Official project packaging is separate; no CUDA extensions are compiled.
for REPO in alpamayo1.5 alpamayo; do
    REPO_ROOT="$SETUP_ROOT/$REPO"
    [[ -f "$REPO_ROOT/pyproject.toml" && -x "$REPO_ROOT/.venv/bin/python" ]] || {
        echo "Run prepare first; missing checkout/environment: $REPO_ROOT" >&2; exit 2; }
    (
        cd "$REPO_ROOT"
        export UV_PROJECT_ENVIRONMENT="$REPO_ROOT/.venv"
        # ANTLR's pinned runtime is a tiny pure-Python sdist with no wheel.
        # Install it separately; every other third-party dependency must have a wheel.
        SYNC_FLAGS=(--no-dev --no-install-package flash-attn --no-install-package antlr4-python3-runtime --no-install-project --no-build)
        [[ ! -f uv.lock ]] || SYNC_FLAGS+=(--locked)
        uv sync "${SYNC_FLAGS[@]}"
        uv pip install --python .venv/bin/python --no-deps antlr4-python3-runtime==4.9.3
        uv pip install --python .venv/bin/python --no-deps -e .
        # Alpamayo 1 keeps Matplotlib in dev extras; the report helper needs it.
        uv pip install --python .venv/bin/python --only-binary=:all: "matplotlib>=3.10.7"
        .venv/bin/python --version
        # flash-attn is intentionally absent under the official SDPA setup.
        # `uv pip check` can therefore report that one declared dependency;
        # the targeted verifier below checks every other installed dependency.
        .venv/bin/python "$SCRIPT_DIR/verify_environment.py" --model "$REPO" --output "$REPO_ROOT/environment-check.json"
    )
done

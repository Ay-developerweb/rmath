#!/usr/bin/env bash
# Linux counterpart of scripts/ci.ps1: take the wheel GitHub built for a branch, install it into an
# isolated virtual environment and run the tests against it. No clone, no rebuild, no package downloads.
#
#   scripts/ci.sh                     # the main branch: build (or reuse) the Linux wheel, test it
#   scripts/ci.sh --branch my-branch
#   scripts/ci.sh --examples          # also run every example
#   scripts/ci.sh --run 123456789     # use an existing wheel.yml run (after a network drop)
#   scripts/ci.sh --rebuild           # ignore the cache and any existing run
#   scripts/ci.sh --wheel f.whl       # skip GitHub, test this wheel
#   scripts/ci.sh --base-env DIR      # existing venv whose packages (numpy, pytest, ...) to reuse
#
# It needs only `gh` (logged in), python3 and this one file, so it can be run from anywhere:
#   gh api repos/Ay-developerweb/rmath/contents/scripts/ci.sh --jq .content | base64 -d > ci.sh
#
# How it avoids work:
#   - the wheel is cached by a fingerprint of src/, rmath/, Cargo and pyproject: if none changed since
#     the last good build it is reused, and a build already running or finished for the same contents is reused;
#   - when it must build, it asks GitHub for the Linux wheel only (not Windows);
#   - the test environment is a fresh venv that borrows the packages of --base-env (or the venv you are
#     in) through a .pth file, so nothing is downloaded again and the base environment is left alone;
#   - tests and examples come from a small source tarball of the exact commit, not a clone.
# Nothing here publishes anything.
set -euo pipefail

REPO="${RMATH_REPO:-Ay-developerweb/rmath}"
BRANCH="main"; RUN=""; REBUILD=0; NOTESTS=0; EXAMPLES=0; WHEEL=""; BASE_ENV="${VIRTUAL_ENV:-}"
PYTEST_ARGS=()

while [ $# -gt 0 ]; do
  case "$1" in
    --branch) BRANCH="$2"; shift 2;;
    --run) RUN="$2"; shift 2;;
    --rebuild) REBUILD=1; shift;;
    --no-tests) NOTESTS=1; shift;;
    --examples) EXAMPLES=1; shift;;
    --wheel) WHEEL="$2"; shift 2;;
    --base-env) BASE_ENV="$2"; shift 2;;
    --) shift; PYTEST_ARGS=("$@"); break;;
    -h|--help) sed -n 2,26p "$0"; exit 0;;
    *) echo "unknown option: $1 (try --help)" >&2; exit 2;;
  esac
done

step() { printf '\n== %s\n' "$*"; }
die()  { printf 'ERROR: %s\n' "$*" >&2; exit 1; }
warn() { printf '%s\n' "$*" >&2; }

command -v gh >/dev/null || die "the GitHub CLI (gh) is needed: https://cli.github.com, then 'gh auth login'"
[ "$(uname -s)" = "Linux" ] || die "this script is for Linux; on Windows use scripts/ci.ps1"
case "$(uname -m)" in x86_64) ;; *) die "the CI wheel is built for x86_64 only (this machine is $(uname -m)); use the release wheel from PyPI";; esac

CACHE="${XDG_CACHE_HOME:-$HOME/.cache}/rmath-ci"
mkdir -p "$CACHE"

# Run a command until it succeeds: a dropped connection must not cost a rebuild.
retry() {
  local tries=6 i=1
  until "$@"; do
    [ "$i" -ge "$tries" ] && return 1
    warn "  '$1 ...' failed (attempt $i/$tries), network? retrying in $((i*5))s"
    sleep $((i*5)); i=$((i+1))
  done
}

fingerprint() {   # what goes into the wheel, read from GitHub: no checkout needed
  retry gh api "repos/$REPO/git/trees/$1" --jq \
    '[.tree[] | select(.path | IN("src","rmath","Cargo.toml","Cargo.lock","pyproject.toml","rust-toolchain.toml")) | .path + ":" + .sha] | join(",")' \
    | sha1sum | cut -c1-16
}

WHEEL_DIR=""
if [ -n "$WHEEL" ]; then
  [ -f "$WHEEL" ] || die "no such wheel: $WHEEL"
  SHA="local"; FP="local-$(sha1sum "$WHEEL" | cut -c1-12)"
  WHEEL_FILE="$(readlink -f "$WHEEL")"
else
  step "Resolving '$BRANCH'"
  SHA="$(retry gh api "repos/$REPO/commits/$BRANCH" --jq .sha)" || die "cannot reach GitHub or no such branch: $BRANCH"
  FP="$(fingerprint "$SHA")"
  echo "commit $SHA   wheel fingerprint $FP"
  WHEEL_DIR="$CACHE/wheels/linux-$FP"
  WHEEL_FILE=""
  if [ "$REBUILD" = 0 ] && [ -z "$RUN" ]; then
    WHEEL_FILE="$(find "$WHEEL_DIR" -maxdepth 1 -name '*.whl' 2>/dev/null | head -1 || true)"
    [ -n "$WHEEL_FILE" ] && echo "nothing that goes into the wheel changed: reusing $(basename "$WHEEL_FILE")"
  fi
fi

wait_for_run() {
  local id="$1" misses=0 line
  step "Waiting for the Linux build (run $id)"
  while true; do
    if line="$(gh run view "$id" --json status,conclusion --jq '.status + " " + (.conclusion // "")' 2>/dev/null)"; then
      misses=0
      case "$line" in
        "completed success") echo; echo "build passed"; return 0;;
        completed*) echo; gh run view "$id" --log-failed 2>&1 | tail -80; die "the build failed (run $id), log above";;
      esac
      printf '.'
    else
      misses=$((misses+1))
      [ "$misses" -ge 40 ] && die "GitHub unreachable for too long; run again with: --run $id (the build keeps going there)"
      warn "no answer from GitHub, retrying..."
    fi
    sleep 20
  done
}

if [ -z "$WHEEL_FILE" ]; then
  RUN_ID="$RUN"
  if [ -z "$RUN_ID" ] && [ "$REBUILD" = 0 ]; then
    # a build of identical contents may already be running or finished (e.g. you were interrupted)
    while IFS=$'\t' read -r id head status conclusion; do
      [ -z "$id" ] && continue
      { [ "$status" != completed ] || [ "$conclusion" = success ]; } || continue
      [ "$(fingerprint "$head")" = "$FP" ] || continue
      has="$(gh run view "$id" --json jobs --jq '.jobs[] | select(.name=="Linux x64" and .conclusion!="skipped") | .name' 2>/dev/null || true)"
      [ "$has" = "Linux x64" ] || continue
      RUN_ID="$id"; echo "reusing the existing build with identical contents: run $id"; break
    done < <(gh run list --workflow wheel.yml --branch "$BRANCH" -L 20 --json databaseId,headSha,status,conclusion \
              --jq '.[] | [.databaseId, .headSha, .status, (.conclusion // "")] | @tsv')
  fi
  if [ -z "$RUN_ID" ]; then
    step "Asking GitHub for the Linux wheel only"
    t0="$(date -u -d '-10 seconds' +%Y-%m-%dT%H:%M:%SZ)"
    retry gh workflow run wheel.yml --ref "$BRANCH" -f platform=linux >/dev/null \
      || die "could not start the build (is wheel.yml with the 'platform' input on '$BRANCH'?)"
    for _ in $(seq 1 30); do
      sleep 3
      RUN_ID="$(gh run list --workflow wheel.yml --branch "$BRANCH" --event workflow_dispatch -L 5 \
                  --json databaseId,createdAt --jq "[.[] | select(.createdAt >= \"$t0\")] | sort_by(.createdAt) | last | .databaseId // empty" 2>/dev/null || true)"
      [ -n "$RUN_ID" ] && break
    done
    [ -n "$RUN_ID" ] || die "started the build but could not find its run"
  fi
  wait_for_run "$RUN_ID"

  step "Downloading the wheel"
  tmp="$(mktemp -d "$CACHE/dl.XXXXXX")"
  retry gh run download "$RUN_ID" -n rmath-wheel-linux-x64 -D "$tmp" \
    || die "download failed; the build is fine on GitHub. Run again with: --run $RUN_ID"
  mkdir -p "$WHEEL_DIR"
  find "${WHEEL_DIR:?}" -maxdepth 1 -name '*.whl' -delete
  mv "$tmp"/*.whl "$WHEEL_DIR"/
  rmdir "$tmp" 2>/dev/null || true
  WHEEL_FILE="$(find "$WHEEL_DIR" -maxdepth 1 -name '*.whl' | head -1)"
fi
echo "wheel: $(basename "$WHEEL_FILE")"

# ---- isolated environment that borrows an existing one's packages ----------------------------------
step "Preparing an isolated environment"
[ -n "$BASE_ENV" ] || die "no base environment: activate the venv that has numpy and pytest, or pass --base-env DIR"
BASE_PY="$BASE_ENV/bin/python"; [ -x "$BASE_PY" ] || die "no python in $BASE_ENV"
ENV_DIR="$CACHE/venvs/linux-$FP"
if [ ! -x "$ENV_DIR/bin/python" ]; then
  "$BASE_PY" -m venv "$ENV_DIR"
fi
ENV_PY="$ENV_DIR/bin/python"
BASE_SITE="$("$BASE_PY" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"]); print(sysconfig.get_paths()["platlib"])' | sort -u)"
ENV_SITE="$("$ENV_PY" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
printf '%s\n' "$BASE_SITE" > "$ENV_SITE/_base_env.pth"   # appended after this venv's own packages, so its rmath wins
"$ENV_PY" -m pip install --quiet --no-index --no-deps --force-reinstall "$WHEEL_FILE"
LOC="$(cd / && "$ENV_PY" -c 'import rmath; print(rmath.__file__)')"
case "$LOC" in "$ENV_DIR"/*) echo "rmath loads from the isolated environment: $LOC";; *) die "rmath loaded from $LOC, not from the isolated environment";; esac
"$ENV_PY" -c 'import pytest, numpy' 2>/dev/null || warn "note: pytest or numpy not found in $BASE_ENV (pip install them there once)"

# ---- tests and examples of that exact commit, without cloning ------------------------------------
if [ "$SHA" = local ]; then
  SRC=""
else
  SRC="$CACHE/src/$SHA"
  if [ ! -d "$SRC/py_test" ]; then
    step "Fetching the tests for ${SHA:0:7}"
    mkdir -p "$SRC"; tgz="$CACHE/src-$SHA.tgz"
    retry bash -c "gh api repos/$REPO/tarball/$SHA > '$tgz'" || die "could not fetch the source tarball"
    tar -xzf "$tgz" -C "$SRC" --strip-components=1 --wildcards '*/py_test' '*/examples'
    rm -f "$tgz"
  fi
fi

STATUS=0
WORK="$(mktemp -d)"
cd "$WORK"   # away from any local ./rmath folder that would shadow the installed wheel
if [ "$NOTESTS" = 0 ] && [ -n "$SRC" ]; then
  step "Running pytest"
  "$ENV_PY" -m pytest "$SRC/py_test" -q -ra -p no:cacheprovider "${PYTEST_ARGS[@]}" || STATUS=$?
fi
if [ "$EXAMPLES" = 1 ] && [ -n "$SRC" ]; then
  step "Running the examples"
  for f in "$SRC"/examples/*.py; do
    case "$(basename "$f")" in _*) continue;; esac
    echo "-- $(basename "$f")"; "$ENV_PY" "$f" | tail -3 || STATUS=$?
  done
fi
cd /
rmdir "$WORK" 2>/dev/null || true
if [ "$STATUS" = 0 ]; then printf '\nAll good.\n'; else printf '\nSomething failed (exit %s).\n' "$STATUS"; fi
exit "$STATUS"

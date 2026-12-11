#!/bin/sh
# Build the turing-dp4a engine for the GTX 1660 Ti (TU116, sm_75, no tensor cores) and install it
# as the server's engine, per #340: the MMQ build's arch-only gate runs the emulated IMMA path on
# this card; the branch forces MMQ's dp4a path (measured 301.7 tok/s on 6K-token prompts versus
# 193.2 for the IMMA path and 86.2 for the default own kernels; KLD 0.018 nats, top-1 95.5%,
# PPL +0.095% versus the IMMA build over 12,288 positions).
#
# Rebasing this branch onto a newer main is manual; this script builds and installs what is
# checked out, it never pulls, merges or rebases.  Run from the repo root:
#
#   ./build.sh               configure, build, then install into terminal/engine-poly and restart
#                            the polystrata service (only when that unit exists)
#   ./build.sh --build-only  configure and build; do not touch the installed engine
set -eu

BRANCH=turing-dp4a
BUILD_ONLY=0
if [ "${1:-}" = "--build-only" ]; then BUILD_ONLY=1; fi

cd "$(dirname "$0")" || exit 1

current=$(git rev-parse --abbrev-ref HEAD 2>/dev/null || echo HEAD)
if [ "$current" != "$BRANCH" ]; then
    echo "warning: HEAD is '$current', not '$BRANCH'; building what is checked out."
    echo "         this script expects the branch's mmq.cuh dp4a patch -- rebase it manually."
fi

cmake -G Ninja -S engine -B build -DCMAKE_BUILD_TYPE=Release \
    -DSTRATA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75-real \
    -DSTRATA_POLY_MMQ=ON -DSTRATA_GGML_DIR=engine/third_party/strata-llama
cmake --build build --target strata-poly

if [ "$BUILD_ONLY" = "1" ]; then
    echo "build-only: build/strata-poly is ready; the installed engine was not touched."
    exit 0
fi

# ---- install as the server engine ----------------------------------------------------------
if ! systemctl --user cat polystrata.service >/dev/null 2>&1; then
    echo "no polystrata.service unit here; build/strata-poly is ready but was not installed."
    exit 0
fi

echo "== stop the service (a running binary cannot be overwritten: ETXTBSY) =="
systemctl --user stop polystrata.service
i=0
while pgrep -f "engine-poly/strata-poly" >/dev/null; do
    i=$((i + 1))
    if [ "$i" -gt 24 ]; then
        echo "!! the engine process did not stop within 120 s; aborting the install"
        exit 2
    fi
    sleep 5
done

echo "== install build/strata-poly into terminal/engine-poly =="
cp build/strata-poly terminal/engine-poly/strata-poly
sha256sum terminal/engine-poly/strata-poly | cut -d' ' -f1 | sed 's/^/installed sha256: /'
if [ -f terminal/engine-poly/BUILD.json ] && [ -x terminal/.venv/bin/python ]; then
    src=$(git rev-parse HEAD | cut -c1-16) terminal/.venv/bin/python - <<'EOF'
import json, os, pathlib
p = pathlib.Path("terminal/engine-poly/BUILD.json")
m = json.loads(p.read_text())
m["src"] = os.environ["src"]
p.write_text(json.dumps(m, indent=1))
print("BUILD.json src ->", m["src"])
EOF
fi

echo "== start the service and wait for the model (health on port 8080, up to 240 s) =="
systemctl --user start polystrata.service
i=0
health=""
while [ "$i" -lt 48 ]; do
    sleep 5
    i=$((i + 1))
    health=$(curl -s -m 5 http://127.0.0.1:8080/health 2>/dev/null || true)
    case "$health" in
        *loaded*true*) echo "loaded after ~$((i * 5))s"; break ;;
    esac
done
echo "$health"
case "$health" in
    *loaded*true*)
        echo "ok: the server now runs the branch build."
        ;;
    *)
        echo "!! the server did not reach the loaded state; recent engine log:"
        newest=$(ls -t terminal/strata-*.log 2>/dev/null | head -1)
        [ -n "$newest" ] && tail -20 "$newest"
        systemctl --user status polystrata.service --no-pager | head -12 || true
        exit 3
        ;;
esac
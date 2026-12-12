#!/usr/bin/env bash
# Set up and run the Distill benchmark on a RunPod Pod, without a container registry.
#
# Use the "RunPod PyTorch" template (it already has PyTorch with CUDA). In the Pod's web
# terminal:
#
#   curl -fsSL https://raw.githubusercontent.com/benzo42069/amp-distillery/main/distill/pod-setup.sh \
#     | bash -s -- --parallel 1 2 4
#
# For a private fork, export GITHUB_TOKEN (a read-only token for the fork) and REPO=<owner>/<repo>
# first, and add -H "Authorization: Bearer $GITHUB_TOKEN" to the curl.
#
# Anything after "bash -s --" is passed to the benchmark (here: also test 1, 2 and 4 runs at once).
# It downloads only distill/ and the renderer source (a sparse, blob-filtered clone), so
# none of the repo's amp packs or .nam files reach the Pod.
set -euo pipefail
REPO="${REPO:-benzo42069/amp-distillery}"
BRANCH="${BRANCH:-main}"
DIR="${DIR:-/workspace/distill-src}"

if [ ! -d "$DIR/.git" ]; then
  git clone --filter=blob:none --no-checkout --depth 1 --branch "$BRANCH" \
    "${CLONE_URL:-https://${GITHUB_TOKEN:+x-access-token:${GITHUB_TOKEN}@}github.com/${REPO}.git}" "$DIR"
  # The renderer's test folders hold small NAM test fixtures; they aren't needed to build.
  git -C "$DIR" sparse-checkout set --no-cone /distill/ /qualification/runner/ /qualification/pinned-core/ \
    '!/qualification/runner/tests/' '!/qualification/pinned-core/tests/'
  git -C "$DIR" checkout "$BRANCH"
fi
# Forget the token (if any) now that the code is here.
git -C "$DIR" remote set-url origin "https://github.com/${REPO}.git"

n=$(find "$DIR" -name '*.nam' -not -path '*/.git/*' | wc -l)
echo "Checked out $(du -sh "$DIR" --exclude=.git | cut -f1) of code; .nam files: $n"

if ! command -v cargo >/dev/null 2>&1 && [ ! -x "$HOME/.cargo/bin/cargo" ]; then
  curl -sSfL https://sh.rustup.rs -o /tmp/rustup.sh
  sh /tmp/rustup.sh -y --profile minimal --default-toolchain none
fi
export PATH="$HOME/.cargo/bin:$PATH"
(cd "$DIR/qualification/runner" && cargo build --release --locked)

python -c "import numpy" 2>/dev/null || pip install -q "numpy>=1.26"
python - <<'PY'
import torch
print("torch", torch.__version__, "| CUDA available:", torch.cuda.is_available(),
      "|", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "no GPU")
PY

cd "$DIR"
python -m distill bench --out /workspace/bench-output "$@"
echo
echo "Done. Results: /workspace/bench-output/bench-result.json. Stop the Pod when you're finished."

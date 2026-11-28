#!/bin/bash
# One-time setup on a Roihu login node for serve_app.sbatch: install Node.js (Roihu has no module
# for it), the web UI's npm packages into the demo copy, and the Ipopt solver, which XNIMBUS needs
# for the Lagrange multipliers behind its trade-off explanations (without it they come back null). Run after
# `CODE_DIR=/scratch/<project>/<user>/DESDEO-demo sync_code.sh`, from your laptop:
#
#   ssh <csc user>@roihu-gpu.csc.fi 'PROJECT=project_<number> bash /scratch/project_<number>/$USER/DESDEO-demo/scripts/xnimbus_eval/roihu/setup_webui.sh'
#
# Re-run it when webui/package-lock.json changes.
set -euo pipefail

: "${PROJECT:?Set PROJECT, for example: project_2001234}"
NODE_VERSION=${NODE_VERSION:-v26.13.1}
CODE_DIR=${CODE_DIR:-/scratch/$PROJECT/$USER/DESDEO-demo}
# /scratch, not /projappl: node_modules alone is ~80 000 files and /projappl allows 150 000 per project.
NODE_DIR=${NODE_DIR:-/scratch/$PROJECT/$USER/node-$NODE_VERSION}
tarball=node-$NODE_VERSION-linux-arm64.tar.xz
# Tykky packs the conda environment into one image, so it costs ~100 files of the /projappl limit.
IPOPT_DIR=${IPOPT_DIR:-/projappl/$PROJECT/$USER/ipopt}

if [[ ! -x "$NODE_DIR/bin/node" ]]; then
    tmp=$(mktemp -d)
    trap 'rm -rf "$tmp"' EXIT
    # Official build from nodejs.org, checked against the release's SHA-256 list.
    curl -sSfL -o "$tmp/$tarball" "https://nodejs.org/dist/$NODE_VERSION/$tarball"
    curl -sSfL -o "$tmp/SHASUMS256.txt" "https://nodejs.org/dist/$NODE_VERSION/SHASUMS256.txt"
    (cd "$tmp" && grep " $tarball\$" SHASUMS256.txt | sha256sum -c -)
    mkdir -p "$NODE_DIR"
    tar -xJf "$tmp/$tarball" -C "$NODE_DIR" --strip-components=1
fi
export PATH=$NODE_DIR/bin:$PATH
echo "node $(node --version), npm $(npm --version)"

cd "$CODE_DIR/webui"
npm ci --no-audit --no-fund
echo "Web UI packages installed in $CODE_DIR/webui/node_modules"

if [[ ! -x "$IPOPT_DIR/bin/ipopt" ]]; then
    export CSC_ENV_INIT_NON_INTERACTIVE=yes
    set +u  # the CSC script reads unset variables such as PS1
    # shellcheck disable=SC1091  # CSC system file
    source /etc/profile.d/zz-csc-env.sh
    set -u
    module load tykky/0.6.0
    env_file=$(mktemp --suffix=.yml)
    printf 'channels:\n  - conda-forge\ndependencies:\n  - ipopt\n' >"$env_file"
    conda-containerize new --prefix "$IPOPT_DIR" "$env_file"
    rm -f "$env_file"
fi
"$IPOPT_DIR/bin/ipopt" --version | head -1

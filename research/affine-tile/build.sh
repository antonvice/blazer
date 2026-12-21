#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
for step in kernels worker probe; do bash "research/affine-tile/$step.sh"; done

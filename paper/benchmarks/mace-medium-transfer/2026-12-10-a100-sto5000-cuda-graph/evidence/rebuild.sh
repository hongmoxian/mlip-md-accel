#!/bin/bash -l
set -eo pipefail
cd "$(dirname "$0")"
source ../../env.sh
for name in evaluate m1 verlet pair; do python build-m1.py "$name"; done
python build-m1.py link
python build-guard.py guard
python build-guard.py link

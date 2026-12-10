#!/bin/bash -l
set -eo pipefail
g=$(cd "$(dirname "$0")" && pwd)
f=$(dirname "$g")
source "$f/../env.sh"
export PYTHONPATH="$W/cueq091-matched:$PYTHONPATH"
route=$1
dir=$g/$2
mkdir "$dir"
cd "$dir"
nvidia-smi --query-gpu=name,uuid --format=csv > gpu
if [[ $route == jet ]]; then
 cp "$f/v10rF-js1/input" input
 exe="$f/v10jet-sample.sh"
else
 cp "$f/v10rF-s320/input" input
 export LD_LIBRARY_PATH="$W/xl-install/lib:$W/xl-install/lib64:$HOME/mlip-xl-gpu-match-20261204/openblas/lib:$LD_LIBRARY_PATH"
 export MLIP_XL_SPLINE_ROWS=auto MLIP_LMP_FLAT_EDGE_REFRESH=1
 exe="$g/lmp-guard"
 if [[ $route == base ]]; then exe="$f/lmp-sample"; fi
 if [[ $route == graph || $route == pair ]]; then export STO_GRAPH=$route; fi
fi
if [[ -n $3 ]]; then cp "$3" input; fi
for var in $(compgen -e | grep -E '^(PMI|SLURM_|SLURM_JOBID|SLURM_STEPID|OMPI_COMM_WORLD)' || true); do unset "$var"; done
"$exe" -k on g 1 -sf kk -pk kokkos newton on neigh half -in input -log none >screen 2>&1
grep -E 'Loop time|GRAPH_STATS' screen

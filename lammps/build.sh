#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 4 ]]; then
  echo "Usage: bash lammps/build.sh XL_CHECKOUT LAMMPS_CHECKOUT OUTPUT_DIR sm70|sm80|sm120" >&2
  exit 2
fi
xl=$(cd "$1" && pwd)
lammps=$(cd "$2" && pwd)
mkdir -p "$3"
out=$(cd "$3" && pwd)
arch=$4
case "$arch" in sm70|sm80|sm120) ;; *) echo "Choose sm70, sm80 or sm120" >&2; exit 2;; esac
check_revision() {
  if [[ $(git -C "$1" rev-parse HEAD) != "$2" ]]; then
    echo "Expected $2 in $1" >&2
    exit 2
  fi
}
check_revision "$xl" 95b1f33aaa7c8c918723ca475033ddd41939adef
check_revision "$lammps" 098ffdefa525cabc82272925de02e9884f58c657

# Accept the original paper pair or the measured fixed-cell inner-list variant.
(
  cd "$xl"
  pair_hash=$(sha256sum pair_symmetrix/pair_symmetrix_mace_kokkos.cpp)
  case "${pair_hash%% *}" in
    05a59b0909be57d62f7cd75e4fd33c441db0a513ee0a83fa8f4925fab60663d6|27f244683a1941e0dafb75abfa8578928325e344949d56136005797a9c148e34|afaf2d8b438082d1339e4ef2655353ff91fddfdd116808425d2e46c0335bf09c|f85f28d08f4ff8da6cbe547eb5b1e9e367ba70a75dbeae015f98bc166b50d995) ;;
    *) echo "The XL pair source does not match a supported patch sequence" >&2; exit 2 ;;
  esac
  echo "f9013349f5b6b008a4471cbb8702bf4f06495ea8d2635d1dc213a63f07383ed6  pair_symmetrix/pair_symmetrix_mace_kokkos.h" | sha256sum --check
)
args=(--source "$lammps" --prefix "$out/install" --build-root "$out/build"
      --backend cuda --arch "$arch" --host-cxx "${CXX:-g++}" --mpi off
      --generator "Unix Makefiles" --particle-mesh off --jobs "${JOBS:-4}")
if [[ -n ${CUDA_HOME:-} ]]; then args+=(--cuda-root "$CUDA_HOME"); fi
if [[ -n ${OPENBLAS_ROOT:-} ]]; then args+=(--blas openblas --openblas-root "$OPENBLAS_ROOT"); fi
python3 "$xl/tools/symmetrix_build.py" lammps "${args[@]}"

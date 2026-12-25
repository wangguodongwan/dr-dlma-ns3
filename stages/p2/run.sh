#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
root="${NS338_ROOT:-$HOME/dqn-338}"
lib="$root/build/lib"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
export LD_LIBRARY_PATH="$lib:${LD_LIBRARY_PATH:-}" PYTHONPATH="$PWD/../.."
[[ $(cat ../../../../VERSION) == 3.38 && $(cat "$root/VERSION") == 3.38 ]]
cmp ../../../../src/aqua-sim-tg/model/aqua-sim-propagation.cc "$root/src/aqua-sim-tg/model/aqua-sim-propagation.cc"
mkdir -p build runs results
if [[ ! -e build/ap.so || channel.cpp -nt build/ap.so || run.sh -nt build/ap.so || "$lib/libns3.38-aqua-sim-tg-default.so" -nt build/ap.so ]]; then
    g++ -std=c++17 -O2 -fPIC -shared channel.cpp -I"$root/build/include" -L"$lib" \
        -Wl,--no-as-needed -lns3.38-{aqua-sim-tg,applications,internet,traffic-control,mobility,energy,network,stats,core}-default \
        -o "build/ap.$$.so"
    mv "build/ap.$$.so" build/ap.so
fi
exec "${DR_PYTHON:-$HOME/dqn-venv/bin/python}" -Bu "$@"
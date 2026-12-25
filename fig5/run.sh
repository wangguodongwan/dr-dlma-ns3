#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
root="${NS338_ROOT:-$HOME/dqn-338}"
python="${DR_PYTHON:-$HOME/dqn-venv/bin/python}"
lib="$root/build/lib"
export LD_LIBRARY_PATH="$lib:${LD_LIBRARY_PATH:-}" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
ulimit -c 0
[[ $(cat ../../../VERSION) == 3.38 && $(cat "$root/VERSION") == 3.38 ]]
cmp ../../../src/aqua-sim-tg/model/aqua-sim-propagation.cc "$root/src/aqua-sim-tg/model/aqua-sim-propagation.cc"
mkdir -p build runs results
if [[ ! -f build/fig5.so || channel.cpp -nt build/fig5.so || run.sh -nt build/fig5.so || "$lib/libns3.38-aqua-sim-tg-default.so" -nt build/fig5.so ]]; then
    g++ -std=c++17 -O2 -fPIC -shared channel.cpp -I"$root/build/include" -L"$lib" \
        -Wl,--no-as-needed -lns3.38-{aqua-sim-tg,applications,internet,traffic-control,mobility,energy,network,stats,core}-default \
        -o "build/fig5.$$.so"
    mv "build/fig5.$$.so" build/fig5.so
fi
if [[ ${1:-} == build ]]; then exit 0; fi
if [[ ${1:-} == report ]]; then shift; exec "$python" -Bu report.py "$@"; fi
exec "$python" -Bu experiment.py "$@"
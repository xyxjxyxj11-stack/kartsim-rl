#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
PY=../kartsim-gym/.venv/bin/python
D=$("$PY" -c "from kartsim_gym import runtime; print(runtime.workspace(('village_R01',),auto_setup=False).upstream.root/'kart-native/src')")
mkdir -p obj
if [[ $(uname -s) = Darwin ]]; then
  CXX=${CXX:-clang++}
  LIB=(-framework Accelerate)
else
  CXX=${CXX:-g++}
  LIB=(-lopenblas)
fi
C=(-I"$D" -std=c++17 -O3 -ffp-contract=off -fno-fast-math -Wall)
for n in driving_core driving_tires driving_contact driving_state world obstacles scene env rl; do
 if [ ! -e "obj/$n.o" ] || [ "$D/$n.cpp" -nt "obj/$n.o" ]; then
   "$CXX" "${C[@]}" -c "$D/$n.cpp" -o "obj/$n.o"
 fi
done
for name in "$@"; do
  if [[ ! "$name" =~ ^[a-zA-Z0-9_]+$ ]]; then exit 2; fi
  "$CXX" "${C[@]}" "src/$name.cpp" obj/*.o "${LIB[@]}" -o "$name"
done

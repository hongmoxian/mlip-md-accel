#!/bin/bash
set -e
while squeue -s -j 745642 -h -o '%i' | grep -Eq '^745642\.(12|13)$'; do sleep 8; done
test -x lmp-guard
i=0
for order in "graph off jet guard-off" "jet guard-off graph off" "off graph guard-off jet"; do
  i=$((i+1))
  for route in $order; do
    if [[ $route == guard-off ]]; then
      STO_GRAPH=guard-only bash -l test-guard.sh off "guard-off-$i"
    elif [[ $route == off ]]; then
      bash -l test.sh off "reference-off-$i"
    else
      bash -l test-guard.sh "$route" "guard-$route-$i"
    fi
  done
done
STO_GRAPH_AUDIT=1 bash -l test-guard.sh graph audit-guard
python3 validate.py audit-guard
bash -l profile-guard.sh graph prof-guard "$PWD/profile-xl.in"

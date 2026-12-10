#!/bin/bash
set -e
i=0
for order in "off graph jet" "jet off graph" "graph jet off"; do
 i=$((i+1))
 for route in $order; do
    bash -l test.sh "$route" "$route-r$i"
 done
done

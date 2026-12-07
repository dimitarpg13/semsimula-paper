#!/bin/zsh
# Step 0 scoring, after the calls SI1-SI6 were confirmed (2026-12-07); one model at a time.
cd /Users/dimitargueorguiev/git/ml/semsimula-paper/notebooks/conservative_arch/scaleup
for m in sr2-np-l8 l8-pmx-k16-np ff14; do
  /usr/bin/time -l /Users/dimitargueorguiev/.pyenv/versions/3.12.11/bin/python3 debug/structure_geometry.py \
    results/structure_geometry score $m > results/structure_geometry/score_$m.log 2>&1
done
echo done > results/structure_geometry/score_done.txt

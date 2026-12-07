#!/bin/zsh
# Part-of-speech-matched control, after the main scoring; one model at a time.
cd /Users/dimitargueorguiev/git/ml/semsimula-paper/notebooks/conservative_arch/scaleup
until [ -f results/structure_geometry/score_done.txt ]; do sleep 10; done
for m in sr2-np-l8 l8-pmx-k16-np ff14; do
  /usr/bin/time -l /Users/dimitargueorguiev/.pyenv/versions/3.12.11/bin/python3 debug/structure_geometry.py \
    results/structure_geometry score $m pairs=pairs_pos.npz > results/structure_geometry/score_pos_$m.log 2>&1
done
echo done > results/structure_geometry/score_pos_done.txt

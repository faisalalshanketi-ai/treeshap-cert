#!/bin/bash
# Supplementary experiments for one data set, run in sequence.  A mode that finished leaves a .done marker;
# an interrupted mode is restarted from scratch (its partial output is removed first).
# usage: bash run_all_extra.sh unsw /path/to/unsw      |  bash run_all_extra.sh cic2017 /path/to/cic_flows
DS=$1; P=$2; S=${DS%2017}
for MODE in milponly background configs partitions sensitivity rational protocols timing; do
  if [ "$MODE" = protocols ] && [ "$DS" != cic2017 ]; then continue; fi
  OUT=results/${S}_${MODE}.jsonl
  [ -f "$OUT.done" ] && continue
  rm -f "$OUT"
  echo "$(date) start $MODE" >> results/${S}_extra.log
  python3 run_extra.py $MODE --dataset $DS --path $P --out $OUT >> results/${S}_extra.log 2>&1 && touch "$OUT.done"
done
echo "$(date) all done" >> results/${S}_extra.log

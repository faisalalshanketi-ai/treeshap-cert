#!/bin/bash
# Reproduce every result of the article.  Each step is resumable or restartable: after an interruption
# (power cut, closed session) run the same command again and finished work is kept.
# usage: bash run_all.sh /path/to/unsw /path/to/cic_flows
set -e
UNSW=${1:?path to folder with UNSW_NB15_training-set.csv and UNSW_NB15_testing-set.csv}
CIC=${2:?path to folder with the eight CIC-IDS2017 GeneratedLabelledFlows CSV files}
mkdir -p results
python3 test_all.py                                    # validation suite (about 2 min)
python3 run_main.py --dataset unsw    --path "$UNSW" --out results/unsw_main.jsonl --milp_time 20
python3 run_main.py --dataset cic2017 --path "$CIC"  --out results/cic_main.jsonl  --milp_time 20
python3 run_extra.py scaling --out results/scaling.jsonl
bash run_all_extra.sh unsw    "$UNSW"
bash run_all_extra.sh cic2017 "$CIC"
python3 run_predcert.py --dataset unsw    --path "$UNSW" --main results/unsw_main.jsonl --out results/unsw_predcert.jsonl
python3 run_predcert.py --dataset cic2017 --path "$CIC"  --main results/cic_main.jsonl  --out results/cic_predcert.jsonl
python3 analyze_v5.py                                  # -> results/tables_v5.md, results/numbers_v5.json
python3 paper_tables.py && python3 figures_v5.py         # -> manuscript tables, results/fig*.png
python3 case_study.py "$UNSW"                               # -> results/case_study.json

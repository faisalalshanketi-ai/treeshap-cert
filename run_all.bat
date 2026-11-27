@echo off
REM Reproduce every result of the article on Windows (Anaconda prompt).  Rerun after an interruption;
REM the main runs resume where they stopped.
REM usage: run_all.bat C:\data\unsw C:\data\cic_flows
set UNSW=%1
set CIC=%2
if not exist results mkdir results
python test_all.py || exit /b 1
python run_main.py --dataset unsw    --path %UNSW% --out results\unsw_main.jsonl --milp_time 20 || exit /b 1
python run_main.py --dataset cic2017 --path %CIC%  --out results\cic_main.jsonl  --milp_time 20 || exit /b 1
python run_extra.py scaling --out results\scaling.jsonl || exit /b 1
for %%M in (milponly background configs partitions sensitivity rational timing) do (
  if not exist results\unsw_%%M.jsonl.done (
    if exist results\unsw_%%M.jsonl del results\unsw_%%M.jsonl
    python run_extra.py %%M --dataset unsw --path %UNSW% --out results\unsw_%%M.jsonl && type nul > results\unsw_%%M.jsonl.done
  )
  if not exist results\cic_%%M.jsonl.done (
    if exist results\cic_%%M.jsonl del results\cic_%%M.jsonl
    python run_extra.py %%M --dataset cic2017 --path %CIC% --out results\cic_%%M.jsonl && type nul > results\cic_%%M.jsonl.done
  )
)
if not exist results\cic_protocols.jsonl.done (
  python run_extra.py protocols --dataset cic2017 --path %CIC% --out results\cic_protocols.jsonl && type nul > results\cic_protocols.jsonl.done
)
python run_predcert.py --dataset unsw --path %UNSW% --main results\unsw_main.jsonl --out results\unsw_predcert.jsonl
python run_predcert.py --dataset cic2017 --path %CIC% --main results\cic_main.jsonl --out results\cic_predcert.jsonl
python analyze_v5.py
python paper_tables.py
python figures_v5.py
python case_study.py %UNSW%

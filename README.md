# Certifying Shapley-value attributions of tree ensembles

Code, raw results and scripts that reproduce every table and figure of the article
*Certifying Shapley-Value Attributions of Tree Ensembles over Input Sets: Complexity, Exact Decision and Application to Intrusion Detection*
(F. Alshanketi, Jazan University).

## One-command reproduction

```bash
pip install -r requirements.txt
bash run_all.sh /path/to/unsw /path/to/cic_flows          # Linux / macOS / Colab
run_all.bat C:\data\unsw C:\data\cic_flows                # Windows (Anaconda prompt)
```

Every step can be interrupted (power cut, closed Colab session) and restarted with the same command: the main runs
append one JSON line per (detector, alert, budget, threat) and skip finished lines; each supplementary mode leaves
a `.done` marker. No Docker, GPU or commercial solver is needed; the MILP solver is HiGHS, shipped with SciPy.
The full run takes about 6 hours on two CPU cores with 8 GB RAM.

To rebuild only the tables and figures from the shipped results: `python analyze_v5.py && python figures_v5.py`.

## Data

| Data set | Files | Source |
|---|---|---|
| UNSW-NB15 | `UNSW_NB15_training-set.csv`, `UNSW_NB15_testing-set.csv` (official partition) | https://research.unsw.edu.au/projects/unsw-nb15-dataset |
| CIC-IDS2017 | the eight `*.pcap_ISCX.csv` files of `GeneratedLabelledFlows` (they contain the timestamps needed for the chronological split) | https://www.unb.ca/cic/datasets/ids-2017.html |

## Protocol implemented

* UNSW-NB15: official training/testing partition; `proto`, `service`, `state` ordinal-encoded on training data.
* CIC-IDS2017: rows with missing or infinite values and duplicated rows removed per file; a proportional sample of
  400,000 flows; **chronological 70/30 split inside every (day, label) stream** (`data.py`, protocol `campaign`),
  so each attack campaign and each day's benign traffic trains on its first 70% and tests on its last 30%.
  Timestamps use a 12-hour clock without AM/PM; hours below 8 are afternoon hours. The per-day chronological and
  random splits are evaluated in `run_extra.py protocols`.
* The share of test rows whose full feature vector also occurs in the training data is stored in
  `results/*_main_meta.json` (`leak_exact_dup_test_in_train`).
* Detectors: XGBoost 100 trees, depth 4 (margin certified); random forest 50 trees, depth 6 (probability certified).
* 300 correctly detected malicious test flows per detector, stratified by attack category; background of 32 training rows.
* Budgets 1, 2, 5, 10, 20%; threats `box` (independent relative box) and `real` (realisable flows, `realizable.py`).

## Files

| File | Content |
|---|---|
| `treecert.py` | exact interventional TreeSHAP (closed form), threshold-cell oracle, grouped certificates, partitions, margin test, attack, exact MILP encoding (`MilpModel`), complete top-k decision (`exact_topk_decision`), exact rational re-verification |
| `realizable.py` | realisable perturbation model: primitive traffic quantities, derived features, enclosing box (Lemma 1), sampler |
| `data.py` | loading, cleaning, splitting protocols, leakage measurement, detectors |
| `run_main.py` | main experiment (Tables 2–9, Figures 1–2) |
| `run_extra.py` | `scaling`, `milponly`, `background`, `configs`, `partitions`, `sensitivity`, `rational`, `protocols` |
| `run_all_extra.sh` | supplementary modes in sequence |
| `run_predcert.py` | exact prediction-robustness decision for every main case, next to the explanation decision (Section 8.10, Table 12) |
| `analyze_v5.py`, `paper_tables.py`, `figures_v5.py` | all result tables (`results/tables_v5.md`, `results/numbers_v5.json`), the manuscript tables of Sections 8.7–8.8 and Appendix B, and Figures 1–3 |
| `case_study.py` | the analyst case study of Section 9 (`results/case_study.json`) |
| `test_all.py` | validation: agreement with the `shap` library and brute-force Shapley values, soundness, MILP = enumeration, Theorem 1 reduction, depth-2 algorithm of Proposition 3 |
| `results/` | every raw JSONL result, run metadata (software versions, split, metrics, category counts), tables, figures |

## Numerical exactness

Thresholds of both libraries are float32 values; cell witnesses are the thresholds themselves or the box
endpoints, so every evaluated input is exactly representable and reaches the same leaves as in the library.
`run_extra.py rational` recomputes per-tree certificates in exact rational arithmetic (`fractions.Fraction`)
and reports the largest deviation from the floating-point certificate.

## Environment

Python 3.13.18, numpy 2.5.3, scipy 1.18.1, pandas 3.0.5, scikit-learn 1.9.1, xgboost 2.1.4, shap 0.54.1,
matplotlib 3.11.2 (`requirements.txt`). Every random choice is seeded.

## Licence and citation

MIT licence. Please cite the article; `CITATION.cff` gives the software citation.

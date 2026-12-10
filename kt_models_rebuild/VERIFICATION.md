# Verification record

Checked on 16 November 2026 using Python 3.12.14 on CPU.

## Completed checks

- All 38 notebook code cells executed in order on the explicitly synthetic smoke profile, including tuning, multi-seed final training, calibration, common-target evaluation, stratification, failure screening, disagreement and operational exports.
- Notebook schema validation and syntax checks passed; delivery outputs and execution counts are cleared.
- Ten automated checks passed. They cover enumerated-HMM likelihood and sufficient statistics, a manual BKT update, causal feature timing, complete window target coverage, disjoint learner splits, temporal causality in both neural models, weighted cluster-bootstrap AUC, draft-question exclusions, live-model eligibility and the Streamlit answer flow.
- The Streamlit check opened a demo account, submitted an answer and checked that the pre-answer prediction and response were persisted in SQLite.
- Resume checks reused completed trial/final checkpoints and rejected changed input data.
- Online and offline inference agreed across short and long histories, including boundaries around the context limit. A changed question register was rejected.
- Generated performance and stratified error figures were visually checked.

## Runtime used

| Dependency | Tested version |
|---|---|
| NumPy | 2.3.5 |
| pandas | 2.2.3 |
| SciPy | 1.17.0 |
| scikit-learn | 1.8.0 |
| TensorFlow | 2.20.0 |
| Numba | 0.63.1 |
| Matplotlib | 3.10.8 |
| Streamlit | 1.67.0 |
| nbformat | 5.11.1 |

## Limits of these checks

Synthetic smoke scores check execution; they are not research findings. No full training run on the raw source dataset, GPU execution benchmark, real SFLA learner experiment or live deployment was performed. The larger search profiles require your data and computing budget. Neither a particular AUC nor improved learner outcomes is guaranteed.

The supplied bank contains the existing 27 approved practice items and 63 new draft items. New items, assessment forms, taxonomy additions and prerequisites need curriculum review before real use. The local SQLite app is a research prototype.

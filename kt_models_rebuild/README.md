# Rebuilt KT comparison and SFLA Learning Studio

Start with `kt_models_rebuilt.ipynb`. It contains the implementation and a step-by-step experiment, not just calls into a hidden training script. `kt_engine.py` contains the same implementation for the Streamlit app and automated checks.

This is a new experiment for **BKT, DKT and SAKT**. It does not guarantee a particular AUC or a global optimum. The notebook searches a defined validation budget, retains standard baselines, and reports the selected variants honestly. Real results are produced when you run your data.

## Install and open

Use Python 3.11 or 3.12 in a new environment. Keep all extracted files together.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m jupyter lab kt_models_rebuilt.ipynb
```

On Windows activate with `.venv\Scripts\activate` instead. Select this environment as the notebook kernel. If you install packages from inside a running notebook, use `%pip`, then restart its kernel.

First run the notebook unchanged with `RUN_PROFILE = "smoke"`. This explicitly generates synthetic responses, uses small networks, and checks that the pipeline executes. **Smoke scores are not findings about your source dataset or SFLA learners.**

For your real experiment, change `RUN_PROFILE` to `"standard"`, set `SOURCE_ROOT` to your existing repository folder and check `cfg.interaction_path` and `cfg.question_path`.

Supported input layouts:

- Your existing single `train.csv` plus `questions.csv`, with user, question, correctness, timestamp, tags and part fields.
- Official per-learner KT1 CSVs: set `interaction_path` to the learner folder, and `question_path` to the question metadata containing `correct_answer`.
- SFLA exports with `learner_id,item_id,actual,timestamp,data_origin`, plus the SFLA question bank as metadata.

The loader records the detected format and data fingerprint. It does not download a dataset or access Kaggle credentials. Missing real files cause an error, not an automatic switch to generated data.

## Search budgets and running time

| Profile | Learners | Neural configurations per family | Maximum epochs | Final neural seeds |
|---|---:|---:|---:|---:|
| smoke | 100 synthetic | 2 | 2 | 2 |
| standard | 20,000 by default | 6 | 25 | 3 |
| thorough | 20,000 by default | 14 | 40 | 5 |

`standard` and especially `thorough` are substantial experiments. A GPU is recommended. Exact sliding-history validation and test evaluation are more expensive than scoring only a final window. Neural window tensors are generated in batches, but the sampled table, BKT fitting data and cross-fitting features still grow with the sample; allow several gigabytes of RAM. Reduce `cfg.batch_size` if GPU memory runs out, or begin with fewer learners if system RAM is limited. Larger samples, more configurations and more epochs can be tried in separate runs; they are not guaranteed to help.

To resume, set `RESUME_RUN` to the run directory printed earlier and keep the same configuration and input files. The notebook checks fingerprints, reuses completed neural trials and final fits, and reruns unfinished work. BKT response-layer cross-fitting and calibration/evaluation may be recomputed. Interrupted training restarts that trial; it does not restore the optimiser mid-epoch.

## What was changed

### BKT

- A self-contained forward-backward expectation-maximisation implementation; no pyBKT build is required.
- Standard BKT, forgetting, training-derived item-difficulty groups, and item-specific emission variants.
- Several random initialisations, shrinkage and ordered emissions.
- An optional **BKT plus item/ability response layer**, trained using out-of-fold BKT predictions and item statistics. This is explicitly an enhanced composite, not ordinary four-parameter BKT.

One primary skill is used for the latent BKT update. Multiple tags are not turned into multiple copies of the same response.

### DKT and SAKT

- Standard skill-based comparison configurations.
- Question-aware variants using question ID, part/topic, pooled skill tags, and strictly prior personal response summaries.
- Training windows covering every eligible next-response target, with warm-up overlap and no repeated loss targets.
- A search over 200/400-interaction contexts, capacity, dropout and learning rate in the real profiles.
- Exact validation-AUC checkpoint selection, causal attention and padding masks, multi-seed final training, and saved weights plus metadata.

The SAKT checks change future response bits and assert that earlier predictions remain unchanged. Current answer choice and current response time are not prediction inputs. Personal success rates and recent-answer features stop before the target answer.

## Evaluation protocol

The default learner split is **70% training, 5% tuning, 5% calibration, 20% test**. Learners never overlap between groups. For 20,000 learners this is 14,000 / 1,000 / 1,000 / 4,000.

1. Select each model family's variant using tuning learners. The neural search uses seed 42; final models use the configured multiple seeds.
2. Freeze configuration and epoch choices. Refit on training plus tuning learners.
3. Split the separate calibration learners into two groups. Fit a monotonic probability calibrator on one; choose raw versus calibrated probabilities and the Youden threshold on the other.
4. Freeze these decisions before reporting test results.

The common test set contains **all question responses after each learner's first response**, rather than just their final 100 interactions. Every model is scored on the same event keys. BKT retains its full skill history; neural models use a bounded recent history plus causal summaries of the full prior history. Matching targets does not make their internal histories identical.

This sampling/split/evaluation protocol differs from your previous saved 219,214-target comparison. New AUCs are not a controlled numerical replacement for the old table. Previously inspected data are not a wholly new independent validation population. A separate cohort or dataset is needed for stronger confirmation.

The protocol assumes a completed answer becomes available before the next question, matching this SFLA app. It does not reproduce a competition API that releases multiple answers together after a question bundle. Confirm the response-release assumption before comparing against bundle-based competition results.

Changing a classification threshold does not improve AUC. A positive-slope monotonic calibrator also preserves the ranking used by AUC; its purpose is probability quality.

Outputs include AUC, average precision, accuracy, balanced accuracy, precision, recall, F1, error rates, Brier score, log loss, calibration error and reliability diagrams. Paired 95% intervals resample whole learners. These intervals condition on the fitted models; variation between training seeds is reported separately.

## Stratified and failure analysis

The notebook examines history length, training skill frequency, training item frequency, and training-derived item difficulty. Rare skills are at or below the 25th percentile of **training** skill counts; unseen skills have a separate group.

The default failure screen requires at least 30 learners, 500 interactions and both outcomes, plus an AUC decrease of at least 0.03 relative to that model's overall AUC. These are exploratory screening criteria, not causal tests or proof of demographic fairness. The deliberately relaxed smoke criteria only exercise the code.

Additional exports cover false positives/negatives by stratum, confident mistakes, calibration, model disagreement, previous-response noise sensitivity and inference latency. Test findings are reported without retuning the model against them. Application guardrails are generated from the calibration decision group, not optimised on test outcomes.

Look in the printed run directory for:

- `validation_search_summary.csv`, `learner_split_ledger.csv`, `input_fingerprint.json`.
- `metadata.json`, final `.weights.h5` files and `inference_probe.json`.
- `test/overall_metrics.csv`, `paired_model_differences.csv`, `coverage.csv`, `seed_metrics.csv`.
- `test/stratified_metrics.csv`, `failure_modes.csv`, `confident_error_examples.csv`.
- `test/reliability_bins.csv`, `model_disagreement.csv`, `common_predictions.csv` and figures.
- `operational/previous_response_noise_sensitivity.csv`, `inference_latency.csv`.
- `analysis_to_sfla_design.json` for engineering proposals and their evidence stage.

## Start the SFLA app

```bash
python -m streamlit run sfla_app.py
```

The app includes diagnostic topic coverage, prerequisite support, question difficulty, review, explanations, mastery estimates, progress, learner accounts with hashed PINs, personal exports and protected research export. It starts with clearly labelled model starting assumptions. It does not use source-domain neural weights as if they were SFLA models.

The supplied bank has **90 items**: your original 27 approved project questions and **63 new draft items**. New questions and pre/post forms are excluded until reviewed. KC10-KC12 propose matrix operations, linear systems and vectors/linear transformations; confirm these mappings against your module before enabling them. The proposed prerequisite graph also needs curriculum review. `data/question_review_key.csv` includes the answers and explanations.

Review each new question, its distractors, answer, explanation, difficulty, skill mapping and assessment role. Change `review_status` to `approved` only after review. Use a new `item_id` for substantive content changes. Editing content invalidates compatibility with an older trained model.

To configure research access, set `SFLA_ADMIN_PASSWORD` in your environment or `admin_password` in Streamlit secrets. Learner exports are restricted to the signed-in learner. Demo IDs always remain labelled DEMO. For an appropriately arranged real study, set `SFLA_DATA_ORIGIN=REAL` before creating participant accounts and define `SFLA_STUDY_ID`. The local SQLite database is a prototype storage mechanism, not a complete production data-governance system.

## Train models on real SFLA responses

Export study responses through the protected Research tab. The last notebook section has an optional `TARGET_RESPONSES` setting. It runs the same three-family pipeline with `domain="sfla"` and the SFLA register, excluding DEMO records and assessment-phase responses. Source embeddings are not copied across taxonomies.

For smaller target studies the example uses 60% / 15% / 15% / 10% learner groups. Configure a split suitable for the data and study design. Runtime eligibility checks require real SFLA records, at least 50 final-training learners, 15 calibration-decision learners and 200 calibration-decision targets. These are technical guardrails, not a sample-size justification. Supported history strata additionally require enough local evidence; the app can continue falling back when that evidence is missing.

Set `SFLA_MODEL_RUN` to the completed SFLA run folder and restart Streamlit. The app checks its saved inference probe and question fingerprints. Validated local calibration, history-stratum support and disagreement inform routing; otherwise the interpretable fallback remains active. Candidate prediction snapshots are stored before each answer.

Pre/post activities become available when their distinct draft forms are reviewed and approved. `evaluate_learning_changes()` produces observed paired score changes from real records. Comparable forms and a planned controlled study are needed to attribute changes to the platform. AUC alone cannot demonstrate better learning.

## Verification

```bash
python -m unittest discover -s tests
```

The supplied checks cover HMM likelihood/sufficient statistics, manual BKT updates, prefix-feature timing, complete target coverage, neural temporal causality, cluster-bootstrap calculations and the question register. The implementation was also exercised end-to-end on synthetic data and through the Streamlit answer flow. No full run on your raw source dataset or real SFLA learner study has been performed here.

## Method references

- Corbett and Anderson, *Knowledge tracing*, https://doi.org/10.1007/BF01099821
- Khajah, Lindsey and Mozer, *How deep is knowledge tracing?*, https://home.cs.colorado.edu/~mozer/Research/Selected%20Publications/reprints/KhajahLindseyMozer2016.pdf
- Piech et al., *Deep knowledge tracing*, https://proceedings.neurips.cc/paper/2015/hash/bac9162b47c56fc8a4d2a519803d51b3-Abstract.html
- Pandey and Karypis, *A self-attentive model for knowledge tracing*, https://arxiv.org/abs/1907.06837
- Liu et al., *pyKT*, https://proceedings.neurips.cc/paper_files/paper/2022/hash/75ca2b23d9794f02a92449af65a57556-Abstract-Datasets_and_Benchmarks.html
- Liu et al., *simpleKT*, https://arxiv.org/abs/2302.06881
- Practical deployment analysis, https://educationaldatamining.org/EDM2025/proceedings/2025.EDM.industry-papers.46/index.html

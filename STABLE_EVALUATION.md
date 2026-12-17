# Retrospective distribution-matched architecture evaluation

Use this update to compare classification under stable marginal distributions, not to claim future forecasting accuracy. The fixed manifest contains all 77,574 operations in the original train/tune/calibration partitions. Original chronological test and purged rows are excluded. Work orders are indivisible, assignments are selected by class/division/work center/calendar-quarter distribution balance only, not predictions. The retrospective holdout is newly assigned from previously explored data; it is not a pristine external test.

All history features in this mode use only stable training rows completed before the query week. All preprocessing is fit on stable training rows. Random group assignment across dates means model parameters may have seen observations dated later than a held-out operation: this is intentional retrospective evaluation, not temporal deployment simulation. Actual completion proxies confirmation availability, as in the original project.

## Install
Unzip `maintenance_stable_classifier.zip` into a separate folder, or copy the Python modules and stable_manifest.csv.gz to your existing maintenance_temporal_lstm project. Keep data, caches, old outputs, and virtual environment. No new dependencies. Run `python -m unittest -v test_temporal test_stable`.

## First: classifier-only experiment
From your existing project folder (after copying the update):

```bash
python -u train_temporal.py \
  --cache results_temporal_lstm_v3/consolidated.csv.gz \
  --embedding-cache embedding_cache \
  --output results_stable_classifier \
  --split-manifest stable_manifest.csv.gz \
  --encoder minilm --threads 4 --batch-size 256 \
  --cutoffs 2026-06-16 2026-09-02 2026-09-22 \
  --bounds 2 10 --weeks 8 --history-mode train_only \
  --classifier-epochs 30 --arms lstm --classifier-only \
  --gate-variants natural mild balanced ordinal_natural ordinal_balanced
```

Use `--data data` instead of `--cache ...` if the original consolidated CSV is missing. The program checks that row IDs and groups match the fixed manifest, and refuses mismatches. Cache keys may change because original chronological test rows are excluded. If output exists and is nonempty choose a new output folder.

Five gate experiments: natural multiclass, mildly balanced multiclass (0.25), original balance (0.5), ordinal natural, ordinal balanced (0.5). Ordinal models learn cumulative probabilities P(Y>short), P(Y>medium) using ordered logits. Sampling prior correction is applied in balanced variants, as before. All preserve the hybrid encoder. Select by validation macro F1, inspect class recalls, confusion matrices, calibration performance and long recognition; majority baseline is included. Calibration is a secondary diagnostic, not independent if used to select. No test predictions unless explicitly requested. `--evaluate-test` in classifier-only mode evaluates only the selected gate on the retrospective test. Do not use test to choose the classifier.

## Second: full architecture with selected classifier
After choosing a gate on validation, run the same command without `--classifier-only` and without `--gate-variants`, with a new output folder. For example, if ordinal_balanced wins, use `--classifier-loss ordinal --balance-strength 0.5`; if natural wins, use `--classifier-loss multiclass --balance-strength 0`. Set global/specialist/classifier epochs as in the original experiment. The global model and independent specialists are trained from scratch on the same stable training split; previous checkpoints cannot be reused for an independent holdout. Final holdout only after freezing decisions; compare to global regressor and median baseline on identical rows. The periodic retraining policy must separately be validated using chronological rolling backtests with confirmation cutoffs. No claim that retraining solves drift is made.

## Outputs
classifier_comparison.csv, classification.csv, confusion.csv, classifier_by_group.csv, majority_baseline.csv, training_curves.csv, classifier_summary.json, and individual prediction files/checkpoints. `stable_split_audit.csv` documents the actual assignment. `stable_split.py` can reproduce it from the original manifest with default seed 42.

## Verification
Six software tests passed using synthetic inputs and offline LSA embeddings. The actual consolidated CSV row IDs were checked against the fixed manifest (77,574 operations). Full MiniLM training on real data was not run here. 

# Maintenance workload prediction — MLP–LSTM release

**Release:** final retrospective MLP–LSTM, mild-balanced classifier, soft routing  
**Target:** SAP `Travail réel` in person-hours per operation (not elapsed duration).  
**Model directory:** `results_stable_lstm_final/`  
**Status:** trained research prototype with completed retrospective test; integration adapter provided separately. Not a production-certified future forecasting model.

## 1. Executive results

The released model was trained on 50,218 eligible operations, selected on 11,757 validation operations, checked on 7,939 calibration operations, and evaluated on 7,660 retrospective held-out operations.

- Test MAE **1.067589 h** (64.06 person-minutes); RMSE **4.684951 h**; WAPE **31.530810%**.
- Median absolute error **0.079143 h** (4.75 person-minutes); R² **0.588882**.
- Test accuracy **91.2663%** and macro F1 **85.2272%** for the gate; validation accuracy 91.3583%, macro F1 84.9832%.
- 61.18% lower test MAE than the training median baseline (2.750446 h).
- 76.9582% of retrospective test predictions within ±25% of actual workload (recomputed from saved predictions; not the selection criterion).
- Original chronological MLP–LSTM test: MAE 2.697053 h, WAPE 116.091581%; worse than its median baseline (2.292331 h). Do not conceal this result.

The new test is **retrospective interpolation** on matched distributions, not a simulation of forecasting the future. Work orders do not cross partitions. The original chronological test is excluded from the fixed retrospective manifest. Some held-out operations predate training operations, and the pre-test cohort had been explored in earlier experiments. Consequently, this is not a pristine external test. Do not compare the 1.068 h directly with chronological CatBoost scores as proof of superiority.

## 2. Model architecture and inputs

The three text channels (operation description, OT description, technical context) are separately encoded by frozen `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`. Each yields 384 normalized features, with max sequence length 128. Explicit time expressions are removed from the descriptions. The technical channel contains technical location, work center, order type and activity type. No Gamme lookup is implemented.

The released checkpoint configuration has 10 categorical fields (8 source categories plus location hierarchy levels 2 and 3), 152 numeric inputs including missingness indicators, and three 384-dimensional text vectors. Each text vector is projected to 64 dimensions. Categorical values receive trainable embeddings (unknown values map to 0); numeric features are median-imputed, standardized and clipped. The static MLP uses 256 and 128 hidden units.

The temporal branch receives 8 complete preceding weeks × 20 features, 10 at division/work-center level and 10 at division level: log counts of operations and OTs, log mean and median actual workload, short/medium/long fractions, log operations per OT, log mean team size, and observed-week mask. Actual work appears only for eligible historical completed operations, never as a current-operation feature. Missing weeks are masked/zeroed. LSTM hidden size is 64. Fusion: static 128 + temporal 64 → 128 → 64.

Global regression pretraining uses Smooth L1 loss on log1p(actual_work_h); AdamW learning rate 0.001. Three independent specialist models copy global weights, freeze non-head parameters for 3 epochs, then fine-tune with LR 0.0003. Categories: short ≤2 h; medium >2 and ≤10 h; long >10 h. Predictions are transformed back with expm1 and constrained to their category ranges. Separate classifier uses cross-entropy, mild balanced sampling 0.25 (153 short, 67 medium, 36 long per 256-operation batch) and correction for sampled vs training class priors. No synthetic samples.

The final prediction is `P(short)*short_hours + P(medium)*medium_hours + P(long)*long_hours`. Soft routing was selected by validation score (average of global WAPE and unweighted mean WAPE across occupied workload bands). Hard routing uses only the argmax specialist. Oracle uses actual class, hence is diagnostic only. Global model is a control/pretraining artifact, not required for soft inference.

Excluded from input: original SAP planned `Travail`, planned duration, current operation's `Travail réel`, actual execution dates, future outcomes, Gamme. The model assumes static inputs represent information available at OT creation.

## 3. Quick start for integration

**No, a new user does not need to retrain to predict.** Use the existing model weights and exact preprocessing artifacts. Retraining is only needed when no compatible model exists or when updating the model with newer confirmed observations.

The supplied archive already contains trained checkpoints and transforms. It does **not** contain an independent prediction CLI or a packaged historical feature store. This handover provides `predict_workload.py` as an additional adapter; copy it next to `train_temporal.py`. It reads normalized operation CSV and an eligible historical data source, reconstructs the saved feature transformations, and runs the trained soft-routing network without optimizing any weights. The historical context must be supplied at prediction time.

### 3.1 Environment

From the extracted project directory:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-minilm.txt
```

Windows PowerShell: `.venv\\Scripts\\Activate.ps1`. The recorded training versions were PyTorch 2.2.2, transformers 4.40.2, sentence-transformers 2.7.0, scikit-learn 1.10.0 (as reported in summary.json). Match the original training environment for joblib compatibility, including scikit-learn and NumPy; verify with `python -m pip freeze` on the original machine and retain a lockfile. The supplied requirements use broad version ranges for several libraries, not a complete reproducibility lock. If the exact reported version cannot be installed, rebuild/validate preprocessing under a compatible environment before release; do not silently ignore version warnings. MiniLM downloads pretrained weights on first use unless already cached; an offline deployment must provision those weights. The small encoder joblib files are configuration only, not full transformer weights.

### 3.2 Required files

Keep the project Python modules and requirements, plus:

```text
results_stable_lstm_final/
  lstm_classifier.pt
  lstm_short.pt
  lstm_medium.pt
  lstm_long.pt
  lstm_global.pt                 # optional for soft inference, needed for audit/control
  preprocessing.joblib
  history_scaler.joblib
  encoder_description.joblib
  encoder_order.joblib
  encoder_technical_context.joblib
  summary.json
  split_manifest.csv.gz          # audit and exact training-only replay
```

Do not mix model checkpoints or transforms from different experiments. Load only trusted artifacts: joblib/pickle may execute code. The original zip also contains raw SAP Excel data and operation-level results; treat them as confidential and distribute only under appropriate access controls.

### 3.3 New operations: normalized CSV contract

One row per operation. Include all columns below. Use UTF-8 CSV, headers exactly as shown, preserve IDs as strings, and use ISO YYYY-MM-DD dates. Blank optional text/categorical values are allowed; division, OT, operation, positive team size and query date are required by the adapter.

| Column | SAP source / meaning |
|---|---|
| division | `Divis. planification` (or authoritative OT planning division) |
| ot | `Ordre` |
| operation | `Opération`, zero-padded to four characters |
| description | `Désignation opération` |
| ot_description | OT `Désignation` (join on division and Ordre) |
| location | `Poste technique` |
| center | `Poste de travail` |
| priority | `Priorité` |
| order_type | operation `Type d'ordre` |
| control_key | `Clé de pilotage` |
| work_type | OT `Type de travail` |
| ot_type | OT `Type d'ordre` |
| main_center | OT `Poste travail princ.` |
| team_size | `Nombre`, positive, numeric |
| query_day | OT creation date (`Créé le`); same date across the OT |

Example (illustrative, no actual outcome needed):

```csv
division,ot,operation,description,ot_description,location,center,priority,order_type,control_key,work_type,ot_type,main_center,team_size,query_day
KS02,NEW001,0010,Remplacement roulement,Révision pompe,KS02-A-B,M-UB-EL,2,ZCOR,,,,M-UB-EL,2,2026-12-17
```

The integration layer must join the operation and OT exports before sending this file. Current adapter accepts CSV, not arbitrary Excel or JSON inputs. Use the existing `sap.py` loader to consolidate SAP exports (or implement equivalent normalization). No `Travail réel`, planned `Travail` or execution timestamps are required for new operation inference. IDs are returned for joining predictions back to SAP; they are not model predictors.

### 3.4 Historical data for the LSTM

Supply a consolidated historical CSV or CSV.GZ created by the existing SAP loader. The source must contain eligible past operations, with `division`, `ot`, `operation`, `row_id`, `group`, `center`, `team_size`, `created`, `actual_start`, `actual_finish`, `actual_work_h`, `confirmed` and the normalized SAP fields. The adapter uses `annotate` and `eligible`; confirmed positive actual work, valid dates, creation before execution and positive crew size are required. The model uses the last completion date of each OT as availability proxy. Keep full OT snapshots for this calculation; do not split an OT arbitrarily across exports. Never use confirmation data not actually known at prediction time. New OTs must be disjoint from historical groups.

For SAP Excel exports, place source workbooks in `data/` (operation sheets identified by Ordre, Opération, Durée normale; OT sheets by Ordre, Créé le; work-center sheets optional). Example export conversion, from project root:

```bash
python -c "from pathlib import Path; from sap import load; p=Path('history_export'); p.mkdir(exist_ok=True); load(Path('data'),p)"
```

This writes `history_export/consolidated.csv.gz` and audits. SAP history columns include `Travail réel`, `Unité de charge`, `Statut système`, actual start/finish date AND time, `Nombre`, OT `Créé le`, and the identifiers. `CONF` present and `CSUP` absent is the confirmation filter; recognized hour/minute/second units are converted to hours. Invalid keys and conflicting duplicate rows are quarantined. Source data in the delivered zip includes KS02, KD01 and KM01 operations and additional order workbooks; the retrospective model actually evaluates KS02, KD01 and KM01. Use authoritative planning division and inspect audits.

For exact retrospective training-history reconstruction, restrict the historical file to the released training IDs with `--history-manifest results_stable_lstm_final/split_manifest.csv.gz`. For actual new operations, omit this flag and supply updated confirmed past history (an operational adaptation not yet prospectively validated). Missing weeks are masked; inspect coverage rather than treating missing history as a normal full history. A frozen checkpoint does not learn from history updates; only its features change.

### 3.5 Run inference

```bash
python predict_workload.py \\
  --operations new_operations.csv \\
  --history history_export/consolidated.csv.gz \\
  --model-dir results_stable_lstm_final \\
  --output predictions.json \\
  --threads 4
```

Use `--output predictions.csv` for CSV output. No epochs, no optimizer, no training. Example output shape (illustrative values):

```json
[
  {
    "row_id": "KS02|NEW001|0010",
    "division": "KS02",
    "ot": "NEW001",
    "operation": "0010",
    "query_day": "2026-12-17",
    "predicted_work_h": 3.65,
    "predicted_class": "medium",
    "short_probability": 0.2,
    "medium_probability": 0.7,
    "long_probability": 0.1,
    "short_expert_h": 1.0,
    "medium_expert_h": 3.5,
    "long_expert_h": 10.0,
    "observed_center_weeks": 6,
    "observed_division_weeks": 8
  }
]
```

`predicted_work_h` is the estimated total person-hours of the operation. It is not the crew's elapsed duration. Dividing by workers approximates elapsed work only if workers contribute equally and simultaneously. Class probability is not a calibrated prediction interval. Review low history coverage, unseen equipment/text and long jobs before planning.

### 3.6 Verification and limitations of the adapter

The adapter was added during handover; it was not part of the original training zip. Syntax compilation and a smoke test loading actual released gate/specialist weights, saved tabular/history scalers, and synthetic 384-dimensional embeddings passed. A scikit-learn version mismatch warning occurred in the smoke-test runtime (1.8.0 vs saved 1.10.0). Real MiniLM inference and the full historical Excel-to-prediction path were not executed in that runtime. Before production acceptance, run the adapter with genuine MiniLM, a matched environment, complete historical data, and held-out operations; reproduce saved predictions using the training-only manifest and check numerical agreement. The saved test prediction CSV itself was verified: weighted expert outputs match saved soft predictions within 0.0000033 h. Do not interpret the synthetic smoke test as predictive accuracy evidence.

## 4. Reproduce training / retrain when needed

For the delivered retrospective benchmark (no dependency on the original user's absolute Desktop paths; raw workbooks are in the zip):

```bash
python -u train_temporal.py \\
  --data data \\
  --embedding-cache embedding_cache \\
  --output results_stable_lstm_reproduced \\
  --split-manifest stable_manifest.csv.gz \\
  --encoder minilm --threads 4 --batch-size 256 \\
  --cutoffs 2026-06-16 2026-09-02 2026-09-22 \\
  --bounds 2 10 --weeks 8 --history-mode train_only \\
  --pretrain-epochs 30 --epochs 20 --classifier-epochs 30 \\
  --freeze-epochs 3 --balance-strength 0.25 \\
  --classifier-loss multiclass --arms lstm --evaluate-test
```

Use a new empty output folder. The fixed manifest rejects mismatched rows; do not use it with newly appended data. An existing consolidated CSV can replace `--data data` via `--cache path/to/consolidated.csv.gz`. The uploaded archive does not contain the original consolidated cache; regenerate it from the raw SAP data. Embedding cache can be rebuilt. Configuration: seed 42, early stopping patience 6, dropout 0.15, weight decay 0.0001, hidden 64. Training run recorded 1015.264 seconds (machine-specific). The gate-only comparison uses `--classifier-only --gate-variants natural mild balanced ordinal_natural ordinal_balanced` with the same fixed manifest and a new output directory; omit `--evaluate-test` for model selection.

For future model refresh, append and deduplicate confirmed history, choose new chronological cutoffs with labels available at each cutoff, omit `--split-manifest`, train a new version in a separate directory and validate using chronological rolling backtests. There is no implemented automatic retraining service or incremental `update` CLI. Do not overwrite the released version or repeatedly tune on test results. Retain prior model for rollback; monitor MAE/WAPE, per-class recall, novelty and drift on subsequent confirmed labels. Promote only after improving agreed deployment criteria. Periodic retraining is proposed, not established as a fix for temporal shift.

## 5. Benchmark results (complete release summary)

All hours below are person-hours. `tune` = validation. `calibration` is an intermediate diagnostic partition, not probability calibration. WAPE = 100×sum absolute errors/sum actual workload. MAPE = average absolute percentage error. Bias = mean(predicted−actual). `within_tolerance_pct` uses |error| ≤ max(0.25 h, 20% of actual), not ±25%. Test evaluation only scores validation-selected route and global median; no alternate-route/oracle test scores were reported.

### 5.1 Dataset counts and eligibility

| filter | before | remaining | removed |
| --- | --- | --- | --- |
| confirmed | 200485 | 156868 | 43617 |
| positive_actual_work | 156868 | 155206 | 1662 |
| valid_execution_dates | 155206 | 155206 | 0 |
| known_creation_before_execution | 155206 | 134112 | 21094 |
| known_completion | 134112 | 134112 | 0 |
| valid_team | 134112 | 133565 | 547 |


Eligible 133,565 rows before chronological purging; original chronological splits 53,176 train / 17,895 tune / 6,503 calibration / 13,633 test. 42,358 purged; 77,574 pre-test rows reassigned by the fixed grouped manifest.


| split | class | size | min | median | mean | max |
| --- | --- | --- | --- | --- | --- | --- |
| calibration | 0 | 5522 | 0.100000 | 0.900000 | 0.826367 | 2.000000 |
| calibration | 1 | 1845 | 2.100000 | 4.000000 | 5.043144 | 10.000000 |
| calibration | 2 | 572 | 10.200000 | 16.000000 | 21.194406 | 120.500000 |
| test | 0 | 5171 | 0.100000 | 0.900000 | 0.855876 | 2.000000 |
| test | 1 | 1910 | 2.100000 | 4.000000 | 4.974948 | 10.000000 |
| test | 2 | 579 | 10.500000 | 16.000000 | 20.738860 | 143.000000 |
| train | 0 | 34559 | 0.016667 | 0.900000 | 0.861797 | 2.000000 |
| train | 1 | 11930 | 2.100000 | 4.000000 | 5.055008 | 10.000000 |
| train | 2 | 3729 | 10.200000 | 16.000000 | 20.978278 | 600.500000 |
| tune | 0 | 8088 | 0.016667 | 0.900000 | 0.855968 | 2.000000 |
| tune | 1 | 2790 | 2.100000 | 4.000000 | 4.929032 | 10.000000 |
| tune | 2 | 879 | 10.500000 | 15.000000 | 19.954266 | 122.000000 |


### 5.2 All release overall regression metrics


| arm | split | method | n | mae | rmse | median_ae | wape_pct | mape_pct | median_ape_pct | bias | r2 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| lstm | tune | hard | 11757 | 1.088961 | 4.469071 | 0.061989 | 33.502450 | 28.969998 | 5.657622 | -0.037947 | 0.557925 |
| lstm | tune | soft | 11757 | 1.081805 | 4.442557 | 0.072069 | 33.282286 | 29.066777 | 6.493804 | -0.052133 | 0.563155 |
| lstm | tune | oracle | 11757 | 0.766428 | 3.908518 | 0.056396 | 23.579538 | 14.673359 | 5.235541 | -0.192853 | 0.661868 |
| lstm | tune | global | 11757 | 1.117521 | 4.548950 | 0.099847 | 34.381111 | 28.152338 | 10.568984 | -0.360859 | 0.541981 |
| global_median | tune | median | 11757 | 2.630699 | 7.088262 | 0.800000 | 80.934819 | 127.478859 | 66.666667 | -2.250393 | -0.112093 |
| category_median_oracle | tune | oracle | 11757 | 1.161311 | 4.591403 | 0.400000 | 35.728329 | 100.262265 | 28.571427 | -0.485810 | 0.533392 |
| lstm | calibration | hard | 7939 | 1.139896 | 4.841150 | 0.068745 | 34.818325 | 36.435181 | 6.262398 | -0.080827 | 0.534980 |
| lstm | calibration | soft | 7939 | 1.129941 | 4.804366 | 0.076845 | 34.514266 | 36.417817 | 6.968189 | -0.097427 | 0.542019 |
| lstm | calibration | oracle | 7939 | 0.770846 | 4.046656 | 0.062913 | 23.545629 | 16.528929 | 5.447835 | -0.256286 | 0.675087 |
| lstm | calibration | global | 7939 | 1.159419 | 4.855140 | 0.097476 | 35.414683 | 36.729951 | 10.681260 | -0.363646 | 0.532288 |
| global_median | calibration | median | 7939 | 2.674997 | 7.454509 | 0.750000 | 81.708284 | 123.216856 | 66.666667 | -2.273838 | -0.102587 |
| category_median_oracle | calibration | oracle | 7939 | 1.229550 | 4.956578 | 0.400000 | 37.556847 | 96.687716 | 28.888889 | -0.565462 | 0.512540 |
| lstm | test | soft | 7660 | 1.067589 | 4.684951 | 0.079143 | 31.530810 | 23.221388 | 6.259387 | -0.078925 | 0.588882 |
| global_median | test | median | 7660 | 2.750446 | 7.686376 | 0.800000 | 81.233320 | 119.268964 | 66.666667 | -2.385859 | -0.106622 |


### 5.3 Additional overall regression metrics


| arm | split | method | actual_mean | predicted_mean | actual_median | predicted_median | actual_total | predicted_total | within_10_pct | within_20_pct | within_30_pct | within_tolerance_pct | under_pct | over_pct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| lstm | tune | hard | 3.250393 | 3.212446 | 1.000000 | 1.036972 | 38214.866668 | 37768.726105 | 61.172068 | 74.287658 | 81.381305 | 79.544101 | 34.328485 | 63.026282 |
| lstm | tune | soft | 3.250393 | 3.198259 | 1.000000 | 1.045283 | 38214.866668 | 37601.933832 | 58.314196 | 71.795526 | 79.518585 | 77.094497 | 33.129200 | 66.870800 |
| lstm | tune | oracle | 3.250393 | 3.057540 | 1.000000 | 1.037840 | 38214.866668 | 35947.499369 | 64.310623 | 78.880667 | 86.289019 | 84.264693 | 35.281109 | 61.495279 |
| lstm | tune | global | 3.250393 | 2.889534 | 1.000000 | 1.041918 | 38214.866668 | 33972.247981 | 48.396700 | 68.631454 | 78.744578 | 76.788296 | 36.174194 | 63.825806 |
| global_median | tune | median | 3.250393 | 1.000000 | 1.000000 | 1.000000 | 38214.866668 | 11757.000000 | 20.379348 | 30.815684 | 34.183890 | 33.290805 | 47.350515 | 36.012588 |
| category_median_oracle | tune | oracle | 3.250393 | 2.764583 | 1.000000 | 0.900000 | 38214.866668 | 32503.199807 | 18.440078 | 46.219274 | 51.229055 | 47.733265 | 45.326189 | 37.330952 |
| lstm | calibration | hard | 3.273838 | 3.193011 | 1.000000 | 1.035286 | 25991.000005 | 25349.316794 | 60.297267 | 72.124953 | 80.476130 | 78.561532 | 35.205945 | 62.955032 |
| lstm | calibration | soft | 3.273838 | 3.176411 | 1.000000 | 1.044224 | 25991.000005 | 25217.526137 | 57.374984 | 70.147374 | 79.342486 | 76.646933 | 33.971533 | 66.028467 |
| lstm | calibration | oracle | 3.273838 | 3.017552 | 1.000000 | 1.032968 | 25991.000005 | 23956.347850 | 64.088676 | 77.516060 | 86.156947 | 84.015619 | 35.986900 | 61.758408 |
| lstm | calibration | global | 3.273838 | 2.910192 | 1.000000 | 1.031936 | 25991.000005 | 23104.015589 | 48.217660 | 68.446908 | 78.687492 | 76.999622 | 37.007180 | 62.992820 |
| global_median | calibration | median | 3.273838 | 1.000000 | 1.000000 | 1.000000 | 25991.000005 | 7939.000000 | 18.654742 | 29.978587 | 35.105177 | 34.362010 | 44.703363 | 39.413024 |
| category_median_oracle | calibration | oracle | 3.273838 | 2.708376 | 1.000000 | 0.900000 | 25991.000005 | 21501.799868 | 18.579166 | 45.761431 | 50.157451 | 46.554982 | 42.952513 | 39.110719 |
| lstm | test | soft | 3.385859 | 3.306935 | 1.000000 | 1.093141 | 25935.683344 | 25331.118390 | 58.694517 | 71.958225 | 80.613577 | 77.610966 | 32.597911 | 67.402089 |
| global_median | test | median | 3.385859 | 1.000000 | 1.000000 | 1.000000 | 25935.683344 | 7660.000000 | 19.125326 | 31.409922 | 34.973890 | 34.399478 | 47.793734 | 35.992167 |


### 5.4 Classification: released gate


| arm | split | category | precision | recall | f1-score | support | average_precision | log_loss |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| lstm | tune | short | 0.965461 | 0.957344 | 0.961386 | 8088.000000 | 0.983360 | 0.358991 |
| lstm | tune | medium | 0.841128 | 0.812186 | 0.826404 | 2790.000000 | 0.890603 | 0.358991 |
| lstm | tune | long | 0.701822 | 0.832765 | 0.761707 | 879.000000 | 0.770235 | 0.358991 |
| lstm | calibration | short | 0.965567 | 0.959797 | 0.962674 | 5522.000000 | 0.993573 | 0.342330 |
| lstm | calibration | medium | 0.820136 | 0.785908 | 0.802657 | 1845.000000 | 0.872005 | 0.342330 |
| lstm | calibration | long | 0.655425 | 0.781469 | 0.712919 | 572.000000 | 0.730939 | 0.342330 |
| lstm | test | short | 0.958854 | 0.964417 | 0.961627 | 5171.000000 | 0.993784 | 0.308821 |
| lstm | test | medium | 0.856738 | 0.792147 | 0.823177 | 1910.000000 | 0.894224 | 0.308821 |
| lstm | test | long | 0.708514 | 0.848014 | 0.772013 | 579.000000 | 0.778606 | 0.308821 |



| split | n | accuracy | macro_f1 | macro_precision | balanced_accuracy |
| --- | --- | --- | --- | --- | --- |
| tune | 11757 | 0.913583 | 0.849832 | 0.836137 | 0.867432 |
| calibration | 7939 | 0.906537 | 0.826083 | 0.813709 | 0.842391 |
| test | 7660 | 0.912663 | 0.852272 | 0.841369 | 0.868192 |


Confusion matrices: rows actual class; columns predicted class, order short, medium, long.


**tune**


| actual | pred_short | pred_medium | pred_long |
| --- | --- | --- | --- |
| short | 7743 | 291 | 54 |
| medium | 267 | 2266 | 257 |
| long | 10 | 137 | 732 |

**calibration**


| actual | pred_short | pred_medium | pred_long |
| --- | --- | --- | --- |
| short | 5300 | 195 | 27 |
| medium | 187 | 1450 | 208 |
| long | 2 | 123 | 447 |

**test**


| actual | pred_short | pred_medium | pred_long |
| --- | --- | --- | --- |
| short | 4987 | 176 | 8 |
| medium | 203 | 1513 | 194 |
| long | 11 | 77 | 491 |


### 5.5 All five gate experiments (validation and calibration)


| arm | split | n | accuracy | macro_f1 | balanced_accuracy | ordinal_error | short_to_medium | short_to_long | long_to_short | log_loss |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| lstm_natural | tune | 11757 | 0.910777 | 0.845352 | 0.857159 | 0.093221 | 326 | 41 | 6 | 0.283067 |
| lstm_natural | calibration | 7939 | 0.903262 | 0.823568 | 0.833388 | 0.100642 | 208 | 25 | 6 | 0.272361 |
| lstm_mild | tune | 11757 | 0.913583 | 0.849832 | 0.867432 | 0.091860 | 291 | 54 | 10 | 0.358991 |
| lstm_mild | calibration | 7939 | 0.906537 | 0.826083 | 0.842391 | 0.097116 | 195 | 27 | 2 | 0.342330 |
| lstm_balanced | tune | 11757 | 0.907800 | 0.841750 | 0.859314 | 0.097049 | 312 | 53 | 4 | 0.288649 |
| lstm_balanced | calibration | 7939 | 0.902884 | 0.824248 | 0.838640 | 0.100894 | 195 | 26 | 4 | 0.279375 |
| lstm_ordinal_natural | tune | 11757 | 0.909501 | 0.840071 | 0.849692 | 0.094752 | 288 | 43 | 7 | 0.295542 |
| lstm_ordinal_natural | calibration | 7939 | 0.905782 | 0.827252 | 0.837052 | 0.097745 | 177 | 23 | 5 | 0.292537 |
| lstm_ordinal_balanced | tune | 11757 | 0.909841 | 0.842508 | 0.852110 | 0.095007 | 262 | 44 | 13 | 0.343945 |
| lstm_ordinal_balanced | calibration | 7939 | 0.908427 | 0.835911 | 0.845190 | 0.095856 | 169 | 27 | 7 | 0.356139 |


Per-class precision, recall and F1 for every tested gate:


| arm | split | category | precision | recall | f1-score | support |
| --- | --- | --- | --- | --- | --- | --- |
| lstm_natural | tune | short | 0.965487 | 0.954624 | 0.960025 | 8088.000000 |
| lstm_natural | tune | medium | 0.821121 | 0.819355 | 0.820237 | 2790.000000 |
| lstm_natural | tune | long | 0.718238 | 0.797497 | 0.755795 | 879.000000 |
| lstm_natural | calibration | short | 0.960065 | 0.957805 | 0.958934 | 5522.000000 |
| lstm_natural | calibration | medium | 0.809497 | 0.785366 | 0.797249 | 1845.000000 |
| lstm_natural | calibration | long | 0.676562 | 0.756993 | 0.714521 | 572.000000 |
| lstm_mild | tune | short | 0.965461 | 0.957344 | 0.961386 | 8088.000000 |
| lstm_mild | tune | medium | 0.841128 | 0.812186 | 0.826404 | 2790.000000 |
| lstm_mild | tune | long | 0.701822 | 0.832765 | 0.761707 | 879.000000 |
| lstm_mild | calibration | short | 0.965567 | 0.959797 | 0.962674 | 5522.000000 |
| lstm_mild | calibration | medium | 0.820136 | 0.785908 | 0.802657 | 1845.000000 |
| lstm_mild | calibration | long | 0.655425 | 0.781469 | 0.712919 | 572.000000 |
| lstm_balanced | tune | short | 0.962248 | 0.954871 | 0.958545 | 8088.000000 |
| lstm_balanced | tune | medium | 0.828305 | 0.797133 | 0.812420 | 2790.000000 |
| lstm_balanced | tune | long | 0.694073 | 0.825939 | 0.754286 | 879.000000 |
| lstm_balanced | calibration | short | 0.958243 | 0.959978 | 0.959110 | 5522.000000 |
| lstm_balanced | calibration | medium | 0.819444 | 0.767480 | 0.792611 | 1845.000000 |
| lstm_balanced | calibration | long | 0.664212 | 0.788462 | 0.721023 | 572.000000 |
| lstm_ordinal_natural | tune | short | 0.961810 | 0.959075 | 0.960441 | 8088.000000 |
| lstm_ordinal_natural | tune | medium | 0.826951 | 0.805018 | 0.815837 | 2790.000000 |
| lstm_ordinal_natural | tune | long | 0.706967 | 0.784983 | 0.743935 | 879.000000 |
| lstm_ordinal_natural | calibration | short | 0.957539 | 0.963781 | 0.960650 | 5522.000000 |
| lstm_ordinal_natural | calibration | medium | 0.825709 | 0.772900 | 0.798432 | 1845.000000 |
| lstm_ordinal_natural | calibration | long | 0.677370 | 0.774476 | 0.722675 | 572.000000 |
| lstm_ordinal_balanced | tune | short | 0.957196 | 0.962166 | 0.959674 | 8088.000000 |
| lstm_ordinal_balanced | tune | medium | 0.839347 | 0.792115 | 0.815047 | 2790.000000 |
| lstm_ordinal_balanced | tune | long | 0.709256 | 0.802048 | 0.752803 | 879.000000 |
| lstm_ordinal_balanced | calibration | short | 0.955165 | 0.964506 | 0.959813 | 5522.000000 |
| lstm_ordinal_balanced | calibration | medium | 0.836842 | 0.775610 | 0.805063 | 1845.000000 |
| lstm_ordinal_balanced | calibration | long | 0.696784 | 0.795455 | 0.742857 | 572.000000 |


### 5.6 Best training epochs


| model | epoch | loss | tune_metric | tune_value |
| --- | --- | --- | --- | --- |
| global | 21 | 0.025005 | balanced_wape | 34.134586 |
| short | 20 | 0.003819 | category_mae_h | 0.084255 |
| medium | 17 | 0.016375 | category_mae_h | 0.995902 |
| long | 11 | 0.028573 | category_mae_h | 6.314980 |
| classifier | 16 | 0.107910 | 1_minus_macro_f1 | 0.150168 |


Classifier score = 1−macro F1. Specialist MAEs here use actual class at validation time, not deployable end-to-end prediction. Original specialist best validation MAEs: short 0.2561 h, medium 0.9530 h, long 9.5330 h. The new long specialist improves to 6.3150 h on a different distribution.

### 5.7 Routing selection scores


| method | score | macro_band_wape_pct | mae | wape_pct |
| --- | --- | --- | --- | --- |
| global | 34.134586 | 33.888061 | 1.117521 | 34.381111 |
| hard | 33.772325 | 34.042201 | 1.088961 | 33.502450 |
| soft | 33.655868 | 34.029451 | 1.081805 | 33.282286 |


### 5.8 Detailed selected-route results by split


#### Workload class


| split | group | n | mae | rmse | median_ae | wape_pct | bias | within_tolerance_pct | r2 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| tune | short | 8088 | 0.255486 | 1.477928 | 0.029147 | 29.847627 | 0.197689 | 86.523244 | -6.723724 |
| tune | medium | 2790 | 1.541226 | 3.001780 | 0.641277 | 31.268325 | 0.416532 | 58.387097 | -1.146055 |
| tune | long | 879 | 7.226837 | 14.672522 | 3.316282 | 36.217003 | -3.838416 | 49.715586 | 0.130677 |
| calibration | short | 5522 | 0.252954 | 1.680498 | 0.032360 | 30.610360 | 0.208028 | 87.088012 | -9.850074 |
| calibration | medium | 1845 | 1.677117 | 3.765384 | 0.743553 | 33.255379 | 0.562631 | 54.742547 | -2.136863 |
| calibration | long | 572 | 7.831313 | 15.727924 | 3.760137 | 36.949907 | -5.175281 | 46.503497 | 0.156744 |
| test | short | 5171 | 0.179094 | 0.730686 | 0.028628 | 20.925251 | 0.138609 | 87.913363 | -0.985633 |
| test | medium | 1910 | 1.584241 | 3.508593 | 0.641736 | 31.844368 | 0.574029 | 58.062827 | -1.774532 |
| test | long | 579 | 7.298335 | 15.652431 | 3.107651 | 35.191590 | -4.175656 | 50.086356 | 0.240665 |

#### Workload band


| split | group | n | mae | rmse | median_ae | wape_pct | bias | within_tolerance_pct | r2 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| tune | <=1h | 6190 | 0.145132 | 1.056952 | 0.023193 | 22.718368 | 0.120018 | 93.150242 | -8.052466 |
| tune | 1-2h | 1898 | 0.615386 | 2.380023 | 0.147615 | 39.343939 | 0.451000 | 64.910432 | -37.433448 |
| tune | 2-5h | 1910 | 1.124949 | 2.558578 | 0.427053 | 30.485988 | 0.535534 | 63.507853 | -9.639164 |
| tune | 5-10h | 880 | 2.444736 | 3.789388 | 1.665025 | 32.090807 | 0.158245 | 47.272727 | -9.162158 |
| tune | 10-24h | 764 | 4.444021 | 7.840948 | 2.661124 | 29.067277 | -0.766474 | 53.403141 | -4.361222 |
| tune | >24h | 115 | 25.714413 | 35.171949 | 17.595574 | 50.470328 | -24.246797 | 25.217391 | -0.739010 |
| calibration | <=1h | 4390 | 0.209265 | 1.806409 | 0.025546 | 32.837946 | 0.188023 | 92.118451 | -26.875652 |
| calibration | 1-2h | 1132 | 0.422383 | 1.058981 | 0.141749 | 27.080741 | 0.285609 | 67.579505 | -7.054602 |
| calibration | 2-5h | 1211 | 1.116653 | 2.349563 | 0.475835 | 30.483238 | 0.588681 | 60.858794 | -7.194552 |
| calibration | 5-10h | 634 | 2.747655 | 5.542120 | 1.890307 | 35.781310 | 0.512874 | 43.059937 | -22.975753 |
| calibration | 10-24h | 473 | 4.306980 | 7.306772 | 2.822040 | 28.015866 | -1.551356 | 50.739958 | -3.605460 |
| calibration | >24h | 99 | 24.669791 | 34.265940 | 18.127258 | 50.340286 | -22.489587 | 26.262626 | -0.667519 |
| test | <=1h | 3999 | 0.107374 | 0.528465 | 0.023229 | 16.498210 | 0.083321 | 92.498125 | -1.365298 |
| test | 1-2h | 1172 | 0.423812 | 1.184363 | 0.108976 | 27.245236 | 0.327257 | 72.269625 | -8.323122 |
| test | 2-5h | 1264 | 1.158990 | 3.404645 | 0.433866 | 31.820399 | 0.694637 | 62.974684 | -15.042650 |
| test | 5-10h | 646 | 2.416310 | 3.703555 | 1.549615 | 31.866897 | 0.338040 | 48.452012 | -8.590874 |
| test | 10-24h | 495 | 3.961187 | 6.644807 | 2.541940 | 26.198679 | -0.908459 | 54.545455 | -3.458739 |
| test | >24h | 84 | 26.963666 | 37.796168 | 16.194362 | 50.070697 | -23.428785 | 23.809524 | -0.617600 |

#### Division


| split | group | n | mae | rmse | median_ae | wape_pct | bias | within_tolerance_pct | r2 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| tune | KD01 | 2892 | 1.310192 | 4.096779 | 0.139540 | 33.284952 | -0.056523 | 70.988935 | 0.628892 |
| tune | KM01 | 3864 | 0.524943 | 2.638313 | 0.017660 | 28.876315 | -0.086153 | 85.093168 | 0.612164 |
| tune | KS02 | 5001 | 1.379989 | 5.595967 | 0.159757 | 34.843309 | -0.023310 | 74.445111 | 0.509409 |
| calibration | KD01 | 2104 | 1.197195 | 3.369979 | 0.113080 | 31.469915 | -0.053905 | 74.192015 | 0.738569 |
| calibration | KM01 | 2520 | 0.658962 | 3.927782 | 0.018457 | 34.184214 | -0.157535 | 83.650794 | 0.384605 |
| calibration | KS02 | 3315 | 1.445285 | 6.028479 | 0.176696 | 36.492373 | -0.079358 | 72.880845 | 0.495549 |
| test | KD01 | 1876 | 1.224259 | 3.329367 | 0.142402 | 30.786986 | 0.060159 | 75.000000 | 0.723659 |
| test | KM01 | 2528 | 0.646731 | 3.505267 | 0.017697 | 31.160431 | -0.113975 | 83.544304 | 0.587914 |
| test | KS02 | 3256 | 1.304080 | 5.975775 | 0.164460 | 32.097167 | -0.131847 | 74.508600 | 0.538309 |

#### Novelty


| split | group | n | mae | rmse | median_ae | wape_pct | bias | within_tolerance_pct | r2 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| tune | unseen_description | 1542 | 4.975381 | 10.252705 | 2.364200 | 46.377456 | -0.260575 | 36.121920 | 0.287527 |
| tune | not_unseen_description | 10215 | 0.494052 | 2.616787 | 0.047114 | 23.286646 | -0.020668 | 83.279491 | 0.657838 |
| tune | unseen_installation | 220 | 3.321224 | 5.860100 | 1.590378 | 35.936909 | -0.128409 | 52.727273 | 0.389784 |
| tune | not_unseen_installation | 11537 | 1.039101 | 4.411102 | 0.069212 | 33.133111 | -0.050679 | 77.559157 | 0.560474 |
| tune | unseen_combination | 3494 | 2.944703 | 7.865519 | 0.720666 | 43.059880 | -0.165587 | 56.811677 | 0.428779 |
| tune | not_unseen_combination | 8263 | 0.294081 | 1.386239 | 0.035602 | 16.968345 | -0.004160 | 85.671064 | 0.821071 |
| tune | unseen_both | 141 | 4.582057 | 7.170115 | 2.708173 | 40.103666 | -0.130934 | 41.134752 | 0.039145 |
| tune | not_unseen_both | 11616 | 1.039317 | 4.399073 | 0.069887 | 32.982065 | -0.051177 | 77.530992 | 0.562740 |
| calibration | unseen_description | 1000 | 5.294828 | 10.885348 | 2.754538 | 48.827039 | -0.229162 | 31.400000 | 0.200143 |
| calibration | not_unseen_description | 6939 | 0.529727 | 3.054877 | 0.054458 | 24.267424 | -0.078442 | 83.167603 | 0.652618 |
| calibration | unseen_installation | 163 | 4.154468 | 7.977527 | 2.055662 | 41.577843 | -0.839859 | 44.171779 | 0.633361 |
| calibration | not_unseen_installation | 7776 | 1.066541 | 4.715054 | 0.072916 | 34.042043 | -0.081864 | 77.327675 | 0.525484 |
| calibration | unseen_combination | 2308 | 3.093097 | 8.344477 | 0.800538 | 43.641987 | -0.232551 | 54.896014 | 0.402253 |
| calibration | not_unseen_combination | 5631 | 0.325295 | 2.000741 | 0.040241 | 19.014803 | -0.042043 | 85.562067 | 0.731473 |
| calibration | unseen_both | 95 | 5.895938 | 9.390944 | 3.674534 | 46.073384 | -1.032830 | 29.473684 | 0.608409 |
| calibration | not_unseen_both | 7844 | 1.072219 | 4.721588 | 0.073908 | 33.947072 | -0.086098 | 77.218256 | 0.527388 |
| test | unseen_description | 1017 | 4.707181 | 10.215094 | 2.173958 | 44.109488 | -0.217221 | 36.578171 | 0.265986 |
| test | not_unseen_description | 6643 | 0.510391 | 3.055152 | 0.050673 | 22.479610 | -0.057753 | 83.892820 | 0.693234 |
| test | unseen_installation | 137 | 3.696314 | 6.457670 | 2.042028 | 42.751800 | 1.342481 | 40.145985 | 0.225010 |
| test | not_unseen_installation | 7523 | 1.019718 | 4.646402 | 0.074481 | 30.993815 | -0.104810 | 78.293234 | 0.591637 |
| test | unseen_combination | 2363 | 2.916909 | 8.360748 | 0.764378 | 40.866071 | -0.337735 | 56.665256 | 0.464992 |
| test | not_unseen_combination | 5297 | 0.242604 | 0.746125 | 0.035042 | 14.169619 | 0.036530 | 86.954880 | 0.943412 |
| test | unseen_both | 93 | 4.166671 | 7.256906 | 2.418735 | 41.302539 | 1.114207 | 36.559140 | 0.149096 |
| test | not_unseen_both | 7567 | 1.029501 | 4.644489 | 0.075751 | 31.164060 | -0.093589 | 78.115502 | 0.590869 |

#### Unseen long operations


| split | group | n | mae | rmse | median_ae | wape_pct | bias | within_tolerance_pct | r2 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| tune | unseen_description | 586 | 7.647351 | 14.820619 | 4.193771 | 38.098273 | -4.346524 | 42.320819 | 0.070817 |
| tune | unseen_installation | 82 | 5.312767 | 8.006103 | 3.794181 | 31.249331 | -2.315654 | 50.000000 | -0.670797 |
| tune | unseen_combination | 778 | 7.567622 | 15.086417 | 3.660089 | 38.052583 | -4.149784 | 46.401028 | 0.045796 |
| tune | unseen_both | 68 | 5.837507 | 8.654723 | 3.928053 | 34.305633 | -2.328980 | 47.058824 | -0.771160 |
| calibration | unseen_description | 367 | 8.251813 | 15.806576 | 4.655034 | 39.826085 | -5.055057 | 37.602180 | -0.052228 |
| calibration | unseen_installation | 58 | 7.471390 | 12.220637 | 4.269626 | 35.932058 | -5.090705 | 39.655172 | 0.491610 |
| calibration | unseen_combination | 510 | 7.806447 | 15.510569 | 3.968268 | 37.608284 | -5.066421 | 44.901961 | 0.062653 |
| calibration | unseen_both | 47 | 7.760620 | 12.025211 | 5.318825 | 37.143499 | -5.104989 | 36.170213 | 0.544792 |
| test | unseen_description | 379 | 7.566859 | 14.987337 | 3.854978 | 38.347278 | -3.649909 | 42.216359 | 0.064794 |
| test | unseen_installation | 46 | 4.821418 | 9.134131 | 2.683602 | 29.255406 | -0.340294 | 50.000000 | -0.613919 |
| test | unseen_combination | 518 | 7.839736 | 16.474529 | 3.415725 | 37.748147 | -4.610332 | 46.911197 | 0.173336 |
| test | unseen_both | 38 | 5.369044 | 9.977886 | 2.923080 | 31.749716 | -0.218624 | 50.000000 | -0.652162 |


### 5.9 History coverage


| split | level | rows | any_history | mean_observed_weeks |
| --- | --- | --- | --- | --- |
| train | center | 50218 | 0.884703 | 4.919033 |
| train | division | 50218 | 0.948763 | 7.078358 |
| tune | center | 11757 | 0.888577 | 4.965127 |
| tune | division | 11757 | 0.954325 | 7.103853 |
| calibration | center | 7939 | 0.881597 | 4.833354 |
| calibration | division | 7939 | 0.945711 | 7.024940 |
| test | center | 7660 | 0.887076 | 4.899217 |
| test | division | 7660 | 0.951436 | 7.116319 |


### 5.10 Interpretation

The long category is 579/7,660 test rows (7.56%) but contributes about 51.7% of total absolute error. Its mean bias is -4.176 h; >24 h jobs have MAE 26.964 h and bias -23.429 h. Novel descriptions have MAE 4.707 h versus 0.510 h on previously seen descriptions. These are important acceptance limitations. Specialization improves validation MAE only modestly versus the global model (1.117521 → 1.081805 h); a test global-network score was not reported. The oracle gap on validation (0.766428 vs 1.081805) indicates potential for better routing but is not achievable by supplying true class in production. The standalone contribution of the LSTM was not established by a controlled static/stats ablation on this split.

## 6. Historical experiments (for research context)

Earlier results are not interchangeable: cohorts, cutoffs, features, and selection criteria changed. The historical MLP and original LSTM tables below are recovered from earlier saved results archives; the original LSTM test row is from the recorded terminal output. Earlier CatBoost summary values are from previous recorded experiments, not reverified against full original prediction files.

### 6.1 CatBoost development


| architecture | validation_MAE | test_MAE |
| --- | --- | --- |
| LSA embeddings | 0.693613 | 1.611946 |
| Native MiniLM embeddings | 0.702431 | 1.555636 |
| Description embeddings | 0.921406 | 1.865929 |
| Context embeddings | 0.925495 | 1.859920 |
| KDE weighting example | 1.001178 | 2.590686 |


Earlier tuned configurations (from `tuned_configuration_comparison.csv`; different benchmark):


| name | validation_mae | test_mae |
| --- | --- | --- |
| plain_mae_slow | 2.122653 | 2.610975 |
| plain_rmse_recent | 2.668697 | 2.907789 |
| plain_mae_recent | 1.973791 | 2.481717 |
| history_mae | 2.244339 | 2.702907 |
| history_mae_recent | 2.017087 | 2.519793 |
| history_huber_recent | 1.114737 | 1.672926 |
| history_embeddings_recent | 1.950006 | 2.466541 |


### 6.2 Shared neural network experiments


| arm | split | method | n | mae | wape_pct |
| --- | --- | --- | --- | --- | --- |
| global | tune | global | 17895 | 0.812732 | 45.871052 |
| global | calibration | global | 6503 | 2.826508 | 300.855750 |
| shared | tune | hard | 17895 | 0.796835 | 44.973819 |
| shared | tune | soft | 17895 | 0.859227 | 48.495238 |
| shared | tune | oracle | 17895 | 0.508617 | 28.706612 |
| shared | calibration | hard | 6503 | 3.437283 | 365.867148 |
| shared | calibration | soft | 6503 | 5.428909 | 577.857372 |
| shared | calibration | oracle | 6503 | 1.054897 | 112.284040 |
| transfer | tune | hard | 17895 | 0.835122 | 47.134758 |
| transfer | tune | soft | 17895 | 0.901305 | 50.870147 |
| transfer | tune | oracle | 17895 | 0.505313 | 28.520126 |
| transfer | calibration | hard | 6503 | 3.465797 | 368.902117 |
| transfer | calibration | soft | 6503 | 5.973028 | 635.773823 |
| transfer | calibration | oracle | 6503 | 1.036554 | 110.331612 |
| balanced | tune | hard | 17895 | 0.854700 | 48.239770 |
| balanced | tune | soft | 17895 | 0.882985 | 49.836186 |
| balanced | tune | oracle | 17895 | 0.531938 | 30.022857 |
| balanced | calibration | hard | 6503 | 3.033959 | 322.936998 |
| balanced | calibration | soft | 6503 | 4.277295 | 455.278699 |
| balanced | calibration | oracle | 6503 | 0.972534 | 103.517306 |
| transfer_balanced | tune | hard | 17895 | 0.820827 | 46.327927 |
| transfer_balanced | tune | soft | 17895 | 0.866729 | 48.918668 |
| transfer_balanced | tune | oracle | 17895 | 0.526386 | 29.709494 |
| transfer_balanced | calibration | hard | 6503 | 2.620821 | 278.962252 |
| transfer_balanced | calibration | soft | 6503 | 4.047609 | 430.830673 |
| transfer_balanced | calibration | oracle | 6503 | 0.923703 | 98.319694 |
| ablation_description | tune | global | 17895 | 1.267067 | 71.513987 |
| ablation_description | calibration | global | 6503 | 3.194941 | 340.071998 |
| ablation_context | tune | global | 17895 | 1.173074 | 66.208964 |
| ablation_context | calibration | global | 6503 | 4.224910 | 449.702706 |
| ablation_separate | tune | global | 17895 | 0.965996 | 54.521342 |
| ablation_separate | calibration | global | 6503 | 2.617505 | 278.609326 |
| ablation_description_technical | tune | global | 17895 | 0.990485 | 55.903499 |
| ablation_description_technical | calibration | global | 6503 | 2.728733 | 290.448500 |
| global_median | tune | median | 17895 | 1.163508 | 65.669043 |
| global_median | calibration | median | 6503 | 1.229279 | 130.845400 |
| catboost_control | tune | native | 17895 | 1.038722 | 58.626066 |
| catboost_control | calibration | native | 6503 | 2.408307 | 256.342092 |


### 6.3 Original MLP–LSTM (chronological)


| arm | split | method | n | mae | wape_pct |
| --- | --- | --- | --- | --- | --- |
| lstm | tune | hard | 17895 | 0.742966 | 41.933421 |
| lstm | tune | soft | 17895 | 0.825434 | 46.587954 |
| lstm | tune | oracle | 17895 | 0.491862 | 27.760958 |
| lstm | tune | global | 17895 | 0.761257 | 42.965758 |
| global_median | tune | median | 17895 | 1.163508 | 65.669043 |
| category_median_oracle | tune | oracle | 17895 | 0.611745 | 34.527229 |
| lstm | calibration | hard | 6503 | 2.507840 | 266.936493 |
| lstm | calibration | soft | 6503 | 2.531377 | 269.441723 |
| lstm | calibration | oracle | 6503 | 0.990212 | 105.398921 |
| lstm | calibration | global | 6503 | 2.177350 | 231.758876 |
| global_median | calibration | median | 6503 | 1.229279 | 130.845400 |
| category_median_oracle | calibration | oracle | 6503 | 0.736752 | 78.420492 |
| lstm | test | hard | 13633 | 2.697053 | 116.091581 |
| global_median | test | median | 13633 | 2.292331 | 98.670795 |


Original LSTM class-level metrics (validation/calibration only):


| arm | split | category | precision | recall | f1-score | support | average_precision | log_loss |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| lstm | tune | short | 0.983048 | 0.859353 | 0.917048 | 15386.000000 | 0.986295 | 0.447523 |
| lstm | tune | medium | 0.464721 | 0.874831 | 0.606998 | 2221.000000 | 0.621128 | 0.447523 |
| lstm | tune | long | 0.670455 | 0.614583 | 0.641304 | 288.000000 | 0.561993 | 0.447523 |
| lstm | calibration | short | 0.983492 | 0.433328 | 0.601593 | 6187.000000 | 0.975971 | 1.828273 |
| lstm | calibration | medium | 0.038365 | 0.678218 | 0.072621 | 202.000000 | 0.032923 | 1.828273 |
| lstm | calibration | long | 0.194175 | 0.350877 | 0.250000 | 114.000000 | 0.181085 | 1.828273 |


## 7. Project structure and result inventory

| File/module | Purpose |
|---|---|
| `sap.py` | SAP Excel ingestion, joins, normalization, source/key audits |
| `dataset.py` | Eligibility and OT-grouped chronological splits |
| `stable_split.py`, `stable_manifest.csv.gz`, `stable_split_audit.csv` | Fixed retrospective split and audit |
| `contextual.py`, `text_encoder.py` | Text cleaning, MiniLM, cache handling |
| `expert_features.py` | Technical features, text channels, fitted tabular preprocessing |
| `temporal_features.py` | Weekly history and scaling |
| `temporal_models.py` | MLP–LSTM architecture and workload transforms |
| `train_temporal.py` | Training, selection, evaluation and checkpoint saving |
| `experts.py`, `train_experts.py`, `train_native.py` | Supporting code and earlier experiment pipelines |
| `evaluation.py` | Metrics and selection score |
| `predict_workload.py` | New handover adapter (copy into project; not in original zip) |
| `test_temporal.py`, `test_stable.py`, `test_experts.py` | Software tests |
| `results_stable_classifier_v2/` | Five classifier-only variants, saved gate weights and metrics |
| `results_stable_lstm_final/` | Released model and evaluation |

Every original metric remains available at full precision in the delivered CSVs. `comparison.csv` includes all aggregate metrics; `evaluation.csv` includes every subgroup, method and split; `metrics_by_class.csv`, `metrics_by_workload.csv`, `metrics_by_division.csv`, `metrics_by_novelty.csv`, `metrics_unseen_long.csv` hold the full diagnostics (including all routes and baselines). `classification.csv`, `confusion.csv`, `training_curves.csv`, `selection.csv`, `summary.json`, `history_coverage.csv`, `class_distribution.csv`, `filter_audit.csv`, `split_manifest.csv.gz` and `lstm_*_predictions.csv.gz` provide detailed audit records. The classifier folder additionally has `classifier_comparison.csv`, `classifier_by_group.csv`, `majority_baseline.csv`, and `classifier_summary.json`. Do not include row-level private results in publicly shared repositories.

To run software tests:

```bash
python -m unittest -v test_temporal test_stable test_experts
```

Original archive's `TEST_STATUS.txt` records synthetic offline LSA tests; this does not establish real-world accuracy.

## 8. Delivery acceptance checklist

- [x] Final retrospective training and test results saved.
- [x] Gate, three specialists, global checkpoint and all transforms included.
- [x] Verified final aggregate and per-class metrics from archive; saved soft prediction arithmetic checked.
- [x] Added separate inference adapter; checkpoint smoke test with synthetic embeddings passed.
- [ ] Pin original environment and run real MiniLM inference with the adapter.
- [ ] Verify SAP history refresh, current-order input normalization, confirmation timestamps and replay agreement.
- [ ] Validate a fresh chronological holdout and periodic retraining policy.
- [ ] Define business acceptance thresholds, monitor unseen/long workloads, and implement deployment rollback.
- [ ] Secure raw data, model files and individual predictions; agree on authorized recipients.

**Release decision:** suitable as a working research prototype and technical handover, not yet a fully validated production service. No retraining is required for ordinary prediction once the inference interface and environment have been validated.

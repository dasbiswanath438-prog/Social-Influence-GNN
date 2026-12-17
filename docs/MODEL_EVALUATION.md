# Model Evaluation & Comparative Benchmarks

All metrics below were directly computed by `ml-service/app/benchmarks.py` on the **600-node training graph** (`ml-service/data/base_students.csv` + `ml-service/data/friendship_edges.csv`, `behaviour_category` ground truth) and the **300-node disjoint inductive validation cohort** (`ml-service/data/historical_predictions.csv`, `USR20001`–`USR20300`), and cached in `ml-service/models/benchmark_results.json`.

## 1. Active Checkpoint (`ml-service/models/social_influence_gcn_model.pth`)
- **Architecture**: `InductiveTwoHopGCN` (`287 -> 48 -> 48 -> 3`, `32,693` parameters, `ResidualGraphConv`, `LayerNorm`, `GELU`, residual skip, `dropout=0.4`, `edge_drop_rate=0.25`, `best_epoch=60`).
- **Active classes**: `['Catalyst', 'Collaborator', 'Observer']` (`class_to_index`: `{'Catalyst': 0, 'Collaborator': 1, 'Observer': 2}`, `target_column = 'behaviour_category'`).
- **Reproduced base accuracy**: `96.83%` (`0.9683333333333334`) across all `600` base nodes, matching `checkpoint["train_accuracy"]`.
- **Disjoint inductive validation (`historical_predictions.csv`, `n=300`)**: `92.00%` accuracy (`276 / 300`), `0.9191` macro F1, `0.9204` weighted F1, `0.9835` OvR ROC-AUC.

## 2. Multi-Model Comparison

| Model | Uses Graph | Params | Train Acc | Val Acc | Macro F1 | Weighted F1 | ROC-AUC (OvR) | Latency (ms) |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Saved InductiveTwoHopGCN (Disjoint Val + Base Graph)** | Yes | 32,693 | 96.83% | **92.00%** | **0.9191** | **0.9204** | **0.9835** | 4.781 |
| **Saved InductiveTwoHopGCN (No Edges Ablation, Base 480/120)** | No | 32,693 | 91.25% | 90.00% | 0.8997 | 0.9013 | 0.9818 | 4.589 |
| **Hybrid Features + Logistic Regression (Train-fit)** | No | 864 | 95.21% | 85.83% | 0.8582 | 0.8613 | 0.9631 | 0.872 |
| **2-Layer MLP (Train-fit, ep=15)** | No | 16,323 | 91.25% | 83.33% | 0.8324 | 0.8365 | 0.9517 | 0.730 |
| **InductiveTwoHopGCN (Retrained 480/120, ep=18)** | Yes | 32,693 | 94.17% | 85.83% | 0.8574 | 0.8606 | 0.9661 | 8.204 |
| **Vanilla 2-Layer GCN (Retrained, ep=56)** | Yes | 16,323 | 92.50% | 86.67% | 0.8663 | 0.8677 | 0.9594 | 3.214 |
| **2-Layer GraphSAGE (Mean, ep=77)** | Yes | 32,499 | 98.12% | 89.17% | 0.8923 | 0.8925 | 0.9762 | 8.204 |
| **2-Layer GAT (Attention, ep=45)** | Yes | 16,419 | 92.71% | 86.67% | 0.8655 | 0.8666 | 0.9556 | 7.500 |

## 3. Historical Legacy Benchmark Archive (`good` / `bad` / `average`)
Legacy artifacts from prior experiments are archived under `ml-service/models/backup/` and `ml-service/data/backup/` and are never mixed into active metrics.

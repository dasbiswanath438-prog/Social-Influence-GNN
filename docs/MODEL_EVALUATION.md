# Model Evaluation & Comparative Benchmarks

All metrics below were directly computed by `ml-service/app/benchmarks.py` on the **600-node dataset** (`ml-service/data/base_students.csv` + `ml-service/data/friendship_edges.csv`, `behaviour_category` ground truth, stratified `480` training / `120` validation split with `seed=42`, CPU execution) and cached in `ml-service/models/benchmark_results.json`.

## 1. Active Checkpoint (`ml-service/models/social_influence_gcn_model.pth`)
- **Active classes**: `['Catalyst', 'Collaborator', 'Observer']` (`class_to_index`: `{'Catalyst': 0, 'Collaborator': 1, 'Observer': 2}`, `target_column = 'behaviour_category'`).
- **Architecture**: 2-layer GCN (`512 -> 64 -> 64 -> 3`, `37,187` parameters, `dropout = 0.3`, `best_epoch = 196`).
- **Checkpoint metadata vs. `friendship_edges.csv` evaluation**: The checkpoint artifact stores `validation_accuracy = 0.9917` (`0.9916666666666667`) and `macro_f1 = 0.9898` (`0.9898377716559534`) from its training run, while evaluating the saved weights directly on `base_students.csv` + `friendship_edges.csv` (`56.43%` label homophily) yields `60.00%` validation accuracy (`0.6073` macro F1) with full graph and `68.33%` (`0.9042` ROC-AUC) without edges (`A = I`), indicating the checkpoint was trained on a different/higher-homophily adjacency graph than `friendship_edges.csv`.
- **New-user prediction archive (`ml-service/data/historical_predictions.csv`)**: Contains `500` batch predictions (`USR10601`–`USR11100`, matching `Dataset/digital_engagement_dataset_new_users.csv`; `Catalyst`: `206`, `Collaborator`: `194`, `Observer`: `100`). Running the loaded checkpoint with `A = I` (no external edges for `USR10601`–`USR11100`) agrees on `339 / 500` rows.

## 2. Multi-Model Comparison (`n=120` Stratified Validation Split)
Note: Retrained models (`Logistic Regression`, `MLP`, `Retrained GCN`, `GraphSAGE`, `GAT`) fit TF-IDF exclusively on the 480 training documents (`max_features=512`, `ngram_range=(1,2)`, `sublinear_tf=True`) to avoid vocabulary/IDF leakage.

| Model | Uses Graph | Params | Train Acc | Val Acc | Macro F1 | Weighted F1 | ROC-AUC (OvR) | Latency (ms) |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Saved GCN Checkpoint (Full Graph)** | Yes | 37,187 | 66.25% | 60.00% | 0.6073 | 0.6017 | 0.7693 | 5.447 |
| **Saved GCN Checkpoint (No Edges Ablation)** | No | 37,187 | 74.38% | 68.33% | 0.6779 | 0.6874 | 0.9042 | 6.209 |
| **TF-IDF + Logistic Regression (Train-fit)** | No | 1,539 | 91.46% | 85.83% | 0.8560 | 0.8564 | 0.9682 | 2.953 |
| **2-Layer MLP (Train-fit, ep=24)** | No | 37,187 | 95.83% | **90.83%** | **0.9092** | 0.9073 | **0.9770** | 1.789 |
| **2-Layer GCN (Retrained, ep=46)** | Yes | 37,187 | 80.83% | 71.67% | 0.6965 | 0.7140 | 0.8510 | 2.225 |
| **2-Layer GraphSAGE (Mean, ep=119)** | Yes | 74,179 | 99.79% | **90.83%** | 0.8934 | **0.9079** | 0.9612 | 11.365 |
| **2-Layer GAT (Attention, ep=20)** | Yes | 37,315 | 78.75% | 68.33% | 0.6290 | 0.6667 | 0.7889 | 8.324 |

## 3. Key Empirical Findings
1. **Lower Label Homophily & Neighbor Mixing**: `base_students.csv` exhibits `56.43%` edge homophily (`0.1488` class assortativity) across `behaviour_category`. Consequently, isotropic graph smoothing (`Saved GCN` `60.00%`, `Retrained GCN` `71.67%`) underperforms feature-only baselines (`No-Edges Ablation` `68.33%`, `MLP` `90.83%`) on `friendship_edges.csv`.
2. **Separate Self vs. Neighbor Projections**: `GraphSAGE` (`90.83%` val acc, `0.9079` weighted F1) preserves self-feature capacity via separate `self_linear` and `neigh_linear` projections, avoiding over-smoothing of the node's own TF-IDF engagement profile.

To regenerate `ml-service/models/benchmark_results.json`:
```powershell
cd ml-service
.\.venv\Scripts\python.exe -m app.benchmarks
```

---

## 4. Historical Legacy Benchmark Archive (`good` / `bad` / `average`)
The legacy benchmark cache, checkpoint, base dataset, and legacy historical predictions from the previous `good`/`bad`/`average` experiment are archived in `ml-service/models/backup/` and `ml-service/data/backup/`. They do **not** represent performance of the active `Catalyst` / `Collaborator` / `Observer` checkpoint.

# Model Evaluation & Comparative Benchmarks

All metrics below were directly computed by `ml-service/app/benchmarks.py` on the **600-node dataset** (`ml-service/data/base_students.csv` + `ml-service/data/friendship_edges.csv`, `behaviour_category` ground truth, stratified `480` training / `120` validation split with `seed=42`, CPU execution) and cached in `ml-service/models/benchmark_results.json`.

## 1. Active Checkpoint (`ml-service/models/social_influence_gcn_model.pth`)
- **Active classes**: `['Catalyst', 'Collaborator', 'Observer']` (`class_to_index`: `{'Catalyst': 0, 'Collaborator': 1, 'Observer': 2}`, `target_column = 'behaviour_category'`).
- **Architecture**: 2-layer GCN (`512 -> 64 -> 64 -> 3`, `37,187` parameters, `dropout = 0.3`).
- **Checkpoint validation match**: Evaluating `Saved GCN Checkpoint (Full Graph)` on the stratified 80/20 split (`seed=42`) reproduces the checkpoint's saved `validation_accuracy = 0.6500` (`65.00%`) and `macro_f1 = 0.6412` (`0.6412312119990197`).

## 2. Multi-Model Comparison (`n=120` Stratified Validation Split)
Note: Retrained models (`Logistic Regression`, `MLP`, `Retrained GCN`, `GraphSAGE`, `GAT`) fit TF-IDF exclusively on the 480 training documents (`max_features=512`, `ngram_range=(1,2)`, `sublinear_tf=True`) to avoid vocabulary/IDF leakage.

| Model | Uses Graph | Params | Train Acc | Val Acc | Macro F1 | Weighted F1 | ROC-AUC (OvR) | Latency (ms) |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Saved GCN Checkpoint (Full Graph)** | Yes | 37,187 | 77.50% | 65.00% | 0.6412 | 0.6525 | 0.8282 | 4.761 |
| **Saved GCN Checkpoint (No Edges Ablation)** | No | 37,187 | 82.08% | 79.17% | 0.7868 | 0.7938 | 0.9420 | 3.882 |
| **TF-IDF + Logistic Regression (Train-fit)** | No | 1,539 | 91.46% | 85.83% | 0.8560 | 0.8564 | 0.9682 | 1.336 |
| **2-Layer MLP (Train-fit, ep=24)** | No | 37,187 | 95.83% | **90.83%** | **0.9092** | 0.9073 | **0.9770** | 14.353 |
| **2-Layer GCN (Retrained, ep=46)** | Yes | 37,187 | 80.83% | 71.67% | 0.6965 | 0.7140 | 0.8510 | 6.011 |
| **2-Layer GraphSAGE (Mean, ep=119)** | Yes | 74,179 | 99.79% | **90.83%** | 0.8934 | **0.9079** | 0.9612 | 10.442 |
| **2-Layer GAT (Attention, ep=20)** | Yes | 37,315 | 78.75% | 68.33% | 0.6290 | 0.6667 | 0.7889 | 8.328 |

## 3. Key Empirical Findings
1. **Lower Label Homophily & Neighbor Mixing**: `base_students.csv` exhibits `56.43%` edge homophily (`0.1488` class assortativity) across `behaviour_category`. Consequently, isotropic graph smoothing (`Saved GCN` `65.00%`, `Retrained GCN` `71.67%`) underperforms feature-only baselines (`No-Edges Ablation` `79.17%`, `MLP` `90.83%`) on this split.
2. **Separate Self vs. Neighbor Projections**: `GraphSAGE` (`90.83%` val acc, `0.9079` weighted F1) preserves self-feature capacity via separate `self_linear` and `neigh_linear` projections, avoiding over-smoothing of the node's own TF-IDF engagement profile.

To regenerate `ml-service/models/benchmark_results.json`:
```powershell
cd ml-service
.\.venv\Scripts\python.exe -m app.benchmarks
```

---

## 4. Historical Legacy Checkpoint Benchmark Archive (`good` / `bad` / `average`)
The legacy benchmark cache from the previous `good`/`bad`/`average` checkpoint is archived at `ml-service/models/backup/benchmark_results_legacy_good_bad_average.json` alongside `ml-service/models/backup/social_influence_gcn_model_legacy_good_bad_average.pth` and `ml-service/data/backup/base_students_legacy_good_bad_average.csv`. It does **not** represent performance of the active `Catalyst` / `Collaborator` / `Observer` checkpoint.

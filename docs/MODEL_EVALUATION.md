# Model Evaluation & Comparative Benchmarks

All metrics below were directly computed by `ml-service/app/benchmarks.py` on the exact **600-node dataset** (`480` training / `120` validation split defined in `ml-service/data/historical_predictions.csv`, random seed `42`, CPU execution).

## 1. Checkpoint Reproducibility Verification
Running the loaded checkpoint (`social_influence_gcn_model.pth`) via `ml-service/app/graph_engine.py` on `base_students.csv` and `friendship_edges.csv` reproduces `historical_predictions.csv`:
- **Class match**: `600 / 600` (`100%`)
- **Max absolute probability difference**: `0.0050` percentage points (2-decimal CSV rounding tolerance)
- **Training accuracy (`n=480`)**: `75.42%` (`362 / 480`)
- **Validation accuracy (`n=120`)**: `70.00%` (`84 / 120`)

## 2. Multi-Model Comparison (`n=120` Validation Split)
Note: Retrained models (`Logistic Regression`, `MLP`, `Retrained GCN`, `GraphSAGE`, `GAT`) fit TF-IDF exclusively on the 480 training documents (`max_features=512`, `ngram_range=(1,2)`, `sublinear_tf=True`) to avoid vocabulary/IDF leakage.

| Model | Uses Graph | Params | Train Acc | Val Acc | Macro F1 | Weighted F1 | ROC-AUC (OvR) | Latency (ms) |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Saved GCN Checkpoint (Full Graph)** | Yes | 37,187 | 75.42% | 70.00% | 0.6763 | 0.6990 | 0.8557 | 5.205 |
| **Saved GCN Checkpoint (No Edges Ablation)** | No | 37,187 | 65.62% | 65.00% | 0.6281 | 0.6389 | 0.8253 | 2.386 |
| **TF-IDF + Logistic Regression (Train-fit)** | No | 1,539 | 79.37% | 65.00% | 0.5976 | 0.6414 | 0.8441 | 1.029 |
| **2-Layer MLP (Train-fit, ep=13)** | No | 37,187 | 73.54% | 71.67% | 0.7036 | 0.7187 | 0.8476 | 0.865 |
| **2-Layer GCN (Retrained, ep=31)** | Yes | 37,187 | 76.67% | **73.33%** | 0.7113 | 0.7300 | **0.8559** | 1.963 |
| **2-Layer GraphSAGE (Mean, ep=30)** | Yes | 74,179 | 85.21% | 67.50% | 0.5945 | 0.6560 | 0.8387 | 5.349 |
| **2-Layer GAT (Attention, ep=15)** | Yes | 37,315 | 69.17% | **73.33%** | **0.7129** | **0.7325** | 0.8509 | 9.161 |

## 3. Key Empirical Findings
1. **Graph Ablation Proof**: Removing friendship edges from the saved GCN checkpoint (`A = I`) drops validation accuracy from `70.00%` to `65.00%` (`-5.00 pp`) and ROC-AUC from `0.8557` to `0.8253`, confirming that neighborhood aggregation provides genuine signal beyond node text features alone.
2. **Capacity vs. Sample Size**: `GraphSAGE` doubles parameter count (`74,179`) via separate self/neighbor linear projections and overfits the 480-node training split (`85.21%` train vs. `67.50%` validation).
3. **GCN & GAT Performance**: Both retrained `2-Layer GCN` (`73.33%` val acc, `0.8559` ROC-AUC) and `2-Layer GAT` (`73.33%` val acc, `0.7129` macro-F1) achieve the strongest generalization on the validation split while maintaining sub-10ms full-graph inference latency.

To regenerate `ml-service/models/benchmark_results.json`:
```powershell
cd ml-service
.\.venv\Scripts\python.exe -m app.benchmarks
```

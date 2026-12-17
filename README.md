# Edunexus: Social Influence and Behavioural Prediction GNN Portal

Edunexus is a full-stack research application integrating a **Node/Express + MongoDB** portal, a **Python/FastAPI + PyTorch** Graph Convolutional Network (GCN) inference and benchmarking service, and a self-contained **vanilla JS Interactive Network Explorer, Explainability, and Evaluation UI**.

> For full step-by-step instructions from installation to running tests and using the UI, see **[HOW_TO_RUN.md](HOW_TO_RUN.md)**.

---

## Architecture & Capabilities

- **Frontend (`frontend/`)**:
  - Live **Interactive Network Explorer** (HTML5 Canvas force-directed graph with pan, zoom, drag, search, and Node Inspector) loading the 120-node BFS sample of the reference network on initial open and switching to authenticated community graphs after sign-in.
  - **Dynamic Model Architecture Flow** (`287 -> 48 -> 48 -> 3` InductiveTwoHopGCN with Hybrid JSON + Column-wise TF-IDF inputs and learned self-gate weights) and **8-Row Benchmark & Ablation Matrix** with clickable `3x3` validation confusion matrices plus **Disjoint Inductive Validation (`USR20001`–`USR20300`)**.
  - Complete **Teacher** workflows (one-time setup, community creation, CSV roster import with sample CSV download, invitation generation & revocation) and **Student** workflows (`/join/:token` activation with explicit consent, peer connection add/remove, Baseline vs. Updated GCN prediction comparison, 6-feature masking + Gradient x Input explainability, and prediction history).
  - Governance pages and branding: `/favicon.svg`, `/privacy` ([frontend/privacy.html](frontend/privacy.html)), and `/terms` ([frontend/terms.html](frontend/terms.html)).
- **Backend (`backend/`)**:
  - Express `4.21` + Mongoose `8.9` REST API with JWT auth, role guards, rate limiting, Helmet CSP, centralized error handling, community membership enforcement, and ML proxy routes (`/api/public/model-info`, `/api/public/historical-predictions`, `/api/ml/*`).
  - Transductive community graph forwarding (`POST /api/predict` sends the requesting student, all community peer records, and community edges so peer connections participate in GCN message passing).
- **ML & GNN Service (`ml-service/`)**:
  - FastAPI service (`app/main.py`) backed by PyTorch models (`app/models.py`: `ResidualGraphConv`, `InductiveTwoHopGCN`), hybrid JSON + column-wise TF-IDF runtime & explainability (`app/graph_engine.py`), and reproducible benchmarking (`app/benchmarks.py`).
  - **Checkpoint (`ml-service/models/social_influence_gcn_model.pth`)**: `InductiveTwoHopGCN` (`287 -> 48 -> 48 -> 3`, `32,693` parameters, `LayerNorm`, `GELU`, residual skip, `dropout=0.4`, `edge_drop_rate=0.25`, `best_epoch=60`, `train_accuracy=96.83%`, `val_accuracy=92.00%`, `val_macro_f1=0.9191`) with 47 parsed JSON features + 240 column-wise TF-IDF features, predicting `['Catalyst', 'Collaborator', 'Observer']` (`class_to_index`: `{'Catalyst': 0, 'Collaborator': 1, 'Observer': 2}`). Previous checkpoints are backed up in `ml-service/models/backup/`.
  - **Reference Dataset (`ml-service/data/`)**:
    - `base_students.csv`: 600 students (`USR10001` to `USR10600`), 6 engagement columns, `behaviour_category` target (`Observer`: 228, `Catalyst`: 189, `Collaborator`: 183), 0 missing values. Previous dataset backed up in `ml-service/data/backup/`.
    - `friendship_edges.csv`: 2,802 undirected edges (`source`/`target`) across all 600 nodes (`1` connected component, `0` self-loops, `60.81%` `behaviour_category` edge homophily, `0.4107` class assortativity).
    - `historical_predictions.csv`: 300 disjoint inductive validation predictions (`USR20001` to `USR20300`) with `catalyst_probability`, `collaborator_probability`, `observer_probability`, `predicted_category`, `actual_category`, and `is_correct` (`276/300` = `92.00%` accuracy). Legacy `good`/`bad`/`average` files are backed up in `ml-service/data/backup/`.

---

## Quick Start (Windows PowerShell)

1. **Start MongoDB**:
   ```powershell
   docker run -d --name social-influence-mongo -p 127.0.0.1:27017:27017 -v social_influence_mongo_data:/data/db mongo:8.0
   ```
2. **Start Python ML Service** (after creating `.venv` and `.env`; see [HOW_TO_RUN.md](HOW_TO_RUN.md)):
   ```powershell
   cd ml-service
   .\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
   ```
3. **Start Node Backend & Frontend** (use `npm.cmd` if PowerShell blocks `npm.ps1`):
   ```powershell
   cd backend
   npm.cmd start
   ```
4. Open **http://localhost:5000** in your browser.

---

## Documentation Index

- **[HOW_TO_RUN.md](HOW_TO_RUN.md)**: Complete installation, startup, walkthrough, testing, and troubleshooting guide
- **[docs/SYSTEM_ARCHITECTURE.md](docs/SYSTEM_ARCHITECTURE.md)**: File inventory, Mermaid architecture & sequence diagrams
- **[docs/GNN_METHODOLOGY.md](docs/GNN_METHODOLOGY.md)**: Graph construction, TF-IDF features, GCN equations, explainability, and limitations
- **[docs/MODEL_EVALUATION.md](docs/MODEL_EVALUATION.md)**: Reproducibility check & 7-model comparative benchmark results (GCN, No-Edges Ablation, Logistic Regression, MLP, GraphSAGE, GAT)
- **[docs/API_DOCUMENTATION.md](docs/API_DOCUMENTATION.md)**: Express & FastAPI endpoint reference
- **[docs/LOCAL_SETUP.md](docs/LOCAL_SETUP.md)**: Environment variables and clean-machine setup
- **[docs/KNOWN_ISSUES.md](docs/KNOWN_ISSUES.md)**: Resolved fixes, security boundaries, and future enhancements

---

## Research & Safety Notes

- Predictions reflect statistical associations learned from the reference graph and must **never** be used for grading, admission, discipline, or public student ranking.
- Participation and connection declaration are voluntary (`consent: true` required at activation; students can add or remove connections).
- Institutional email OTP / SMTP verification and live public custom-domain TLS hosting are not configured in this local prototype; see [docs/KNOWN_ISSUES.md](docs/KNOWN_ISSUES.md).

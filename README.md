# Edunexus: Social Influence and Behavioural Prediction GNN Portal

Edunexus is a full-stack research application integrating a **Node/Express + MongoDB** portal, a **Python/FastAPI + PyTorch** Graph Convolutional Network (GCN) inference and benchmarking service, and a self-contained **vanilla JS Interactive Network Explorer, Explainability, and Evaluation UI**.

> For full step-by-step instructions from installation to running tests and using the UI, see **[HOW_TO_RUN.md](HOW_TO_RUN.md)**.

---

## Architecture & Capabilities

- **Frontend (`frontend/`)**:
  - Live **Interactive Network Explorer** (HTML5 Canvas force-directed graph with pan, zoom, drag, search, and Node Inspector) loading the 120-node BFS sample of the reference network on initial open and switching to authenticated community graphs after sign-in.
  - **7-Model Benchmark & Ablation Matrix** with clickable per-model `3x3` validation confusion matrices (`n=120`).
  - Complete **Teacher** workflows (one-time setup, community creation, CSV roster import with sample CSV download, invitation generation & revocation) and **Student** workflows (`/join/:token` activation with explicit consent, peer connection add/remove, Baseline vs. Updated GCN prediction comparison, Gradient x Input explainability, and prediction history).
  - Governance pages and branding: `/favicon.svg`, `/privacy` ([frontend/privacy.html](frontend/privacy.html)), and `/terms` ([frontend/terms.html](frontend/terms.html)).
- **Backend (`backend/`)**:
  - Express `4.21` + Mongoose `8.9` REST API with JWT auth, role guards, rate limiting, Helmet CSP, centralized error handling, community membership enforcement, and ML proxy routes.
  - Transductive community graph forwarding (`POST /api/predict` sends the requesting student, all community peer records, and community edges so peer connections participate in GCN message passing).
- **ML & GNN Service (`ml-service/`)**:
  - FastAPI service (`app/main.py`) backed by modular PyTorch models (`app/models.py`), cached graph runtime & explainability (`app/graph_engine.py`), and reproducible benchmarking (`app/benchmarks.py`).
  - **Checkpoint (`ml-service/models/social_influence_gcn_model.pth`)**: 2-layer GCN (`512 -> 64 -> 64 -> 3`, `37,187` parameters, `dropout=0.3`, `target_column='behaviour_category'`) with 512-term TF-IDF vocabulary (`ngram_range=(1,2)`, `sublinear_tf=True`) and saved IDF vector, predicting `['Catalyst', 'Collaborator', 'Observer']` (`class_to_index`: `{'Catalyst': 0, 'Collaborator': 1, 'Observer': 2}`). Previous checkpoint is backed up in `ml-service/models/backup/`.
  - **Reference Dataset (`ml-service/data/`)**:
    - `base_students.csv`: 600 students (`USR10001` to `USR10600`), 6 engagement columns, `behaviour_category` target column (`Collaborator`: 303, `Catalyst`: 186, `Observer`: 111), 0 missing values. Previous dataset backed up in `ml-service/data/backup/`.
    - `friendship_edges.csv`: 3,117 undirected edges across all 600 nodes (`1` connected component, `0` self-loops, `56.43%` `behaviour_category` edge homophily, `0.1488` class assortativity).
    - `historical_predictions.csv`: 500 batch predictions (`USR10601` to `USR11100`, matching `Dataset/digital_engagement_dataset_new_users.csv`) with columns `catalyst_probability`, `collaborator_probability`, `observer_probability`, `predicted_category` (`Catalyst`: 206, `Collaborator`: 194, `Observer`: 100). Legacy `good`/`bad`/`average` files are backed up in `ml-service/data/backup/`.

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

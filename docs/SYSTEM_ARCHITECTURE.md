# Edunexus: System Architecture & Data Flow

## 1. Repository File Inventory
- `frontend/index.html`, `frontend/assets/app.js`, `frontend/assets/style.css`: Vanilla HTML/CSS/JS workspace (tabs for Sign In, Student Activation at `/join/:token`, Teacher Setup, Community & Invitation management, CSV Roster Import, Interactive Canvas Graph Explorer, Prediction & Explainability analysis, and GNN Benchmarks).
- `backend/src/server.js`: Express entry point, Helmet CSP, CORS, rate limiting, `/health`, `/join/:token` SPA fallback, and centralized error middleware.
- `backend/src/middleware/auth.js`: Bearer JWT verification and role guard (`teacher` | `student`).
- `backend/src/models/index.js`: Mongoose schemas and indexes (`User`, `Community`, `Invite`, `Connection`, `Prediction`, `StudentRecord`).
- `backend/src/routes/api.js`: REST API endpoints for auth, communities, CSV import, invitations, connections, predictions, explainability, and ML proxies.
- `backend/src/services/ml.js`: HTTP client calling the Python FastAPI service with abort timeout and structured error translation.
- `ml-service/app/main.py`: FastAPI service (`/health`, `/reload`, `/predict`, `/explain`, `/graph/summary`, `/benchmarks`).
- `ml-service/app/models.py`: PyTorch modules (`GraphConvolution`, `GCN`, `MLPBaseline`, `GraphSAGELayer`, `GraphSAGE`, `GATLayer`, `GAT`).
- `ml-service/app/graph_engine.py`: Cached `GraphRuntime`, TF-IDF vectorization, symmetric normalized adjacency, transductive community-graph inference, Gradient × Input explainability, and NetworkX graph summary.
- `ml-service/app/benchmarks.py`: Reproducible evaluation harness on the 480/120 split.

## 2. System Architecture Diagram

```mermaid
flowchart LR
    UI["Frontend UI (Vanilla JS + Canvas)<br/>http://localhost:5000"] -->|"REST JSON + Bearer JWT"| API["Express API<br/>backend/src/server.js"]
    API -->|"Mongoose ODM"| DB[("MongoDB 8.0<br/>127.0.0.1:27017")]
    API -->|"HTTP JSON (15s timeout)<br/>/predict, /explain, /benchmarks"| ML["FastAPI ML Service<br/>127.0.0.1:8000"]
    ML -->|"Startup Cache"| Data["base_students.csv (600)<br/>friendship_edges.csv (3,117)<br/>historical_predictions.csv"]
    ML -->|"PyTorch Eval"| Model["social_influence_gcn_model.pth<br/>GCN (512->64->64->3)"]
```

## 3. Transductive Prediction Data Flow

```mermaid
sequenceDiagram
    participant S as Student Browser
    participant B as Express Backend
    participant M as MongoDB
    participant P as FastAPI GCN Service

    S->>B: POST /api/predict {communityId, kind: "updated"}
    B->>M: Verify membership + fetch all community StudentRecords & Connections
    B->>P: POST /predict {student, community_students, edges, kind}
    P->>P: Append community_students to 600 cached base nodes
    P->>P: Build D^-1/2 (A + I) D^-1/2 with base + community edges
    P-->>B: {predicted_class, probabilities, graph, limitations}
    B->>M: Save Prediction document
    B-->>S: JSON response rendered in UI
```

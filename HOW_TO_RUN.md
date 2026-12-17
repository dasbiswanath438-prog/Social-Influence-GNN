# How to Run Edunexus

Complete step-by-step instructions to set up, start, verify, and use every component of **Edunexus** (MongoDB, Python FastAPI GNN Service, Node/Express Backend, and Web UI) on Windows PowerShell.

---

## 1. Prerequisites

Ensure the following tools are installed:
- **Node.js 20+** (verified on `v24.22.0`)
- **Python 3.12** (recommended for PyTorch wheels; verified on `3.12.3`)
- **Docker Desktop** (for running `mongo:8.0`, or a local MongoDB 8.0 service listening on `127.0.0.1:27017`)

> **Windows PowerShell note:** If `npm` fails with `AuthorizationManager check failed` (because PowerShell ExecutionPolicy blocks `npm.ps1`), use `npm.cmd` instead.

---

## 2. First-Time Environment Setup

Run these steps once from the repository root (`Social-Influence-GNN/`).

### Step A: Start MongoDB (`127.0.0.1:27017`)
```powershell
docker run -d --name social-influence-mongo -p 127.0.0.1:27017:27017 -v social_influence_mongo_data:/data/db mongo:8.0
```
Verify it is running:
```powershell
docker ps --filter "name=social-influence-mongo"
```

### Step B: Set Up the Python ML Service (`ml-service/`)
```powershell
cd ml-service
Copy-Item .env.example .env
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
cd ..
```
Check that the required model and CSV files exist:
- `ml-service/models/social_influence_gcn_model.pth` (`InductiveTwoHopGCN`, `287 -> 48 -> 48 -> 3`)
- `ml-service/data/base_students.csv` (600 rows, `USR10001`–`USR10600`)
- `ml-service/data/friendship_edges.csv` (2,802 edges)
- `ml-service/data/historical_predictions.csv` (300 disjoint inductive validation rows, `USR20001`–`USR20300`)

### Step C: Set Up the Node/Express Backend (`backend/`)
```powershell
cd backend
Copy-Item .env.example .env
npm.cmd install
```
Generate strong random values for `JWT_SECRET` and `TEACHER_SETUP_KEY` inside `backend/.env` (or edit `backend/.env` manually with unique secrets):
```powershell
node -e "const fs=require('fs'),c=require('crypto');const env=['PORT=5000','MONGODB_URI=mongodb://127.0.0.1:27017/social_influence_gnn','JWT_SECRET='+c.randomBytes(32).toString('hex'),'ML_SERVICE_URL=http://127.0.0.1:8000','INVITE_BASE_URL=http://localhost:5000/join','PUBLIC_DOMAIN=','CORS_ORIGINS=','TEACHER_SETUP_KEY='+c.randomBytes(24).toString('hex')].join('\n')+'\n';fs.writeFileSync('.env',env);console.log('backend/.env configured');"
cd ..
```

---

## 3. Starting All Services (Normal Daily Run)

Start services in this exact dependency order using separate PowerShell terminals:

### Terminal 1: Ensure MongoDB is Running
```powershell
docker start social-influence-mongo
```

### Terminal 2: Start Python FastAPI ML Service (Port `8000`)
```powershell
cd ml-service
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```
Wait until you see:
`Application startup complete.` and `Uvicorn running on http://127.0.0.1:8000`

### Terminal 3: Start Node/Express Backend & Frontend (Port `5000`)
```powershell
cd backend
npm.cmd start
```
Wait until you see:
`Backend running at http://localhost:5000`

### Step 4: Verify Health
Open `http://localhost:5000/health` in your browser or run:
```powershell
Invoke-RestMethod -Uri http://localhost:5000/health | ConvertTo-Json -Depth 4
```
Expected fields:
- `"status": "ok"`
- `"database": "connected"`
- `"mlService.reachable": true`
- `"mlService.model_loaded": true`
- `"mlService.base_dataset_present": true`

---

## 4. Using the Application End-to-End

1. Open **http://localhost:5000** in your browser.
   - Without signing in, you can immediately explore the **Interactive Network Explorer** (120-node BFS sample of the 600-node reference network) and the **GNN Architecture Benchmarks & Ablation** table.
   - Footer links open `/privacy` (Privacy Policy) and `/terms` (Terms & Conditions).
2. **Create First Teacher Account**:
   - Go to **Account Access -> Teacher Setup**.
   - Enter Name, Email, a 10+ character Password, and the `TEACHER_SETUP_KEY` value from `backend/.env`.
3. **Sign In as Teacher**:
   - Switch to **Sign In** and log in with the teacher email and password.
4. **Create a Community & Import Roster**:
   - Under **Communities, Rosters & Invitations**, create a community (e.g., `MCA Cohort 2026`).
   - Under **Import Student Feature Roster**, click **Download Sample CSV** (or select your own CSV with `student_id`, `name`, and the 6 engagement columns) and click **Validate & Import Roster**.
5. **Invite & Activate a Student**:
   - Under **Invitations & Roster Preview**, click **Generate Invite Link**.
   - Open the generated `/join/<token>` link (or copy the token into **Account Access -> Student Activation**), enter a `student_id` from the imported CSV, set a 10+ character password, accept the consent checkbox, and activate.
6. **Declare Peer Connections & Run GCN Predictions**:
   - Sign in with the activated `student_id` and password.
   - Under **Prediction Analysis**, click **Run Baseline (Isolated)** to evaluate the student's 6 features with self-loop only.
   - Under **Student Connections**, connect to one or more imported community peers.
   - Click **Run Updated (With Graph)** to run `InductiveTwoHopGCN` inference across the community graph and inspect the probability shift (`pp`) and **Explain Latest** (6-feature masking sensitivity, `Gradient x Input` hybrid attributions, learned hop gates, and connected peer classes).

---

## 5. Running Automated Tests & Benchmarks

### Backend Integration Tests
Requires MongoDB running on `127.0.0.1:27017`:
```powershell
cd backend
npm.cmd test
```

### ML Service Unit & Reproducibility Tests
```powershell
cd ml-service
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

### Regenerate Multi-Model GNN Benchmarks
Evaluates the active `InductiveTwoHopGCN` (including disjoint validation on `historical_predictions.csv` and no-edges ablation) alongside baseline models (`Logistic Regression`, `2-Layer MLP`, `Retrained InductiveTwoHopGCN`, `Vanilla GCN`, `GraphSAGE`, `GAT`) and saves `ml-service/models/benchmark_results.json`:
```powershell
cd ml-service
.\.venv\Scripts\python.exe -m app.benchmarks
```

### Frontend JS Syntax Check
```powershell
node --check .\frontend\assets\app.js
```

---

## 6. Stopping & Restarting Services

- Stop `uvicorn` and `npm.cmd start` with `Ctrl + C` in their respective terminals.
- Stop MongoDB container (preserves data volume `social_influence_mongo_data`):
  ```powershell
  docker stop social-influence-mongo
  ```
- Restart MongoDB later:
  ```powershell
  docker start social-influence-mongo
  ```

---

## 7. Troubleshooting

| Symptom | Cause | Fix |
| :--- | :--- | :--- |
| `npm : AuthorizationManager check failed` | PowerShell blocks `npm.ps1` | Use `npm.cmd` (`npm.cmd install`, `npm.cmd start`, `npm.cmd test`) |
| `py -3.15` fails installing `torch` | Python 3.15 lacks prebuilt ML wheels | Use Python 3.12 (`py -3.12 -m venv .venv`) |
| `MongoDB connection failed` | Container stopped or port `27017` closed | Run `docker start social-influence-mongo` |
| `mlService.reachable: false` | FastAPI server not started on port `8000` | Start `uvicorn app.main:app --host 127.0.0.1 --port 8000` inside `ml-service/` |
| `403 Invalid setup key` on teacher setup | Key mismatch or missing `TEACHER_SETUP_KEY` | Copy exact `TEACHER_SETUP_KEY` from `backend/.env` |

# Edunexus Local Setup & Runbook (Windows)

## Prerequisites
- **Node.js**: `v20+` (verified on `v24.22.0`; use `npm.cmd` if PowerShell execution policy blocks `npm.ps1`).
- **Python**: `3.12.x` recommended (`3.12.3` verified; default `3.15` may lack prebuilt ML wheels).
- **MongoDB**: Local MongoDB 8.0 or Docker Desktop (`mongo:8.0` verified).

## 1. Start MongoDB
```powershell
docker run -d --name social-influence-mongo -p 127.0.0.1:27017:27017 -v social_influence_mongo_data:/data/db mongo:8.0
```
If the container already exists:
```powershell
docker start social-influence-mongo
```

## 2. Configure & Start ML Service
```powershell
cd ml-service
Copy-Item .env.example .env
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```
Verify: `http://127.0.0.1:8000/health` should show `"model_loaded": true` and `"base_dataset_present": true`.

## 3. Configure & Start Backend
```powershell
cd backend
Copy-Item .env.example .env
# Edit .env with strong random JWT_SECRET and TEACHER_SETUP_KEY values
npm.cmd install
npm.cmd start
```
Verify: `http://localhost:5000/health` should show `"database": "connected"` and `"mlService": { "reachable": true, "model_loaded": true }`.

## 4. Environment Variables
### `backend/.env`
- `PORT` (default `5000`)
- `MONGODB_URI` (default `mongodb://127.0.0.1:27017/social_influence_gnn`)
- `JWT_SECRET` (required random secret)
- `ML_SERVICE_URL` (default `http://127.0.0.1:8000`)
- `INVITE_BASE_URL` (default `http://localhost:5000/join`)
- `TEACHER_SETUP_KEY` (required secret for `/api/auth/setup-teacher`)

### `ml-service/.env`
- `MODEL_PATH` (default `./models/social_influence_gcn_model.pth`)
- `BASE_STUDENT_DATA` (default `./data/base_students.csv`)
- `BASE_EDGE_DATA` (default `./data/friendship_edges.csv`)

## 5. Verification Commands
```powershell
# Backend integration tests (requires MongoDB on 127.0.0.1:27017)
cd backend; npm.cmd test

# ML unit & reproducibility tests
cd ml-service; .\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

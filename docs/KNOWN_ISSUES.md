# Known Issues, Security Audit & Future Enhancements

## 1. Resolved Issues (Fixed in Current Codebase)
- **Backend Startup Crash**: Fixed `Connection.index` / `StudentRecord.index` called on Mongoose Models instead of Schemas in `backend/src/models/index.js`, and removed duplicate `sparse: true` field index warnings.
- **ML Service Startup Crash**: Fixed `TfidfVectorizer.vocabulary_` accessed before `.fit()` in `ml-service/app/graph_engine.py`.
- **Community Graph Disconnection**: Fixed `POST /api/predict` + `/predict` silently dropping edges between community students by forwarding `community_students` alongside `edges`.
- **Authorization & Setup Hardening**: Added community membership checks on `GET /api/connections/:communityId` and `POST /api/predict`, non-empty `TEACHER_SETUP_KEY` guard with constant-time comparison, per-route async error forwarding, and removed unused `multer` from `backend/package.json`.
- **CORS & SPA Invite Routing**: Added backend ML proxies (`/api/ml/*`), FastAPI `CORSMiddleware`, and `/join/:token` static HTML route.

## 2. Current Prototype Limitations & Security Notes
- **No Institutional Email / SMTP Verification**: No SMTP server, email templates, or OTP verification exist in this repository. Invitation tokens do not independently verify student identity. Production deployment requires institutional SSO or verified email OTP.
- **No Password Reset / Account Deletion UI**: Consent acceptance (`version: "1.0"`) is recorded at student activation, and students can remove connections (`DELETE /api/connections`), but full consent withdrawal / account erasure workflows are not yet implemented.
- **JWT Storage**: The frontend stores the 8-hour JWT in `localStorage` (`sig_token`). Production deployment should migrate to `HttpOnly`, `SameSite=Lax` cookies with CSRF protection.
- **Dense Matrix Multiplication**: `ml-service` uses dense `(N x N)` adjacency tensors (`600 x 600` base + community nodes), which is fast (<10 ms) at ~600–2,000 nodes but would require sparse COO/CSR tensors (`torch.sparse_coo_tensor` or PyTorch Geometric) for large graphs (>10,000 nodes).

## 3. Future Enhancements
- Sparse graph message passing for scale beyond 10,000 nodes.
- Teacher-reviewed institutional verification & audit logging.
- Hyperparameter experimentation UI and dataset upload validation for retraining custom GCN/GAT checkpoints.
- Full consent withdrawal and data export/deletion endpoints.

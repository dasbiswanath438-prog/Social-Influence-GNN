# Edunexus API Documentation

## Express Backend (`http://localhost:5000`)

### Health & SPA
- `GET /health`: Returns backend status, MongoDB connection state (`connected` | `disconnected`), and proxied ML service health.
- `GET /join/:token`: Serves `frontend/index.html` and pre-populates the student activation form with `:token`.

### Authentication & Onboarding
- `POST /api/auth/setup-teacher`: One-time teacher creation. Requires header `x-setup-key` matching `TEACHER_SETUP_KEY` and JSON `{name, email, password (10+ chars)}`.
- `POST /api/auth/login`: `{identifier (email or studentId), password}` -> `{token, user}`.
- `GET /api/me` *(Auth)*: Returns current authenticated user profile.
- `POST /api/students/activate`: `{token, studentId, name?, password (10+ chars), consent: true}` -> activates a student on the invited community's roster.

### Teacher Community & Roster Management
- `POST /api/communities` *(Teacher)*: `{name, department?}` -> creates a community.
- `GET /api/communities` *(Auth)*: Lists communities owned by teacher or joined by student.
- `POST /api/students/import` *(Teacher)*: `{communityId, csv}` -> validates and upserts student records (`student_id` or `user_id`, `name`, and 6 feature columns).
- `POST /api/invitations` *(Teacher)*: `{communityId, expiresInDays?}` -> returns `{id, token, inviteUrl, expiresAt, notice}`.
- `GET /api/invitations/:communityId` *(Teacher)*: Lists recent invitations for a community.
- `DELETE /api/invitations/:id` *(Teacher)*: Revokes an invitation.
- `GET /api/teacher/stats` *(Teacher)*: Returns `{communities, studentRecords, activatedStudents, connections, predictions}`.

### Graph Connections & Inference
- `GET /api/community/:id/members` *(Student | Teacher)*: Lists community members (`studentId`, `name`).
- `GET /api/community/:id/graph` *(Student | Teacher)*: Returns community nodes, degrees, and edges for the Interactive Graph Explorer.
- `POST /api/connections` *(Student)*: `{communityId, targetStudentId}` -> saves canonical undirected edge `(a, b)`.
- `DELETE /api/connections` *(Student)*: `{communityId, targetStudentId}` -> removes undirected edge.
- `GET /api/connections/:communityId` *(Authorized Member | Owner Teacher)*: Lists community edges.
- `POST /api/predict` *(Student)*: `{communityId, kind: "baseline" | "updated"}` -> forwards requesting student, all community peers, and edges (if `updated`) to ML service and persists `Prediction`.
- `GET /api/predictions/me` *(Student)*: Returns chronological prediction history.

### ML Research Proxies
- `GET /api/ml/health`: Proxies ML service `/health`.
- `GET /api/ml/graph-summary?limit=120` *(Auth)*: Returns base network topology metrics and a connected BFS subgraph sample.
- `GET /api/ml/benchmarks` *(Auth)*: Returns comparative 7-model evaluation results.
- `POST /api/ml/explain` *(Student)*: `{communityId, kind}` -> returns Gradient × Input TF-IDF term attributions and neighbor predictions.

## FastAPI ML Service (`http://127.0.0.1:8000`)
- `GET /health`
- `POST /reload`
- `POST /predict` (`{student, community_students, edges, kind}`)
- `POST /explain` (`{student, community_students, edges, kind}`)
- `GET /graph/summary?limit=120`
- `GET /benchmarks?refresh=false`

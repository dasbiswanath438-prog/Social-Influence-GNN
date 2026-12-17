const express = require('express');
const crypto = require('crypto');
const bcrypt = require('bcryptjs');
const jwt = require('jsonwebtoken');
const mongoose = require('mongoose');
const rateLimit = require('express-rate-limit');
const Papa = require('papaparse');
const auth = require('../middleware/auth');
const { ACTIVE_CLASSES, User, Community, Invite, Connection, Prediction, StudentRecord } = require('../models');
const mlService = require('../services/ml');

const router = express.Router();
const ACTIVE_MODEL_VERSION = 'inductive-2hop-gcn-v3';
const FEATURES = [
  'content_engagement_rate',
  'discussion_participation',
  'knowledge_sharing_frequency',
  'content_creation_rate',
  'interaction_diversity',
  'learning_activity'
];

const hash = (s) => crypto.createHash('sha256').update(s).digest('hex');
const asyncHandler = (fn) => (req, res, next) => Promise.resolve(fn(req, res, next)).catch(next);
const isValidId = (id) => mongoose.Types.ObjectId.isValid(String(id || ''));

const authLimiter = rateLimit({
  windowMs: 15 * 60 * 1000,
  max: 30,
  standardHeaders: true,
  legacyHeaders: false,
  message: { error: 'Too many authentication attempts. Please try again later.' }
});

function pickFeatures(record) {
  return Object.fromEntries(FEATURES.map((f) => [f, record[f]]));
}

async function authorizeCommunityAccess(userPayload, communityId) {
  if (!isValidId(communityId)) return null;
  if (userPayload.role === 'teacher') {
    return Community.findOne({ _id: communityId, teacherId: userPayload.id });
  }
  const user = await User.findById(userPayload.id).select('communityIds');
  if (!user || !user.communityIds.some((id) => String(id) === String(communityId))) {
    return null;
  }
  return Community.findById(communityId);
}

router.post('/auth/setup-teacher', authLimiter, asyncHandler(async (req, res) => {
  const configuredKey = (process.env.TEACHER_SETUP_KEY || '').trim();
  if (!configuredKey) {
    return res.status(503).json({ error: 'Teacher setup key is not configured on the server' });
  }
  const providedKey = String(req.headers['x-setup-key'] || '');
  if (
    providedKey.length !== configuredKey.length ||
    !crypto.timingSafeEqual(Buffer.from(providedKey), Buffer.from(configuredKey))
  ) {
    return res.status(403).json({ error: 'Invalid setup key' });
  }
  const name = String(req.body?.name || '').trim();
  const email = String(req.body?.email || '').trim().toLowerCase();
  const password = String(req.body?.password || '');
  if (!name || !email || !/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(email) || password.length < 10) {
    return res.status(400).json({ error: 'Valid name, email, and password (10+ chars) required' });
  }
  if (await User.findOne({ email })) {
    return res.status(409).json({ error: 'Email already registered' });
  }
  const user = await User.create({
    role: 'teacher',
    name,
    email,
    passwordHash: await bcrypt.hash(password, 12)
  });
  res.status(201).json({ message: 'Teacher account created', userId: user.id });
}));

router.post('/auth/login', authLimiter, asyncHandler(async (req, res) => {
  const identifier = String(req.body?.identifier || '').trim();
  const password = String(req.body?.password || '');
  if (!identifier || !password) {
    return res.status(400).json({ error: 'Identifier and password are required' });
  }
  const user = await User.findOne({
    $or: [{ email: identifier.toLowerCase() }, { studentId: identifier }]
  });
  if (!user || !(await bcrypt.compare(password, user.passwordHash))) {
    return res.status(401).json({ error: 'Invalid credentials' });
  }
  if (!process.env.JWT_SECRET) {
    return res.status(500).json({ error: 'JWT secret is not configured' });
  }
  const token = jwt.sign(
    { id: user.id, role: user.role, name: user.name, studentId: user.studentId },
    process.env.JWT_SECRET,
    { expiresIn: '8h' }
  );
  res.json({
    token,
    user: { id: user.id, name: user.name, role: user.role, studentId: user.studentId }
  });
}));

router.get('/me', auth(), asyncHandler(async (req, res) => {
  const user = await User.findById(req.user.id).select('role name email studentId communityIds consent');
  if (!user) return res.status(401).json({ error: 'User no longer exists' });
  res.json({
    user: {
      id: user.id,
      role: user.role,
      name: user.name,
      email: user.email,
      studentId: user.studentId,
      communityIds: user.communityIds
    }
  });
}));

router.post('/students/import', auth(['teacher']), asyncHandler(async (req, res) => {
  const { communityId, csv } = req.body || {};
  if (!isValidId(communityId) || typeof csv !== 'string' || !csv.trim()) {
    return res.status(400).json({ error: 'Valid communityId and CSV text required' });
  }
  const community = await Community.findOne({ _id: communityId, teacherId: req.user.id });
  if (!community) return res.status(404).json({ error: 'Community not found' });

  const parsed = Papa.parse(csv, { header: true, skipEmptyLines: true });
  const rows = parsed.data || [];
  const idCol = rows.length ? (rows[0].student_id !== undefined ? 'student_id' : (rows[0].user_id !== undefined ? 'user_id' : null)) : null;
  if (!idCol || !['name', ...FEATURES].every((k) => rows.length && Object.prototype.hasOwnProperty.call(rows[0], k))) {
    return res.status(400).json({
      error: 'CSV must contain student_id or user_id, name, and all six model feature columns',
      required: ['student_id', 'name', ...FEATURES]
    });
  }

  const ids = new Set();
  const valid = [];
  const rejected = [];
  rows.forEach((r, i) => {
    const id = String(r[idCol] || '').trim();
    const name = String(r.name || '').trim();
    if (!id || ids.has(id) || !name || FEATURES.some((f) => r[f] === undefined || String(r[f]).trim() === '')) {
      rejected.push({ row: i + 2, studentId: id, reason: 'Missing field or duplicate student ID' });
    } else {
      ids.add(id);
      valid.push({
        communityId,
        studentId: id,
        name,
        ...Object.fromEntries(FEATURES.map((f) => [f, String(r[f]).trim()]))
      });
    }
  });

  if (valid.length) {
    await StudentRecord.bulkWrite(
      valid.map((v) => ({
        updateOne: { filter: { communityId, studentId: v.studentId }, update: { $set: v }, upsert: true }
      }))
    );
  }
  community.studentIds = [...new Set([...(community.studentIds || []), ...valid.map((v) => v.studentId)])];
  await community.save();
  res.json({ imported: valid.length, rejected, columns: Object.keys(rows[0] || {}) });
}));

router.post('/communities', auth(['teacher']), asyncHandler(async (req, res) => {
  const name = String(req.body?.name || '').trim();
  const department = String(req.body?.department || '').trim();
  if (!name) return res.status(400).json({ error: 'Community name required' });
  const c = await Community.create({ name, department, teacherId: req.user.id });
  res.status(201).json(c);
}));

router.get('/communities', auth(), asyncHandler(async (req, res) => {
  const q = req.user.role === 'teacher'
    ? { teacherId: req.user.id }
    : { _id: { $in: (await User.findById(req.user.id).select('communityIds'))?.communityIds || [] } };
  res.json(await Community.find(q).select('name department studentIds createdAt').sort({ createdAt: -1 }));
}));

router.post('/invitations', auth(['teacher']), asyncHandler(async (req, res) => {
  const { communityId, expiresInDays = 7 } = req.body || {};
  if (!isValidId(communityId)) return res.status(400).json({ error: 'Valid communityId required' });
  const c = await Community.findOne({ _id: communityId, teacherId: req.user.id });
  if (!c) return res.status(404).json({ error: 'Community not found' });

  const token = crypto.randomBytes(32).toString('hex');
  const days = Number.isFinite(Number(expiresInDays)) ? Math.min(Math.max(Number(expiresInDays), 1), 30) : 7;
  const expiresAt = new Date(Date.now() + days * 86400000);
  const invite = await Invite.create({ tokenHash: hash(token), communityId, expiresAt, createdBy: req.user.id });
  const baseUrl = (process.env.INVITE_BASE_URL || 'http://localhost:5000/join').replace(/\/+$/, '');
  res.status(201).json({
    id: invite.id,
    token,
    inviteUrl: `${baseUrl}/${token}`,
    expiresAt,
    notice: 'Invitation link does not itself verify student identity.'
  });
}));

router.get('/invitations/:communityId', auth(['teacher']), asyncHandler(async (req, res) => {
  if (!isValidId(req.params.communityId)) return res.status(400).json({ error: 'Invalid community ID' });
  const c = await Community.findOne({ _id: req.params.communityId, teacherId: req.user.id });
  if (!c) return res.status(404).json({ error: 'Community not found' });
  const invites = await Invite.find({ communityId: c.id })
    .select('communityId expiresAt revoked createdAt')
    .sort({ createdAt: -1 })
    .limit(25);
  res.json(invites);
}));

router.delete('/invitations/:id', auth(['teacher']), asyncHandler(async (req, res) => {
  if (!isValidId(req.params.id)) return res.status(400).json({ error: 'Invalid invitation ID' });
  const invite = await Invite.findById(req.params.id);
  if (!invite) return res.status(404).json({ error: 'Invitation not found' });
  const c = await Community.findOne({ _id: invite.communityId, teacherId: req.user.id });
  if (!c) return res.status(403).json({ error: 'Forbidden' });
  invite.revoked = true;
  await invite.save();
  res.json({ message: 'Invitation revoked', id: invite.id });
}));

router.post('/students/activate', authLimiter, asyncHandler(async (req, res) => {
  const token = String(req.body?.token || '').trim();
  const studentId = String(req.body?.studentId || '').trim();
  const name = String(req.body?.name || '').trim();
  const password = String(req.body?.password || '');
  const consent = req.body?.consent;

  if (!token || !studentId || password.length < 10 || consent !== true) {
    return res.status(400).json({ error: 'Invite token, student ID, 10+ character password, and consent=true are required' });
  }
  const invite = await Invite.findOne({
    tokenHash: hash(token),
    revoked: false,
    expiresAt: { $gt: new Date() }
  });
  if (!invite) return res.status(400).json({ error: 'Invitation invalid or expired' });

  const c = await Community.findById(invite.communityId);
  if (!c || !c.studentIds.includes(studentId)) {
    return res.status(403).json({ error: 'Student ID is not on this community roster. Teacher verification is required.' });
  }
  if (await User.findOne({ studentId })) {
    return res.status(409).json({ error: 'Student account already exists' });
  }
  const rec = await StudentRecord.findOne({ communityId: c.id, studentId });
  if (!rec) return res.status(404).json({ error: 'Student record not found' });

  const user = await User.create({
    role: 'student',
    studentId,
    name: name || rec.name,
    passwordHash: await bcrypt.hash(password, 12),
    communityIds: [c.id],
    consent: { accepted: true, version: '1.0', acceptedAt: new Date() }
  });
  res.status(201).json({
    message: 'Account activated. Institutional identity verification should be completed by your institution before real deployment.',
    userId: user.id
  });
}));

router.get('/community/:id/members', auth(['student', 'teacher']), asyncHandler(async (req, res) => {
  const c = await authorizeCommunityAccess(req.user, req.params.id);
  if (!c) return res.status(404).json({ error: 'Community not found' });
  const members = await StudentRecord.find({ communityId: c.id }).select('studentId name').sort({ studentId: 1 });
  res.json(members);
}));

router.post('/connections', auth(['student']), asyncHandler(async (req, res) => {
  const communityId = String(req.body?.communityId || '').trim();
  const targetStudentId = String(req.body?.targetStudentId || '').trim();
  const me = req.user.studentId;
  if (!me || !targetStudentId || me === targetStudentId) {
    return res.status(400).json({ error: 'Invalid self-connection or missing target student ID' });
  }
  const c = await authorizeCommunityAccess(req.user, communityId);
  if (!c) return res.status(404).json({ error: 'Community not found' });

  const ids = [me, targetStudentId].sort();
  const [recA, recB] = await Promise.all([
    StudentRecord.findOne({ communityId, studentId: ids[0] }).select('_id'),
    StudentRecord.findOne({ communityId, studentId: ids[1] }).select('_id')
  ]);
  if (!recA || !recB) {
    return res.status(404).json({ error: 'Both students must be in this community' });
  }
  await Connection.updateOne(
    { communityId, a: ids[0], b: ids[1] },
    { $setOnInsert: { communityId, a: ids[0], b: ids[1], declaredBy: me } },
    { upsert: true }
  );
  res.status(201).json({ message: 'Undirected student-declared connection saved', source: ids[0], target: ids[1] });
}));

router.delete('/connections', auth(['student']), asyncHandler(async (req, res) => {
  const communityId = String(req.body?.communityId || '').trim();
  const targetStudentId = String(req.body?.targetStudentId || '').trim();
  const me = req.user.studentId;
  if (!me || !targetStudentId || me === targetStudentId) {
    return res.status(400).json({ error: 'Valid communityId and targetStudentId required' });
  }
  const c = await authorizeCommunityAccess(req.user, communityId);
  if (!c) return res.status(404).json({ error: 'Community not found' });

  const ids = [me, targetStudentId].sort();
  const deleted = await Connection.findOneAndDelete({ communityId, a: ids[0], b: ids[1] });
  if (!deleted) return res.status(404).json({ error: 'Connection not found' });
  res.json({ message: 'Connection removed', source: ids[0], target: ids[1] });
}));

router.get('/connections/:communityId', auth(), asyncHandler(async (req, res) => {
  const c = await authorizeCommunityAccess(req.user, req.params.communityId);
  if (!c) return res.status(404).json({ error: 'Community not found' });
  const edges = await Connection.find({ communityId: c.id }).sort({ createdAt: 1 });
  res.json(edges.map((e) => ({ source: e.a, target: e.b, declaredBy: e.declaredBy })));
}));

router.get('/community/:id/graph', auth(['student', 'teacher']), asyncHandler(async (req, res) => {
  const c = await authorizeCommunityAccess(req.user, req.params.id);
  if (!c) return res.status(404).json({ error: 'Community not found' });

  const [members, edges] = await Promise.all([
    StudentRecord.find({ communityId: c.id }).select('studentId name').lean(),
    Connection.find({ communityId: c.id }).lean()
  ]);

  const deg = new Map();
  edges.forEach((e) => {
    deg.set(e.a, (deg.get(e.a) || 0) + 1);
    deg.set(e.b, (deg.get(e.b) || 0) + 1);
  });

  res.json({
    community: { id: c.id, name: c.name, department: c.department },
    nodes: members.map((m) => ({
      id: m.studentId,
      label: m.name,
      degree: deg.get(m.studentId) || 0,
      isSelf: req.user.studentId === m.studentId
    })),
    edges: edges.map((e) => ({ source: e.a, target: e.b, declaredBy: e.declaredBy }))
  });
}));

router.post('/predict', auth(['student']), asyncHandler(async (req, res) => {
  const communityId = String(req.body?.communityId || '').trim();
  const kind = req.body?.kind || 'baseline';
  const studentId = req.user.studentId;
  if (!['baseline', 'updated'].includes(kind)) {
    return res.status(400).json({ error: 'Invalid prediction kind' });
  }
  const c = await authorizeCommunityAccess(req.user, communityId);
  if (!c) return res.status(404).json({ error: 'Community not found' });

  const [record, communityRecords, edges] = await Promise.all([
    StudentRecord.findOne({ communityId, studentId }).lean(),
    StudentRecord.find({ communityId }).lean(),
    Connection.find({ communityId }).lean()
  ]);
  if (!record) return res.status(404).json({ error: 'Student feature record unavailable' });

  const result = await mlService.predict({
    student: { student_id: studentId, ...pickFeatures(record) },
    community_students: communityRecords.map((r) => ({ student_id: r.studentId, ...pickFeatures(r) })),
    edges: kind === 'updated' ? edges.map((e) => ({ source_id: e.a, target_id: e.b })) : [],
    kind
  });

  const predictedClass = result?.predicted_class || result?.predicted_category;
  if (!ACTIVE_CLASSES.includes(predictedClass)) {
    const err = new Error(`Unexpected predicted class from ML service: ${predictedClass}`);
    err.status = 502;
    throw err;
  }
  const hasAllProbs = ACTIVE_CLASSES.every(
    (cls) => Number.isFinite(Number(result?.probabilities?.[cls]))
  );
  if (!hasAllProbs) {
    const err = new Error('ML service response missing valid active category probabilities');
    err.status = 502;
    throw err;
  }

  const graphVersion = edges.length;
  const saved = await Prediction.create({
    communityId,
    studentId,
    kind,
    probabilities: result.probabilities,
    predictedClass,
    modelVersion: result.model?.architecture ? `${ACTIVE_MODEL_VERSION}:${result.model.architecture}` : ACTIVE_MODEL_VERSION,
    classes: Array.isArray(result.model?.classes) && result.model.classes.length ? result.model.classes : ACTIVE_CLASSES,
    graphVersion,
    graphInfo: {
      nodes: result.graph?.nodes,
      baseEdges: result.graph?.base_edges,
      communityEdges: result.graph?.community_edges,
      effectiveStudentEdges: result.graph?.additional_edges
    }
  });
  res.json({
    prediction: { ...saved.toObject(), isLegacy: false },
    model: result.model,
    graph: result.graph,
    limitations: result.limitations
  });
}));

router.post('/ml/explain', auth(['student']), asyncHandler(async (req, res) => {
  const communityId = String(req.body?.communityId || '').trim();
  const kind = req.body?.kind || 'updated';
  const studentId = req.user.studentId;
  if (!['baseline', 'updated'].includes(kind)) {
    return res.status(400).json({ error: 'Invalid prediction kind' });
  }
  const c = await authorizeCommunityAccess(req.user, communityId);
  if (!c) return res.status(404).json({ error: 'Community not found' });

  const [record, communityRecords, edges] = await Promise.all([
    StudentRecord.findOne({ communityId, studentId }).lean(),
    StudentRecord.find({ communityId }).lean(),
    Connection.find({ communityId }).lean()
  ]);
  if (!record) return res.status(404).json({ error: 'Student feature record unavailable' });

  const result = await mlService.explain({
    student: { student_id: studentId, ...pickFeatures(record) },
    community_students: communityRecords.map((r) => ({ student_id: r.studentId, ...pickFeatures(r) })),
    edges: kind === 'updated' ? edges.map((e) => ({ source_id: e.a, target_id: e.b })) : [],
    kind
  });
  res.json(result);
}));

router.get('/predictions/me', auth(['student']), asyncHandler(async (req, res) => {
  const filter = { studentId: req.user.studentId };
  if (req.query.communityId && isValidId(req.query.communityId)) {
    filter.communityId = req.query.communityId;
  }
  const items = await Prediction.find(filter).sort({ createdAt: 1 }).lean();
  res.json(items.map((p) => {
    const isLegacy = !ACTIVE_CLASSES.includes(p.predictedClass);
    return {
      ...p,
      isLegacy,
      modelVersion: p.modelVersion || (isLegacy ? 'legacy-gcn-v1' : ACTIVE_MODEL_VERSION)
    };
  }));
}));

router.get('/teacher/stats', auth(['teacher']), asyncHandler(async (req, res) => {
  const communities = await Community.find({ teacherId: req.user.id }).select('_id');
  const ids = communities.map((c) => c.id);
  const [studentRecords, connections, predictions, activatedStudents] = await Promise.all([
    StudentRecord.countDocuments({ communityId: { $in: ids } }),
    Connection.countDocuments({ communityId: { $in: ids } }),
    Prediction.countDocuments({ communityId: { $in: ids } }),
    User.countDocuments({ role: 'student', communityIds: { $in: ids } })
  ]);
  res.json({
    communities: communities.length,
    studentRecords,
    activatedStudents,
    connections,
    predictions
  });
}));

router.get('/ml/health', asyncHandler(async (_req, res) => {
  const health = await mlService.getHealth();
  res.json(health);
}));

router.get('/public/graph-summary', asyncHandler(async (req, res) => {
  const limit = Math.min(Math.max(Number(req.query.limit) || 120, 20), 600);
  const summary = await mlService.getGraphSummary(limit);
  // Strip personal names from unauthenticated public reference view; retain synthetic user IDs only.
  if (summary?.sample_subgraph?.nodes) {
    summary.sample_subgraph.nodes = summary.sample_subgraph.nodes.map((n) => ({
      id: n.id,
      label: n.id,
      class: n.class,
      degree: n.degree
    }));
  }
  res.json(summary);
}));

router.get('/public/benchmarks', asyncHandler(async (_req, res) => {
  res.json(await mlService.getBenchmarks());
}));

router.get('/public/model-info', asyncHandler(async (_req, res) => {
  res.json(await mlService.getModelInfo());
}));

router.get('/public/historical-predictions', asyncHandler(async (req, res) => {
  const limit = Math.min(Math.max(Number(req.query.limit) || 300, 1), 1000);
  res.json(await mlService.getHistoricalPredictions(limit));
}));

router.get('/ml/graph-summary', auth(), asyncHandler(async (req, res) => {
  const limit = Math.min(Math.max(Number(req.query.limit) || 120, 20), 600);
  res.json(await mlService.getGraphSummary(limit));
}));

router.get('/ml/benchmarks', auth(), asyncHandler(async (_req, res) => {
  res.json(await mlService.getBenchmarks());
}));

router.get('/ml/model-info', auth(), asyncHandler(async (_req, res) => {
  res.json(await mlService.getModelInfo());
}));

router.get('/ml/historical-predictions', auth(), asyncHandler(async (req, res) => {
  const limit = Math.min(Math.max(Number(req.query.limit) || 300, 1), 1000);
  res.json(await mlService.getHistoricalPredictions(limit));
}));

module.exports = router;

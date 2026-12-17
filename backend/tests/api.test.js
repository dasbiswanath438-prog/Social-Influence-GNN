const test = require('node:test');
const assert = require('node:assert/strict');
const http = require('node:http');
const mongoose = require('mongoose');
const path = require('node:path');

require('dotenv').config({ path: path.join(__dirname, '../.env') });
const app = require('../src/server');
const { User, Community, Invite, Connection, Prediction, StudentRecord } = require('../src/models');

let server;
let baseUrl;
let mlMockServer;
let originalMlUrl;
const testRunId = `test_${Date.now()}`;

async function req(method, urlPath, body, headers = {}) {
  const res = await fetch(`${baseUrl}${urlPath}`, {
    method,
    headers: {
      ...(body !== undefined ? { 'Content-Type': 'application/json' } : {}),
      ...headers
    },
    body: body !== undefined ? JSON.stringify(body) : undefined
  });
  const data = await res.json().catch(() => ({}));
  return { status: res.status, data };
}

test.before(async () => {
  process.env.JWT_SECRET = process.env.JWT_SECRET || 'test-jwt-secret-long-enough-123456';
  process.env.TEACHER_SETUP_KEY = process.env.TEACHER_SETUP_KEY || 'test-setup-key-123456';
  originalMlUrl = process.env.ML_SERVICE_URL;

  mlMockServer = http.createServer((request, response) => {
    let raw = '';
    request.on('data', (chunk) => { raw += chunk; });
    request.on('end', () => {
      if (request.url === '/health') {
        response.writeHead(200, { 'Content-Type': 'application/json' });
        response.end(JSON.stringify({
          status: 'ok',
          model_loaded: true,
          base_dataset_present: true,
          architecture: 'InductiveTwoHopGCN (287->48->48->3)',
          layer_dimensions: [287, 48, 48, 3],
          classes: ['Catalyst', 'Collaborator', 'Observer']
        }));
        return;
      }
      if (request.url === '/model-info') {
        response.writeHead(200, { 'Content-Type': 'application/json' });
        response.end(JSON.stringify({
          architecture: 'InductiveTwoHopGCN',
          layer_dimensions: [287, 48, 48, 3],
          input_features: 287,
          hidden_features: 48,
          num_classes: 3,
          classes: ['Catalyst', 'Collaborator', 'Observer']
        }));
        return;
      }
      if (request.url.startsWith('/historical-predictions')) {
        response.writeHead(200, { 'Content-Type': 'application/json' });
        response.end(JSON.stringify({
          summary: { present: true, total_records: 300, disjoint_from_base_graph: true, accuracy: 0.92 },
          records: []
        }));
        return;
      }
      if (request.url === '/predict') {
        const payload = JSON.parse(raw || '{}');
        const hasCommunityPeers = Array.isArray(payload.community_students) && payload.community_students.length >= 2;
        const hasEdges = Array.isArray(payload.edges) && payload.edges.length > 0;
        assert.ok(hasCommunityPeers, 'Backend must forward community_students for transductive graph inference');
        response.writeHead(200, { 'Content-Type': 'application/json' });
        response.end(JSON.stringify({
          predicted_class: hasEdges ? 'Collaborator' : 'Observer',
          predicted_category: hasEdges ? 'Collaborator' : 'Observer',
          probabilities: hasEdges
            ? { Catalyst: 18.0, Collaborator: 72.5, Observer: 9.5 }
            : { Catalyst: 15.0, Collaborator: 30.0, Observer: 55.0 },
          kind: payload.kind || 'baseline',
          model: {
            architecture: 'InductiveTwoHopGCN',
            layer_dimensions: [287, 48, 48, 3],
            classes: ['Catalyst', 'Collaborator', 'Observer'],
            inference_only: true
          },
          graph: {
            nodes: 602,
            base_edges: 3117,
            community_edges: payload.edges.length,
            additional_edges: payload.edges.length
          },
          limitations: ['Test mock limitation']
        }));
        return;
      }
      if (request.url === '/explain') {
        const payload = JSON.parse(raw || '{}');
        response.writeHead(200, { 'Content-Type': 'application/json' });
        response.end(JSON.stringify({
          student_id: payload.student?.student_id,
          kind: payload.kind || 'updated',
          predicted_class: 'Collaborator',
          classes: ['Catalyst', 'Collaborator', 'Observer'],
          baseline_probabilities: { Catalyst: 15.0, Collaborator: 30.0, Observer: 55.0 },
          updated_probabilities: { Catalyst: 18.0, Collaborator: 72.5, Observer: 9.5 },
          graph_shift_delta: { Catalyst: 3.0, Collaborator: 42.5, Observer: -45.5 },
          top_tfidf_attributions: [{ term: 'discord', tfidf_weight: 0.42, attribution: 0.015, direction: 'supports' }],
          neighbors: [],
          graph: { nodes: 602, community_edges: payload.edges?.length || 0, direct_edges: payload.edges?.length || 0 }
        }));
        return;
      }
      response.writeHead(404);
      response.end();
    });
  });

  await new Promise((resolve) => mlMockServer.listen(0, '127.0.0.1', resolve));
  const mlPort = mlMockServer.address().port;
  process.env.ML_SERVICE_URL = `http://127.0.0.1:${mlPort}`;

  const mongoUri = process.env.MONGODB_URI || 'mongodb://127.0.0.1:27017/social_influence_gnn';
  await mongoose.connect(mongoUri);

  server = app.listen(0, '127.0.0.1');
  await new Promise((resolve) => server.once('listening', resolve));
  baseUrl = `http://127.0.0.1:${server.address().port}`;
});

test.after(async () => {
  await Promise.all([
    User.deleteMany({ $or: [{ email: new RegExp(testRunId) }, { studentId: new RegExp(`^${testRunId}`) }] }),
    Community.deleteMany({ name: new RegExp(testRunId) }),
    StudentRecord.deleteMany({ studentId: new RegExp(`^${testRunId}`) }),
    Connection.deleteMany({ a: new RegExp(`^${testRunId}`) }),
    Prediction.deleteMany({ studentId: new RegExp(`^${testRunId}`) })
  ]);
  if (server) await new Promise((resolve) => server.close(resolve));
  if (mlMockServer) await new Promise((resolve) => mlMockServer.close(resolve));
  process.env.ML_SERVICE_URL = originalMlUrl;
  await mongoose.disconnect();
});

test('full teacher-student onboarding, authorization, connection, and prediction flow', async () => {
  const health = await req('GET', '/health');
  assert.equal(health.status, 200);
  assert.equal(health.data.database, 'connected');
  assert.equal(health.data.mlService.model_loaded, true);

  // Reject missing or wrong teacher setup key
  const unauthorizedSetup = await req('POST', '/api/auth/setup-teacher', {
    name: 'Unauthorized Teacher',
    email: `${testRunId}@example.edu`,
    password: 'StrongPassword123!'
  });
  assert.equal(unauthorizedSetup.status, 403);

  // Create teacher
  const teacherEmail = `${testRunId}_teacher@example.edu`;
  const setupRes = await req(
    'POST',
    '/api/auth/setup-teacher',
    { name: 'Test Teacher', email: teacherEmail, password: 'StrongPassword123!' },
    { 'x-setup-key': process.env.TEACHER_SETUP_KEY }
  );
  assert.equal(setupRes.status, 201);

  const teacherLogin = await req('POST', '/api/auth/login', {
    identifier: teacherEmail,
    password: 'StrongPassword123!'
  });
  assert.equal(teacherLogin.status, 200);
  const teacherToken = teacherLogin.data.token;
  const teacherAuth = { Authorization: `Bearer ${teacherToken}` };

  // Create community
  const commRes = await req('POST', '/api/communities', { name: `Comm ${testRunId}`, department: 'CS' }, teacherAuth);
  assert.equal(commRes.status, 201);
  const communityId = commRes.data._id;

  // Import two students
  const s1 = `${testRunId}_S1`;
  const s2 = `${testRunId}_S2`;
  const csv = [
    'student_id,name,content_engagement_rate,discussion_participation,knowledge_sharing_frequency,content_creation_rate,interaction_diversity,learning_activity',
    `${s1},Alice,"{\\"Discord\\": 50}","Active daily","Shares weekly","Occasional","{\\"Education\\": 80}","{\\"Online courses\\": 100}"`,
    `${s2},Bob,"{\\"YouTube\\": 70}","Rarely joins","Never shares","Consumer","{\\"Sports\\": 60}","{\\"Podcasts\\": 100}"`
  ].join('\n');

  const importRes = await req('POST', '/api/students/import', { communityId, csv }, teacherAuth);
  assert.equal(importRes.status, 200);
  assert.equal(importRes.data.imported, 2);

  // Create invite
  const inviteRes = await req('POST', '/api/invitations', { communityId, expiresInDays: 7 }, teacherAuth);
  assert.equal(inviteRes.status, 201);
  assert.ok(inviteRes.data.token);

  // Activate student 1 (requires consent=true)
  const badActivate = await req('POST', '/api/students/activate', {
    token: inviteRes.data.token,
    studentId: s1,
    password: 'StudentPass123!',
    consent: false
  });
  assert.equal(badActivate.status, 400);

  const activateRes = await req('POST', '/api/students/activate', {
    token: inviteRes.data.token,
    studentId: s1,
    password: 'StudentPass123!',
    consent: true
  });
  assert.equal(activateRes.status, 201);

  const studentLogin = await req('POST', '/api/auth/login', {
    identifier: s1,
    password: 'StudentPass123!'
  });
  assert.equal(studentLogin.status, 200);
  const studentAuth = { Authorization: `Bearer ${studentLogin.data.token}` };

  // Unauthorized teacher/outsider cannot read another community's connections
  const unauthConn = await req('GET', `/api/connections/${communityId}`);
  assert.equal(unauthConn.status, 401);

  // Student runs baseline prediction
  const basePred = await req('POST', '/api/predict', { communityId, kind: 'baseline' }, studentAuth);
  assert.equal(basePred.status, 200);
  assert.equal(basePred.data.prediction.predictedClass, 'Observer');
  assert.equal(basePred.data.prediction.isLegacy, false);

  // Student declares undirected connection to S2
  const connRes = await req('POST', '/api/connections', { communityId, targetStudentId: s2 }, studentAuth);
  assert.equal(connRes.status, 201);

  // Student runs updated prediction with community graph
  const updPred = await req('POST', '/api/predict', { communityId, kind: 'updated' }, studentAuth);
  assert.equal(updPred.status, 200);
  assert.equal(updPred.data.prediction.predictedClass, 'Collaborator');
  assert.equal(updPred.data.graph.community_edges, 1);

  // Student runs explainability
  const explRes = await req('POST', '/api/ml/explain', { communityId, kind: 'updated' }, studentAuth);
  assert.equal(explRes.status, 200);
  assert.equal(explRes.data.predicted_class, 'Collaborator');

  // Public model-info & historical-predictions proxies
  const modelInfoRes = await req('GET', '/api/public/model-info');
  assert.equal(modelInfoRes.status, 200);
  assert.deepEqual(modelInfoRes.data.layer_dimensions, [287, 48, 48, 3]);

  const histPubRes = await req('GET', '/api/public/historical-predictions?limit=10');
  assert.equal(histPubRes.status, 200);
  assert.equal(histPubRes.data.summary.total_records, 300);

  // Legacy predictions stored in MongoDB remain readable without silent relabelling
  await Prediction.create({
    communityId,
    studentId: s1,
    kind: 'baseline',
    probabilities: { good: 70.0, bad: 10.0, average: 20.0 },
    predictedClass: 'good',
    graphVersion: 0
  });
  const histRes = await req('GET', '/api/predictions/me', undefined, studentAuth);
  assert.equal(histRes.status, 200);
  const legacyItem = histRes.data.find((p) => p.predictedClass === 'good');
  assert.ok(legacyItem, 'Legacy prediction should remain readable');
  assert.equal(legacyItem.isLegacy, true);
  assert.equal(legacyItem.probabilities.good, 70.0);

  // Student can remove connection
  const delConn = await req('DELETE', '/api/connections', { communityId, targetStudentId: s2 }, studentAuth);
  assert.equal(delConn.status, 200);
});

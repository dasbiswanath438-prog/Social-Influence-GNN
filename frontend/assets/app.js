(() => {
  let token = localStorage.getItem('sig_token') || '';
  let currentUser = null;
  let communities = [];
  let activeCommunityId = localStorage.getItem('sig_community') || '';
  let cachedBenchmarks = null;
  let activeClasses = ['Catalyst', 'Collaborator', 'Observer'];

  const $ = (sel) => document.querySelector(sel);
  const $$ = (sel) => Array.from(document.querySelectorAll(sel));

  function classKey(cls) {
    return String(cls || '').trim().toLowerCase();
  }

  function esc(s) {
    return String(s ?? '').replace(/[&<>"']/g, (c) => ({
      '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'
    }[c]));
  }

  function setMsg(el, text, isErr = false) {
    if (!el) return;
    el.textContent = text || '';
    el.classList.remove('ok', 'err');
    if (text) el.classList.add(isErr ? 'err' : 'ok');
  }

  async function api(path, opts = {}) {
    const headers = { 'Content-Type': 'application/json', ...(opts.headers || {}) };
    if (token) headers.Authorization = 'Bearer ' + token;
    const res = await fetch('/api' + path, { ...opts, headers });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.error || `Request failed (${res.status})`);
    return data;
  }

  // ---- Auth tabs & /join/<token> detection ----
  function switchAuthTab(targetId) {
    $$('[data-auth-tab]').forEach((btn) => {
      btn.classList.toggle('active', btn.dataset.authTab === targetId);
    });
    $$('.auth-pane').forEach((pane) => {
      pane.classList.toggle('hidden', pane.id !== targetId);
    });
  }

  $$('[data-auth-tab]').forEach((btn) => {
    btn.addEventListener('click', () => switchAuthTab(btn.dataset.authTab));
  });

  const joinMatch = window.location.pathname.match(/^\/join\/([a-fA-F0-9]+)$/);
  if (joinMatch) {
    $('#inviteTokenInput').value = joinMatch[1];
    switchAuthTab('activatePanel');
  }

  // ---- Navigation highlight ----
  $$('nav a').forEach((link) => {
    link.addEventListener('click', () => {
      $$('nav a').forEach((a) => a.classList.remove('active'));
      link.classList.add('active');
    });
  });

  // ---- Health & Telemetry ----
  async function loadHealth() {
    try {
      const h = await fetch('/health').then((r) => r.json());
      $('#dbStat').textContent = h.database === 'connected' ? 'Connected' : 'Disconnected';
      const ml = h.mlService || {};
      if (ml.reachable && ml.model_loaded) {
        if (Array.isArray(ml.classes) && ml.classes.length === 3) {
          activeClasses = ml.classes.map(String);
        }
        $('#modelStat').textContent = 'Loaded';
        $('#modelMeta').textContent = `${ml.architecture || 'InductiveTwoHopGCN (287->48->48->3)'} (${ml.device || 'cpu'}) | ${activeClasses.join(', ')}`;
      } else {
        $('#modelStat').textContent = ml.reachable ? 'Error' : 'Offline';
        $('#modelMeta').textContent = ml.load_error || ml.error || 'Start uvicorn on port 8000';
      }
      if (ml.base_dataset_present) {
        $('#dataStat').textContent = `${ml.base_node_count || 600} nodes`;
        $('#dataMeta').textContent = `${ml.base_edge_count || 2802} edges | ${ml.historical_prediction_count || 300} disjoint val`;
        $('#statusNotice').textContent = 'Backend, MongoDB, and PyTorch InductiveTwoHopGCN inference service are ready.';
      } else {
        $('#dataStat').textContent = 'Missing';
        $('#dataMeta').textContent = 'Requires base_students.csv';
        $('#statusNotice').textContent = 'ML service reachable, but base_students.csv is missing or ML service is offline.';
      }
    } catch {
      $('#dbStat').textContent = 'Unavailable';
      $('#modelStat').textContent = 'Unavailable';
      $('#dataStat').textContent = 'Unknown';
      $('#statusNotice').textContent = 'Cannot reach Express backend /health endpoint.';
    }
  }

  async function loadModelInfo() {
    const panel = $('#archPipelinePanel');
    if (!panel) return;
    try {
      const info = await api('/public/model-info');
      const dims = info.layer_dimensions || [287, 48, 48, 3];
      const fb = info.feature_breakdown || {};
      const gates = info.learned_gates || {};
      const m = info.metrics || {};
      const classes = Array.isArray(info.class_names) && info.class_names.length ? info.class_names : activeClasses;
      activeClasses = classes.map(String);

      const jsonTotal = fb.json_total ?? 47;
      const tfidfTotal = fb.tfidf_total ?? 240;
      const inDim = dims[0] ?? 287;
      const hidDim = dims[1] ?? 48;
      const outDim = dims[3] ?? 3;

      if ($('#sideArchTitle')) $('#sideArchTitle').textContent = info.architecture || 'InductiveTwoHopGCN';
      if ($('#sideArchMeta')) {
        $('#sideArchMeta').textContent = `${inDim} hybrid (${jsonTotal} JSON + ${tfidfTotal} TF-IDF), ${hidDim} hidden, ${outDim} classes`;
      }

      const jsonColsText = Object.entries(fb.json || {})
        .map(([col, v]) => `${col} (${v.total})`)
        .join(', ');
      const a1 = gates.hop1_self_alpha != null ? `alpha1=${gates.hop1_self_alpha}` : 'gated';
      const a2 = gates.hop2_self_alpha != null ? `alpha2=${gates.hop2_self_alpha}` : 'gated';
      const valAcc = m.val_accuracy != null ? `${(Number(m.val_accuracy) * 100).toFixed(2)}% val` : '';
      const trainAcc = m.train_accuracy != null ? `${(Number(m.train_accuracy) * 100).toFixed(2)}% train` : '';

      panel.innerHTML = `
        <div class="arch-stage">
          <h4>1. Hybrid Inputs (${esc(inDim)})</h4>
          <b>${esc(jsonTotal)} JSON + ${esc(tfidfTotal)} TF-IDF</b>
          <small>${esc(jsonColsText || '3 JSON schema blocks + 3 column-wise TF-IDF blocks')}</small>
        </div>
        <div class="arch-stage">
          <h4>2. Hop 1 Residual Conv</h4>
          <b>${esc(inDim)} &rarr; ${esc(hidDim)} (${esc(info.activation || 'GELU')})</b>
          <small>Self + neighbor gated conv (${esc(a1)}), ${esc(info.normalization || 'LayerNorm')}</small>
        </div>
        <div class="arch-stage">
          <h4>3. Hop 2 Residual Skip</h4>
          <b>${esc(hidDim)} &rarr; ${esc(hidDim)} (+ h1, ${esc(info.activation || 'GELU')})</b>
          <small>2-hop gated aggregation (${esc(a2)}) + skip, ${esc(info.normalization || 'LayerNorm')}</small>
        </div>
        <div class="arch-stage">
          <h4>4. Output (${esc(info.parameters ? info.parameters.toLocaleString() + ' params' : '32,693 params')})</h4>
          <b>${esc(hidDim)} &rarr; ${esc(outDim)} (Softmax)</b>
          <small>${esc(classes.join(', '))}${valAcc ? ` | ${esc(trainAcc)} / ${esc(valAcc)}` : ''}</small>
        </div>
      `;
    } catch {
      // Keep clean default fallback markup when ML service is offline
    }
  }

  async function refreshSession() {
    if (!token) {
      currentUser = null;
      $('#session').textContent = 'Not signed in';
      $('#logoutBtn').classList.add('hidden');
      $('#roleStatValue').textContent = 'Guest Demo';
      $('#roleStatMeta').textContent = 'Sign in for cohort tools';
      return;
    }
    try {
      const me = await api('/me');
      currentUser = me.user;
      $('#session').textContent = `${currentUser.name} (${currentUser.role}${currentUser.studentId ? ': ' + currentUser.studentId : ''})`;
      $('#logoutBtn').classList.remove('hidden');
      await Promise.all([loadCommunities(), loadRoleStats(), loadPredictionHistory()]);
    } catch {
      token = '';
      currentUser = null;
      localStorage.removeItem('sig_token');
      $('#session').textContent = 'Not signed in';
      $('#logoutBtn').classList.add('hidden');
    }
  }

  async function loadRoleStats() {
    if (!currentUser) return;
    if (currentUser.role === 'teacher') {
      try {
        const s = await api('/teacher/stats');
        $('#roleStatValue').textContent = `${s.communities} communities`;
        $('#roleStatMeta').textContent = `${s.studentRecords} records, ${s.activatedStudents} active, ${s.connections} edges`;
      } catch {
        $('#roleStatValue').textContent = 'Teacher';
        $('#roleStatMeta').textContent = 'Stats unavailable';
      }
    } else {
      $('#roleStatValue').textContent = currentUser.studentId || 'Student';
      $('#roleStatMeta').textContent = `${(currentUser.communityIds || []).length} enrolled community`;
    }
  }

  // ---- Communities, Invitations & Roster ----
  async function loadCommunities() {
    if (!token) return;
    try {
      communities = await api('/communities');
      if (!communities.length) {
        activeCommunityId = '';
        $('#communityList').innerHTML = '<div class="muted">No communities found.</div>';
        $('#activeCommunitySelect').innerHTML = '<option value="">No communities available</option>';
        $('#importCommunity').innerHTML = '<option value="">No communities available</option>';
        return;
      }
      if (!communities.some((c) => c._id === activeCommunityId)) {
        activeCommunityId = communities[0]._id;
        localStorage.setItem('sig_community', activeCommunityId);
      }

      $('#communityList').innerHTML = communities.map((c) => `
        <div class="list-item ${c._id === activeCommunityId ? 'active' : ''}">
          <div>
            <b>${esc(c.name)}</b><br>
            <small class="muted">${esc(c.department || 'General')}: ${(c.studentIds || []).length} roster IDs</small>
          </div>
          <button type="button" class="ghost small select-comm-btn" data-cid="${esc(c._id)}">Select</button>
        </div>
      `).join('');

      $$('.select-comm-btn').forEach((b) => {
        b.addEventListener('click', () => selectCommunity(b.dataset.cid));
      });

      const optionsHtml = communities.map((c) => `<option value="${esc(c._id)}">${esc(c.name)}</option>`).join('');
      $('#activeCommunitySelect').innerHTML = optionsHtml;
      $('#activeCommunitySelect').value = activeCommunityId;
      $('#importCommunity').innerHTML = optionsHtml;
      $('#importCommunity').value = activeCommunityId;
      $('#graphSourceSelect').value = 'community';

      await onCommunityChanged();
    } catch (err) {
      $('#communityList').textContent = err.message;
    }
  }

  async function selectCommunity(cid) {
    activeCommunityId = cid;
    localStorage.setItem('sig_community', cid);
    $('#activeCommunitySelect').value = cid;
    $('#importCommunity').value = cid;
    $$('.select-comm-btn').forEach((b) => {
      b.closest('.list-item')?.classList.toggle('active', b.dataset.cid === cid);
    });
    await onCommunityChanged();
  }

  $('#activeCommunitySelect').addEventListener('change', (e) => {
    if (e.target.value) selectCommunity(e.target.value);
  });

  async function onCommunityChanged() {
    if (!activeCommunityId || !currentUser) return;
    await Promise.all([
      loadRosterAndPeers(),
      loadInvitations(),
      loadConnections(),
      loadActiveGraph()
    ]);
  }

  async function loadRosterAndPeers() {
    try {
      const members = await api(`/community/${activeCommunityId}/members`);
      $('#rosterCount').textContent = String(members.length);
      $('#rosterList').innerHTML = members.length
        ? members.map((m) => `<span class="tag">${esc(m.studentId)}: ${esc(m.name)}</span>`).join('')
        : '<span class="muted">No student records imported yet.</span>';

      const peers = members.filter((m) => !currentUser?.studentId || m.studentId !== currentUser.studentId);
      $('#peerSelect').innerHTML = '<option value="">Select peer student</option>' +
        peers.map((p) => `<option value="${esc(p.studentId)}">${esc(p.studentId)}: ${esc(p.name)}</option>`).join('');
    } catch (err) {
      $('#rosterList').textContent = err.message;
    }
  }

  async function loadInvitations() {
    if (!currentUser || currentUser.role !== 'teacher') {
      $('#inviteList').innerHTML = '<div class="muted">Teacher role required to manage invitations.</div>';
      return;
    }
    try {
      const invites = await api(`/invitations/${activeCommunityId}`);
      $('#inviteList').innerHTML = invites.length
        ? invites.map((inv) => `
          <div class="list-item">
            <div>
              <small>Created ${new Date(inv.createdAt).toLocaleDateString()} | Expires ${new Date(inv.expiresAt).toLocaleDateString()}</small><br>
              <span class="tag ${inv.revoked ? 'err' : 'ok'}">${inv.revoked ? 'Revoked' : 'Active'}</span>
            </div>
            ${inv.revoked ? '' : `<button type="button" class="danger revoke-inv-btn" data-iid="${esc(inv._id)}">Revoke</button>`}
          </div>
        `).join('')
        : '<div class="muted">No invitations created for this community yet.</div>';

      $$('.revoke-inv-btn').forEach((btn) => {
        btn.addEventListener('click', async () => {
          await api(`/invitations/${btn.dataset.iid}`, { method: 'DELETE' });
          await loadInvitations();
        });
      });
    } catch (err) {
      $('#inviteList').textContent = err.message;
    }
  }

  $('#createInviteBtn').addEventListener('click', async () => {
    if (!activeCommunityId) return;
    try {
      const days = Number($('#inviteDays').value) || 7;
      const res = await api('/invitations', {
        method: 'POST',
        body: JSON.stringify({ communityId: activeCommunityId, expiresInDays: days })
      });
      const box = $('#inviteResult');
      box.classList.remove('hidden');
      box.innerHTML = `
        <div><b>Invite URL:</b> <code>${esc(res.inviteUrl)}</code></div>
        <div class="muted">Token: <code>${esc(res.token)}</code> | Expires ${new Date(res.expiresAt).toLocaleString()}</div>
      `;
      await loadInvitations();
    } catch (err) {
      const box = $('#inviteResult');
      box.classList.remove('hidden');
      box.textContent = err.message;
    }
  });

  // ---- Auth Forms ----
  $('#loginForm').addEventListener('submit', async (e) => {
    e.preventDefault();
    const f = new FormData(e.target);
    try {
      const r = await api('/auth/login', {
        method: 'POST',
        body: JSON.stringify({ identifier: f.get('identifier'), password: f.get('password') })
      });
      token = r.token;
      localStorage.setItem('sig_token', token);
      setMsg($('#loginMsg'), 'Signed in successfully.');
      await refreshSession();
    } catch (err) {
      setMsg($('#loginMsg'), err.message, true);
    }
  });

  $('#activateForm').addEventListener('submit', async (e) => {
    e.preventDefault();
    const f = new FormData(e.target);
    try {
      const r = await api('/students/activate', {
        method: 'POST',
        body: JSON.stringify({
          token: f.get('token'),
          studentId: f.get('studentId'),
          name: f.get('name'),
          password: f.get('password'),
          consent: f.get('consent') === 'on'
        })
      });
      setMsg($('#activateMsg'), r.message || 'Account activated. You can now sign in.');
      e.target.reset();
    } catch (err) {
      setMsg($('#activateMsg'), err.message, true);
    }
  });

  $('#setupTeacherForm').addEventListener('submit', async (e) => {
    e.preventDefault();
    const f = new FormData(e.target);
    try {
      const r = await api('/auth/setup-teacher', {
        method: 'POST',
        headers: { 'x-setup-key': String(f.get('setupKey') || '') },
        body: JSON.stringify({
          name: f.get('name'),
          email: f.get('email'),
          password: f.get('password')
        })
      });
      setMsg($('#setupMsg'), `${r.message}. Switch to Sign In to log in.`);
      e.target.reset();
    } catch (err) {
      setMsg($('#setupMsg'), err.message, true);
    }
  });

  $('#logoutBtn').addEventListener('click', () => {
    token = '';
    localStorage.removeItem('sig_token');
    $('#graphSourceSelect').value = 'reference';
    refreshSession();
    loadActiveGraph();
  });

  // ---- Teacher Community & CSV Import ----
  $('#communityForm').addEventListener('submit', async (e) => {
    e.preventDefault();
    const f = new FormData(e.target);
    try {
      await api('/communities', {
        method: 'POST',
        body: JSON.stringify({ name: f.get('name'), department: f.get('department') })
      });
      e.target.reset();
      setMsg($('#communityMsg'), 'Community created.');
      await Promise.all([loadCommunities(), loadRoleStats()]);
    } catch (err) {
      setMsg($('#communityMsg'), err.message, true);
    }
  });

  $('#downloadSampleCsv').addEventListener('click', () => {
    const sample = [
      'student_id,name,content_engagement_rate,discussion_participation,knowledge_sharing_frequency,content_creation_rate,interaction_diversity,learning_activity',
      'S1001,Aarav Sharma,"{""Discord"": 45, ""YouTube"": 35, ""GitHub"": 20}","Highly active; participates daily across technical forums and helps answer questions.","Shares cheat sheets and curated course notes several times a week.","Occasional creator; posts tutorials twice a month.","{""Education & Study"": 60, ""Science"": 25, ""Photography"": 15}","{""Online courses (Coursera/Udemy/NPTEL)"": 70, ""Coding practice platforms"": 30}"',
      'S1002,Meera Nair,"{""Instagram"": 65, ""YouTube"": 25, ""Reddit"": 10}","Rarely joins discussions; comments only when tagged.","Never shares links or resources with peers.","No original posts in the last month; purely a consumer.","{""Entertainment & Movies"": 55, ""Sports"": 30, ""Travel"": 15}","{""YouTube tutorials"": 100}"'
    ].join('\n');
    const blob = new Blob([sample], { type: 'text/csv;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'sample_student_roster.csv';
    a.click();
    URL.revokeObjectURL(url);
  });

  $('#importForm').addEventListener('submit', async (e) => {
    e.preventDefault();
    const file = $('#csvFile').files[0];
    const communityId = $('#importCommunity').value;
    if (!file || !communityId) {
      setMsg($('#uploadMsg'), 'Choose a community and CSV file.', true);
      return;
    }
    try {
      const csv = await file.text();
      const r = await api('/students/import', {
        method: 'POST',
        body: JSON.stringify({ communityId, csv })
      });
      setMsg($('#uploadMsg'), `Imported/updated: ${r.imported}; rejected: ${r.rejected.length}.`);
      const rejEl = $('#uploadRejected');
      if (r.rejected.length) {
        rejEl.classList.remove('hidden');
        rejEl.innerHTML = `<div class="notice">${r.rejected.slice(0, 8).map((x) => `Row ${x.row} (${esc(x.studentId)}): ${esc(x.reason)}`).join('<br>')}</div>`;
      } else {
        rejEl.classList.add('hidden');
      }
      await Promise.all([loadCommunities(), loadRoleStats()]);
    } catch (err) {
      setMsg($('#uploadMsg'), err.message, true);
    }
  });

  // ---- Student Connections ----
  async function loadConnections() {
    if (!activeCommunityId || !token) return;
    try {
      const edges = await api(`/connections/${activeCommunityId}`);
      if (!edges.length) {
        $('#connectionList').innerHTML = '<div class="muted">No student-declared connections in this community yet.</div>';
        return;
      }
      $('#connectionList').innerHTML = edges.map((e) => {
        const involvesMe = currentUser?.role === 'student' &&
          (e.source === currentUser.studentId || e.target === currentUser.studentId);
        const peerId = e.source === currentUser?.studentId ? e.target : e.source;
        return `
          <div class="list-item">
            <div><code>${esc(e.source)}</code> <-> <code>${esc(e.target)}</code></div>
            ${involvesMe ? `<button type="button" class="danger remove-conn-btn" data-peer="${esc(peerId)}">Remove</button>` : '<span class="muted">Undirected</span>'}
          </div>
        `;
      }).join('');

      $$('.remove-conn-btn').forEach((btn) => {
        btn.addEventListener('click', async () => {
          try {
            await api('/connections', {
              method: 'DELETE',
              body: JSON.stringify({ communityId: activeCommunityId, targetStudentId: btn.dataset.peer })
            });
            setMsg($('#connMsg'), `Removed connection with ${btn.dataset.peer}.`);
            await Promise.all([loadConnections(), loadActiveGraph(), loadRoleStats()]);
          } catch (err) {
            setMsg($('#connMsg'), err.message, true);
          }
        });
      });
    } catch (err) {
      $('#connectionList').textContent = err.message;
    }
  }

  $('#addConnectionBtn').addEventListener('click', async () => {
    const targetStudentId = $('#peerSelect').value;
    if (!activeCommunityId || !targetStudentId) {
      setMsg($('#connMsg'), 'Select a peer student first.', true);
      return;
    }
    try {
      const r = await api('/connections', {
        method: 'POST',
        body: JSON.stringify({ communityId: activeCommunityId, targetStudentId })
      });
      setMsg($('#connMsg'), r.message);
      await Promise.all([loadConnections(), loadActiveGraph(), loadRoleStats()]);
    } catch (err) {
      setMsg($('#connMsg'), err.message, true);
    }
  });

  // ---- Interactive Force-Directed Canvas Graph Explorer ----
  const canvas = $('#graphCanvas');
  const ctx = canvas.getContext('2d');
  const graphState = {
    nodes: [],
    edges: [],
    selectedId: null,
    search: '',
    zoom: 1,
    panX: 0,
    panY: 0,
    draggingNode: null,
    panning: false,
    lastMouse: { x: 0, y: 0 },
    simTicks: 0
  };

  function classColor(node) {
    if (node.isSelf) return '#6395c9';
    const k = classKey(node.class);
    if (k === 'catalyst') return '#d49a45';
    if (k === 'collaborator') return '#4ea885';
    if (k === 'observer') return '#9b84d6';
    return '#7f8c9d';
  }

  function drawNodeShape(node, r) {
    const k = classKey(node.class);
    ctx.beginPath();
    if (node.isSelf) {
      ctx.rect(node.x - r, node.y - r, r * 2, r * 2);
    } else if (k === 'catalyst') {
      ctx.moveTo(node.x, node.y - r * 1.15);
      ctx.lineTo(node.x + r * 1.15, node.y);
      ctx.lineTo(node.x, node.y + r * 1.15);
      ctx.lineTo(node.x - r * 1.15, node.y);
      ctx.closePath();
    } else if (k === 'observer') {
      ctx.moveTo(node.x, node.y - r * 1.15);
      ctx.lineTo(node.x + r * 1.05, node.y + r * 0.9);
      ctx.lineTo(node.x - r * 1.05, node.y + r * 0.9);
      ctx.closePath();
    } else {
      ctx.arc(node.x, node.y, r, 0, Math.PI * 2);
    }
  }

  function layoutGraph(nodes, edges) {
    const w = canvas.width;
    const h = canvas.height;
    const cx = w / 2;
    const cy = h / 2;
    const simNodes = nodes.map((n, i) => {
      const angle = (i / Math.max(nodes.length, 1)) * Math.PI * 2;
      const radius = Math.min(w, h) * 0.34;
      return {
        ...n,
        x: cx + Math.cos(angle) * radius + (Math.sin(i * 7) * 18),
        y: cy + Math.sin(angle) * radius + (Math.cos(i * 11) * 18),
        vx: 0,
        vy: 0
      };
    });
    const byId = new Map(simNodes.map((n) => [n.id, n]));
    const simEdges = edges.map((e) => ({ a: byId.get(e.source), b: byId.get(e.target) })).filter((e) => e.a && e.b);

    graphState.nodes = simNodes;
    graphState.edges = simEdges;
    graphState.simTicks = 110;
    graphState.zoom = 1;
    graphState.panX = 0;
    graphState.panY = 0;
  }

  function stepSimulation() {
    const nodes = graphState.nodes;
    if (!nodes.length || graphState.simTicks <= 0) return;
    graphState.simTicks -= 1;

    const w = canvas.width;
    const h = canvas.height;
    const cx = w / 2;
    const cy = h / 2;
    const kRepel = nodes.length > 60 ? 850 : 1800;

    for (let i = 0; i < nodes.length; i += 1) {
      const n1 = nodes[i];
      n1.vx += (cx - n1.x) * 0.012;
      n1.vy += (cy - n1.y) * 0.012;
      for (let j = i + 1; j < nodes.length; j += 1) {
        const n2 = nodes[j];
        const dx = n1.x - n2.x;
        const dy = n1.y - n2.y;
        const d2 = dx * dx + dy * dy + 16;
        const f = kRepel / d2;
        const fx = dx * f;
        const fy = dy * f;
        n1.vx += fx;
        n1.vy += fy;
        n2.vx -= fx;
        n2.vy -= fy;
      }
    }

    for (const e of graphState.edges) {
      const dx = e.b.x - e.a.x;
      const dy = e.b.y - e.a.y;
      const dist = Math.hypot(dx, dy) || 1;
      const targetLen = nodes.length > 60 ? 48 : 85;
      const force = (dist - targetLen) * 0.035;
      const fx = (dx / dist) * force;
      const fy = (dy / dist) * force;
      e.a.vx += fx;
      e.a.vy += fy;
      e.b.vx -= fx;
      e.b.vy -= fy;
    }

    for (const n of nodes) {
      if (graphState.draggingNode === n) continue;
      n.vx *= 0.82;
      n.vy *= 0.82;
      n.x += Math.max(-14, Math.min(14, n.vx));
      n.y += Math.max(-14, Math.min(14, n.vy));
    }
  }

  function renderGraph() {
    stepSimulation();
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.save();
    ctx.translate(canvas.width / 2 + graphState.panX, canvas.height / 2 + graphState.panY);
    ctx.scale(graphState.zoom, graphState.zoom);
    ctx.translate(-canvas.width / 2, -canvas.height / 2);

    const sel = graphState.selectedId;
    const neighborSet = new Set();
    if (sel) {
      graphState.edges.forEach((e) => {
        if (e.a.id === sel) neighborSet.add(e.b.id);
        if (e.b.id === sel) neighborSet.add(e.a.id);
      });
    }

    for (const e of graphState.edges) {
      const highlight = sel && (e.a.id === sel || e.b.id === sel);
      ctx.strokeStyle = highlight ? '#6395c9' : 'rgba(147, 158, 173, 0.24)';
      ctx.lineWidth = highlight ? 1.8 : 1;
      ctx.beginPath();
      ctx.moveTo(e.a.x, e.a.y);
      ctx.lineTo(e.b.x, e.b.y);
      ctx.stroke();
    }

    const q = graphState.search.trim().toLowerCase();
    for (const n of graphState.nodes) {
      const matches = !q || n.id.toLowerCase().includes(q) || String(n.label || '').toLowerCase().includes(q);
      const isSelected = n.id === sel;
      const isNbr = neighborSet.has(n.id);
      const r = Math.min(14, 4.5 + Math.sqrt(n.degree || 0) * 1.4);

      ctx.globalAlpha = matches ? (sel && !isSelected && !isNbr ? 0.35 : 1) : 0.15;
      ctx.fillStyle = classColor(n);
      drawNodeShape(n, isSelected ? r + 2.5 : r);
      ctx.fill();

      if (isSelected || isNbr || graphState.nodes.length <= 35) {
        ctx.strokeStyle = isSelected ? '#e9edf3' : '#101215';
        ctx.lineWidth = isSelected ? 2 : 1;
        ctx.stroke();
      }

      if (isSelected || graphState.nodes.length <= 28 || (q && matches)) {
        ctx.fillStyle = '#e9edf3';
        ctx.font = '11px Consolas, monospace';
        ctx.fillText(n.id, n.x + r + 4, n.y + 3);
      }
    }
    ctx.restore();
    requestAnimationFrame(renderGraph);
  }
  requestAnimationFrame(renderGraph);

  function toWorldCoords(evt) {
    const rect = canvas.getBoundingClientRect();
    const scaleX = canvas.width / rect.width;
    const scaleY = canvas.height / rect.height;
    const cx = (evt.clientX - rect.left) * scaleX;
    const cy = (evt.clientY - rect.top) * scaleY;
    const wx = (cx - canvas.width / 2 - graphState.panX) / graphState.zoom + canvas.width / 2;
    const wy = (cy - canvas.height / 2 - graphState.panY) / graphState.zoom + canvas.height / 2;
    return { wx, wy, cx, cy };
  }

  function inspectNode(node) {
    if (!node) return;
    graphState.selectedId = node.id;
    const nbrs = [];
    graphState.edges.forEach((e) => {
      if (e.a.id === node.id) nbrs.push(e.b);
      else if (e.b.id === node.id) nbrs.push(e.a);
    });
    $('#nodeInspector').innerHTML = `
      <div><b>${esc(node.id)}</b>${node.label && node.label !== node.id ? ` (${esc(node.label)})` : ''}</div>
      <div class="muted">Degree: ${node.degree} ${node.class ? `| Category: <span class="tag ${esc(classKey(node.class))}">${esc(node.class)}</span>` : ''}</div>
      <div class="subblock">
        <h4>Neighbors (${nbrs.length})</h4>
        <div class="pill-grid">${nbrs.length ? nbrs.map((nb) => `<span class="tag ${esc(classKey(nb.class))}">${esc(nb.id)}${nb.class ? ` (${esc(nb.class)})` : ''}</span>`).join('') : '<span class="muted">Isolated node</span>'}</div>
      </div>
    `;
  }

  canvas.addEventListener('mousedown', (evt) => {
    const { wx, wy, cx, cy } = toWorldCoords(evt);
    graphState.lastMouse = { x: cx, y: cy };
    const hit = graphState.nodes.find((n) => Math.hypot(n.x - wx, n.y - wy) <= 13);
    if (hit) {
      graphState.draggingNode = hit;
      inspectNode(hit);
    } else {
      graphState.panning = true;
    }
  });

  window.addEventListener('mousemove', (evt) => {
    if (!graphState.draggingNode && !graphState.panning) return;
    const { wx, wy, cx, cy } = toWorldCoords(evt);
    if (graphState.draggingNode) {
      graphState.draggingNode.x = wx;
      graphState.draggingNode.y = wy;
    } else if (graphState.panning) {
      graphState.panX += cx - graphState.lastMouse.x;
      graphState.panY += cy - graphState.lastMouse.y;
      graphState.lastMouse = { x: cx, y: cy };
    }
  });

  window.addEventListener('mouseup', () => {
    graphState.draggingNode = null;
    graphState.panning = false;
  });

  canvas.addEventListener('wheel', (evt) => {
    evt.preventDefault();
    const factor = evt.deltaY < 0 ? 1.12 : 0.89;
    graphState.zoom = Math.max(0.35, Math.min(3.5, graphState.zoom * factor));
  }, { passive: false });

  $('#graphSearch').addEventListener('input', (e) => { graphState.search = e.target.value; });
  $('#relayoutGraphBtn').addEventListener('click', () => { graphState.simTicks = 120; });
  $('#resetZoomBtn').addEventListener('click', () => {
    graphState.zoom = 1; graphState.panX = 0; graphState.panY = 0;
  });

  async function loadActiveGraph() {
    const src = $('#graphSourceSelect').value;
    try {
      if (src === 'reference') {
        const g = await api('/public/graph-summary?limit=120');
        if (Array.isArray(g.stats?.classes) && g.stats.classes.length === 3) {
          activeClasses = g.stats.classes.map(String);
        }
        layoutGraph(g.sample_subgraph.nodes, g.sample_subgraph.edges);
        const st = g.stats;
        const assort = st.class_assortativity ?? st.personality_assortativity;
        const dist = activeClasses
          .map((c) => `${c}: ${st.class_distribution?.[c] ?? 0}`)
          .join(', ');
        const srcTag = st.label_source === 'model_predictions' ? 'Model-predicted categories' : 'Ground-truth categories';
        $('#graphMetaBar').textContent =
          `Base Network: ${st.nodes} nodes, ${st.edges} edges | Homophily: ${(st.edge_homophily * 100).toFixed(1)}% | Assortativity: ${assort ?? 'n/a'} | ${srcTag}: ${dist} | Sample: ${g.sample_subgraph.node_count} nodes`;
      } else {
        if (!token || !activeCommunityId) {
          layoutGraph([], []);
          $('#graphMetaBar').textContent = 'Sign in and select a community to view its graph.';
          return;
        }
        const g = await api(`/community/${activeCommunityId}/graph`);
        layoutGraph(g.nodes, g.edges);
        $('#graphMetaBar').textContent =
          `Community "${g.community.name}": ${g.nodes.length} students, ${g.edges.length} declared undirected edges`;
      }
      graphState.selectedId = null;
      $('#nodeInspector').textContent = 'Click any node in the graph canvas to inspect its degree, class, and neighbors.';
    } catch (err) {
      $('#graphMetaBar').textContent = err.message;
    }
  }

  $('#graphSourceSelect').addEventListener('change', loadActiveGraph);

  // ---- Predictions & Explainability ----
  function renderProbBars(probs, title, badgeClass, classes = activeClasses) {
    return `
      <div class="subblock">
        <div class="section-head-tight">
          <b>${esc(title)}</b>
          <span class="tag ${esc(classKey(badgeClass))}">${esc(badgeClass)}</span>
        </div>
        ${classes.map((cls) => {
          const val = Number(probs?.[cls] || 0);
          const key = classKey(cls);
          return `
            <div class="prob-row">
              <div class="prob-label"><span>${esc(cls)}</span><span>${val.toFixed(2)}%</span></div>
              <div class="bar-track"><div class="bar-fill bar-${esc(key)}" style="width:${Math.min(100, val)}%"></div></div>
            </div>
          `;
        }).join('')}
      </div>
    `;
  }

  function renderPredictionHistory(items) {
    const body = $('#predictionHistoryBody');
    if (!items.length) {
      body.innerHTML = '<tr><td colspan="7" class="muted">No prediction runs recorded yet.</td></tr>';
      return;
    }
    body.innerHTML = items.slice().reverse().map((p) => {
      const isLegacy = Boolean(p.isLegacy) || !activeClasses.includes(p.predictedClass);
      const clsTag = `<span class="tag ${esc(classKey(p.predictedClass))}">${esc(p.predictedClass)}</span>`;
      if (isLegacy) {
        const legacyProbs = Object.entries(p.probabilities || {})
          .map(([k, v]) => `${k}: ${Number(v || 0).toFixed(2)}%`)
          .join(', ');
        return `
          <tr>
            <td>${new Date(p.createdAt).toLocaleString()}</td>
            <td><code>${esc(p.kind)}</code></td>
            <td>${clsTag} <span class="tag legacy" title="Saved under previous model checkpoint (${esc(legacyProbs)})">Legacy</span></td>
            <td class="muted" colspan="3" title="${esc(legacyProbs)}">Legacy checkpoint (${esc(legacyProbs)})</td>
            <td>${p.graphInfo?.communityEdges ?? p.graphVersion ?? 0}</td>
          </tr>
        `;
      }
      return `
        <tr>
          <td>${new Date(p.createdAt).toLocaleString()}</td>
          <td><code>${esc(p.kind)}</code></td>
          <td>${clsTag}</td>
          <td>${Number(p.probabilities?.Catalyst || 0).toFixed(2)}</td>
          <td>${Number(p.probabilities?.Collaborator || 0).toFixed(2)}</td>
          <td>${Number(p.probabilities?.Observer || 0).toFixed(2)}</td>
          <td>${p.graphInfo?.communityEdges ?? p.graphVersion ?? 0}</td>
        </tr>
      `;
    }).join('');

    const activeItems = items.filter((p) => !p.isLegacy && activeClasses.includes(p.predictedClass));
    const latestBase = activeItems.filter((p) => p.kind === 'baseline').slice(-1)[0];
    const latestUpd = activeItems.filter((p) => p.kind === 'updated').slice(-1)[0];
    if (latestBase || latestUpd) {
      const parts = [];
      if (latestBase) parts.push(renderProbBars(latestBase.probabilities, 'Latest Baseline (Isolated)', latestBase.predictedClass, activeClasses));
      if (latestUpd) parts.push(renderProbBars(latestUpd.probabilities, 'Latest Updated (Community Graph)', latestUpd.predictedClass, activeClasses));
      if (latestBase && latestUpd) {
        const deltas = activeClasses.map((c) => {
          const d = (latestUpd.probabilities?.[c] || 0) - (latestBase.probabilities?.[c] || 0);
          return `${c}: ${d >= 0 ? '+' : ''}${d.toFixed(2)} pp`;
        }).join(' | ');
        parts.push(`<div class="notice">Graph shift (Updated minus Baseline): ${esc(deltas)}</div>`);
      }
      parts.push('<div class="muted" style="margin-top:8px;font-size:12px;">Model predictions are statistical associations derived from the 6 engagement features and graph context, not permanent descriptions of student identity.</div>');
      $('#predictionComparison').innerHTML = parts.join('');
    } else if (items.length) {
      $('#predictionComparison').innerHTML = '<div class="notice">Only legacy checkpoint predictions are recorded so far. Run Baseline or Updated above to evaluate with the active Catalyst / Collaborator / Observer model.</div>';
    }
  }

  async function loadPredictionHistory() {
    if (!currentUser || currentUser.role !== 'student') return;
    try {
      const items = await api('/predictions/me');
      renderPredictionHistory(items);
    } catch {
      // ignore for non-student
    }
  }

  async function runPrediction(kind) {
    if (!activeCommunityId) {
      setMsg($('#predictMsg'), 'Select an active community first.', true);
      return;
    }
    try {
      const res = await api('/predict', {
        method: 'POST',
        body: JSON.stringify({ communityId: activeCommunityId, kind })
      });
      setMsg(
        $('#predictMsg'),
        `Saved ${kind} prediction: ${res.prediction.predictedClass} (${res.graph?.community_edges ?? 0} community edges active).`
      );
      await loadPredictionHistory();
    } catch (err) {
      setMsg($('#predictMsg'), err.message, true);
    }
  }

  $('#runBaselineBtn').addEventListener('click', () => runPrediction('baseline'));
  $('#runUpdatedBtn').addEventListener('click', () => runPrediction('updated'));

  $('#explainBtn').addEventListener('click', async () => {
    if (!activeCommunityId) return;
    const panel = $('#explainPanel');
    panel.textContent = 'Computing Gradient x Input feature attributions...';
    try {
      const res = await api('/ml/explain', {
        method: 'POST',
        body: JSON.stringify({ communityId: activeCommunityId, kind: 'updated' })
      });
      const groupsHtml = (res.feature_group_attributions || []).map((g) => `
        <div class="list-item">
          <div>
            <code>${esc(g.feature)}</code>
            <small class="muted"> (${esc(g.kind)}, ${esc(g.dimensions)} dims)</small>
          </div>
          <span class="tag ${g.direction === 'supports' ? 'ok' : 'err'}">${g.mask_sensitivity_pp >= 0 ? '+' : ''}${g.mask_sensitivity_pp} pp</span>
        </div>
      `).join('');
      const termsHtml = (res.top_feature_attributions || res.top_tfidf_attributions || []).slice(0, 8).map((t) => `
        <div class="list-item">
          <code>${esc(t.term)}</code>
          <span class="tag ${t.direction === 'supports' ? 'ok' : 'err'}">${t.direction} (${t.attribution >= 0 ? '+' : ''}${t.attribution})</span>
        </div>
      `).join('');
      const nbrsHtml = (res.neighbors || []).length
        ? res.neighbors.map((n) => `<span class="tag ${esc(classKey(n.predicted_class))}">${esc(n.student_id)}: ${esc(n.predicted_class)}</span>`).join('')
        : '<span class="muted">No direct community neighbors connected.</span>';
      const shiftHtml = (res.classes || activeClasses).map((c) => {
        const u = Number(res.updated_probabilities?.[c] || 0).toFixed(2);
        const d = Number(res.graph_shift_delta?.[c] || 0);
        return `${esc(c)}: ${u}% (${d >= 0 ? '+' : ''}${d.toFixed(2)} pp)`;
      }).join(' | ');
      const gates = res.learned_gates || {};
      const gateNote = gates.hop1_self_alpha != null
        ? ` | Hop gates: alpha1=${gates.hop1_self_alpha}, alpha2=${gates.hop2_self_alpha}`
        : '';
      panel.innerHTML = `
        <div class="muted">Target category: <span class="tag ${esc(classKey(res.predicted_class))}">${esc(res.predicted_class)}</span> | Direct edges: ${res.graph?.direct_edges || 0}${esc(gateNote)}</div>
        <div class="muted" style="margin-top:6px;font-size:12px;">${shiftHtml}</div>
        ${groupsHtml ? `<div class="subblock"><h4>6-Feature Masking Sensitivity (for ${esc(res.predicted_class)})</h4><div class="list-stack">${groupsHtml}</div></div>` : ''}
        <div class="subblock"><h4>Top Hybrid Feature Attributions (Gradient x Input)</h4><div class="list-stack">${termsHtml}</div></div>
        <div class="subblock"><h4>Connected Peers</h4><div class="pill-grid">${nbrsHtml}</div></div>
      `;
    } catch (err) {
      panel.textContent = err.message;
    }
  });

  // ---- GNN Benchmarks & Disjoint Historical Validation ----
  function renderConfusionMatrix(modelEntry, classes) {
    const box = $('#confusionBox');
    box.classList.remove('hidden');
    const cm = modelEntry.val_confusion_matrix || [];
    const totalN = cm.reduce((acc, row) => acc + row.reduce((s, v) => s + Number(v || 0), 0), 0);
    const cells = ['<div class="cm-cell cm-head">True / Pred</div>', ...classes.map((c) => `<div class="cm-cell cm-head">${esc(c)}</div>`)];
    cm.forEach((row, i) => {
      cells.push(`<div class="cm-cell cm-head">${esc(classes[i])}</div>`);
      row.forEach((val) => cells.push(`<div class="cm-cell">${val}</div>`));
    });
    box.innerHTML = `
      <h4>${esc(modelEntry.model)}: Validation Confusion Matrix (n=${totalN})</h4>
      <p class="muted">${esc(modelEntry.notes || '')}</p>
      <div class="cm-grid">${cells.join('')}</div>
    `;
  }

  async function renderHistoricalValidation(summaryOverride = null) {
    const box = $('#historicalValidationBox');
    if (!box) return;
    try {
      const res = await api('/public/historical-predictions?limit=8');
      const s = res.summary || summaryOverride;
      const recs = res.records || [];
      if (!s || !s.present) {
        box.classList.add('hidden');
        return;
      }
      box.classList.remove('hidden');
      const perClassHtml = (s.per_class || []).map((pc) => `
        <span class="tag ${esc(classKey(pc.category))}">${esc(pc.category)}: P=${(pc.precision * 100).toFixed(1)}% R=${(pc.recall * 100).toFixed(1)}% F1=${pc.f1.toFixed(3)} (n=${pc.support})</span>
      `).join('');
      const rowsHtml = recs.map((r) => `
        <tr>
          <td><code>${esc(r.user_id)}</code></td>
          <td>${esc(r.name)}</td>
          <td><span class="tag ${esc(classKey(r.predicted_category))}">${esc(r.predicted_category)}</span></td>
          <td><span class="tag ${esc(classKey(r.actual_category))}">${esc(r.actual_category)}</span></td>
          <td>${Number(r.catalyst_probability || 0).toFixed(2)}%</td>
          <td>${Number(r.collaborator_probability || 0).toFixed(2)}%</td>
          <td>${Number(r.observer_probability || 0).toFixed(2)}%</td>
          <td><span class="tag ${r.is_correct ? 'ok' : 'err'}">${r.is_correct ? 'Correct' : 'Miss'}</span></td>
        </tr>
      `).join('');
      box.innerHTML = `
        <h4>Disjoint Inductive Validation Archive (historical_predictions.csv, ${esc(s.id_range?.min || 'USR20001')}–${esc(s.id_range?.max || 'USR20300')})</h4>
        <p class="muted">
          ${s.total_records} unseen validation users (disjoint from the 600-node base training graph: overlap=${s.base_id_overlap_count ?? 0}).
          Accuracy: <b>${s.accuracy != null ? (s.accuracy * 100).toFixed(2) + '%' : 'n/a'}</b> (${s.correct_count ?? 0}/${s.total_records}) |
          Macro F1: <b>${s.macro_f1 != null ? s.macro_f1.toFixed(4) : 'n/a'}</b>
        </p>
        <div class="pill-grid">${perClassHtml}</div>
        ${rowsHtml ? `
          <div class="table-wrap mt-16">
            <table>
              <thead>
                <tr>
                  <th>User ID</th>
                  <th>Name</th>
                  <th>Predicted</th>
                  <th>Actual</th>
                  <th>Catalyst</th>
                  <th>Collaborator</th>
                  <th>Observer</th>
                  <th>Match</th>
                </tr>
              </thead>
              <tbody>${rowsHtml}</tbody>
            </table>
          </div>
        ` : ''}
      `;
    } catch {
      box.classList.add('hidden');
    }
  }

  async function loadBenchmarks() {
    const body = $('#benchmarkTableBody');
    const confusionBox = $('#confusionBox');
    body.innerHTML = '<tr><td colspan="9" class="muted">Loading evaluation benchmarks...</td></tr>';
    try {
      const data = await api('/public/benchmarks');
      cachedBenchmarks = data;
      if (Array.isArray(data.dataset?.classes) && data.dataset.classes.length === 3) {
        activeClasses = data.dataset.classes.map(String);
      }
      if (data.evaluated === false || !data.models?.length) {
        confusionBox.classList.add('hidden');
        confusionBox.innerHTML = '';
        const cm = data.checkpoint_metrics || {};
        const valAcc = cm.validation_accuracy != null ? `${(Number(cm.validation_accuracy) * 100).toFixed(2)}%` : 'n/a';
        const macroF1 = cm.macro_f1 != null ? Number(cm.macro_f1).toFixed(4) : 'n/a';
        $('#benchmarkMeta').textContent =
          data.message || 'Active checkpoint loaded, but independent comparative benchmarks are not available yet.';
        body.innerHTML = `
          <tr>
            <td><b>${esc(cm.checkpoint || 'social_influence_gcn_model.pth')}</b></td>
            <td>GCN (${esc((data.dataset?.classes || activeClasses).join(' / '))})</td>
            <td>Yes</td>
            <td>${cm.parameters ? Number(cm.parameters).toLocaleString() : '37,187'}</td>
            <td>n/a (checkpoint ep=${esc(cm.best_epoch ?? 'n/a')})</td>
            <td><b>${valAcc}</b> (checkpoint metadata)</td>
            <td>${macroF1}</td>
            <td>n/a</td>
            <td>n/a</td>
          </tr>
        `;
        return;
      }

      $('#benchmarkMeta').textContent =
        `Base Graph: ${data.dataset.total_nodes} nodes, ${data.dataset.total_edges} edges (${data.dataset.train_nodes} train / ${data.dataset.val_nodes} base val, seed=${data.dataset.seed}) + ${data.dataset.disjoint_val_nodes || 300} disjoint inductive val users. Classes: ${data.dataset.classes.join(', ')}. Click a row to inspect its confusion matrix.`;
      body.innerHTML = data.models.map((m, idx) => `
        <tr class="clickable" data-midx="${idx}">
          <td><b>${esc(m.model)}</b></td>
          <td>${esc(m.family)}</td>
          <td>${m.uses_graph ? 'Yes' : 'No'}</td>
          <td>${m.parameters.toLocaleString()}</td>
          <td>${(m.train_accuracy * 100).toFixed(2)}%</td>
          <td><b>${(m.val_accuracy * 100).toFixed(2)}%</b></td>
          <td>${m.val_macro_f1.toFixed(4)}</td>
          <td>${m.val_roc_auc_ovr.toFixed(4)}</td>
          <td>${m.inference_latency_ms.toFixed(2)} ms</td>
        </tr>
      `).join('');

      $$('#benchmarkTableBody tr.clickable').forEach((row) => {
        row.addEventListener('click', () => {
          const entry = cachedBenchmarks.models[Number(row.dataset.midx)];
          renderConfusionMatrix(entry, cachedBenchmarks.dataset.classes);
        });
      });
      if (data.models.length) {
        renderConfusionMatrix(data.models[0], data.dataset.classes);
      }
      await renderHistoricalValidation(data.historical_validation || null);
    } catch (err) {
      body.innerHTML = `<tr><td colspan="9" class="muted">${esc(err.message)}</td></tr>`;
    }
  }

  $('#loadBenchmarksBtn').addEventListener('click', loadBenchmarks);
  $('#refresh').addEventListener('click', () => { loadHealth(); loadModelInfo(); });

  loadHealth();
  loadModelInfo();
  loadActiveGraph();
  loadBenchmarks();
  refreshSession();
})();

const DEFAULT_TIMEOUT_MS = 15000;

function getMlBaseUrl() {
  return (process.env.ML_SERVICE_URL || 'http://127.0.0.1:8000').replace(/\/+$/, '');
}

async function mlRequest(path, options = {}) {
  const base = getMlBaseUrl();
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), options.timeoutMs || DEFAULT_TIMEOUT_MS);

  try {
    const response = await fetch(`${base}${path}`, {
      method: options.method || 'GET',
      headers: options.body ? { 'Content-Type': 'application/json' } : undefined,
      body: options.body ? JSON.stringify(options.body) : undefined,
      signal: controller.signal
    });

    const text = await response.text();
    let parsed = null;
    try {
      parsed = text ? JSON.parse(text) : {};
    } catch {
      parsed = { detail: text };
    }

    if (!response.ok) {
      const err = new Error(parsed.detail || parsed.error || `ML service error (${response.status})`);
      err.status = response.status >= 400 && response.status < 600 ? response.status : 502;
      throw err;
    }
    return parsed;
  } catch (err) {
    if (err.name === 'AbortError') {
      const timeoutErr = new Error('ML service request timed out');
      timeoutErr.status = 504;
      throw timeoutErr;
    }
    if (!err.status) {
      const connErr = new Error('ML service is unavailable');
      connErr.status = 503;
      throw connErr;
    }
    throw err;
  } finally {
    clearTimeout(timer);
  }
}

module.exports = {
  predict: (payload) => mlRequest('/predict', { method: 'POST', body: payload }),
  explain: (payload) => mlRequest('/explain', { method: 'POST', body: payload }),
  getHealth: () => mlRequest('/health', { timeoutMs: 4000 }),
  getModelInfo: () => mlRequest('/model-info', { timeoutMs: 4000 }),
  getGraphSummary: (limit = 120) => mlRequest(`/graph/summary?limit=${encodeURIComponent(limit)}`, { timeoutMs: 8000 }),
  getBenchmarks: () => mlRequest('/benchmarks', { timeoutMs: 10000 }),
  getHistoricalPredictions: (limit = 300) => mlRequest(`/historical-predictions?limit=${encodeURIComponent(limit)}`, { timeoutMs: 8000 })
};

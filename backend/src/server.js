require('dotenv').config();
const express = require('express');
const mongoose = require('mongoose');
const cors = require('cors');
const helmet = require('helmet');
const rateLimit = require('express-rate-limit');
const path = require('path');
const apiRoutes = require('./routes/api');
const mlService = require('./services/ml');

const app = express();
const frontendDir = path.join(__dirname, '../../frontend');
app.set('trust proxy', 1);

const allowedOrigins = (process.env.CORS_ORIGINS || '')
  .split(',')
  .map((s) => s.trim())
  .filter(Boolean);

app.use(helmet({
  crossOriginResourcePolicy: false,
  contentSecurityPolicy: {
    directives: {
      defaultSrc: ["'self'"],
      scriptSrc: ["'self'"],
      styleSrc: ["'self'", "'unsafe-inline'"],
      imgSrc: ["'self'", 'data:'],
      connectSrc: ["'self'"]
    }
  }
}));
app.use(cors({
  origin: allowedOrigins.length ? allowedOrigins : true
}));
app.use(express.json({ limit: '12mb' }));
app.use('/api', rateLimit({ windowMs: 15 * 60 * 1000, max: 500, standardHeaders: true, legacyHeaders: false }));
app.use('/api', apiRoutes);
app.use(express.static(frontendDir));

app.get('/health', async (_req, res) => {
  let ml = { model_loaded: false, base_dataset_present: false, reachable: false };
  try {
    const mlHealth = await mlService.getHealth();
    ml = { ...mlHealth, reachable: true };
  } catch (err) {
    ml = { model_loaded: false, base_dataset_present: false, reachable: false, error: err.message };
  }
  res.json({
    status: 'ok',
    database: mongoose.connection.readyState === 1 ? 'connected' : 'disconnected',
    customDomainConfigured: Boolean((process.env.PUBLIC_DOMAIN || '').trim()),
    mlService: ml
  });
});

app.get('/privacy', (_req, res) => res.sendFile(path.join(frontendDir, 'privacy.html')));
app.get('/terms', (_req, res) => res.sendFile(path.join(frontendDir, 'terms.html')));
app.get('/join/:token', (_req, res) => {
  res.sendFile(path.join(frontendDir, 'index.html'));
});

app.use((err, _req, res, _next) => {
  if (err?.name === 'CastError' || err?.name === 'ValidationError') {
    return res.status(400).json({ error: err.message });
  }
  if (err?.code === 11000) {
    return res.status(409).json({ error: 'Duplicate resource conflict' });
  }
  const status = err?.status && Number.isInteger(err.status) ? err.status : 500;
  const message = status >= 500 ? (err?.message && status !== 500 ? err.message : 'Internal server error') : err.message;
  if (status >= 500) {
    console.error('[API Error]', err?.message || err);
  }
  return res.status(status).json({ error: message });
});

const port = process.env.PORT || 5000;
if (require.main === module) {
  mongoose.connect(process.env.MONGODB_URI || 'mongodb://127.0.0.1:27017/social_influence_gnn')
    .then(() => app.listen(port, () => console.log(`Backend running at http://localhost:${port}`)))
    .catch((e) => {
      console.error('MongoDB connection failed:', e.message);
      process.exit(1);
    });
}

module.exports = app;

const mongoose = require('mongoose');

const userSchema = new mongoose.Schema({
  role: { type: String, enum: ['teacher', 'student'], required: true },
  email: { type: String, lowercase: true, trim: true },
  studentId: { type: String, trim: true },
  name: { type: String, required: true, trim: true },
  passwordHash: { type: String, required: true },
  communityIds: [{ type: mongoose.Schema.Types.ObjectId, ref: 'Community' }],
  consent: { accepted: { type: Boolean, default: false }, version: String, acceptedAt: Date }
}, { timestamps: true });

userSchema.index({ email: 1 }, { unique: true, sparse: true });
userSchema.index({ studentId: 1 }, { unique: true, sparse: true });

const communitySchema = new mongoose.Schema({
  name: { type: String, required: true, trim: true },
  department: { type: String, trim: true },
  teacherId: { type: mongoose.Schema.Types.ObjectId, ref: 'User', required: true },
  studentIds: [String],
  createdAt: { type: Date, default: Date.now }
}, { timestamps: true });

const inviteSchema = new mongoose.Schema({
  tokenHash: { type: String, required: true, unique: true },
  communityId: { type: mongoose.Schema.Types.ObjectId, ref: 'Community', required: true },
  expiresAt: Date,
  revoked: { type: Boolean, default: false },
  createdBy: { type: mongoose.Schema.Types.ObjectId, ref: 'User' }
}, { timestamps: true });
inviteSchema.index({ communityId: 1, revoked: 1, expiresAt: 1 });

const connectionSchema = new mongoose.Schema({
  communityId: { type: mongoose.Schema.Types.ObjectId, ref: 'Community', required: true },
  a: { type: String, required: true },
  b: { type: String, required: true },
  declaredBy: { type: String, required: true }
}, { timestamps: true });
connectionSchema.index({ communityId: 1, a: 1, b: 1 }, { unique: true });

const ACTIVE_CLASSES = ['Catalyst', 'Collaborator', 'Observer'];

const predictionSchema = new mongoose.Schema({
  communityId: { type: mongoose.Schema.Types.ObjectId, ref: 'Community', required: true },
  studentId: { type: String, required: true },
  kind: { type: String, enum: ['baseline', 'updated'], required: true },
  probabilities: { type: mongoose.Schema.Types.Mixed, required: true },
  predictedClass: { type: String, required: true },
  modelVersion: { type: String, default: 'legacy-gcn-v1' },
  classes: { type: [String], default: undefined },
  graphVersion: Number,
  graphInfo: {
    nodes: Number,
    baseEdges: Number,
    communityEdges: Number,
    effectiveStudentEdges: Number
  },
  createdAt: { type: Date, default: Date.now }
});
predictionSchema.index({ communityId: 1, studentId: 1, createdAt: -1 });

const studentRecordSchema = new mongoose.Schema({
  communityId: { type: mongoose.Schema.Types.ObjectId, ref: 'Community', required: true },
  studentId: { type: String, required: true },
  name: { type: String, required: true },
  content_engagement_rate: String,
  discussion_participation: String,
  knowledge_sharing_frequency: String,
  content_creation_rate: String,
  interaction_diversity: String,
  learning_activity: String
}, { timestamps: true });
studentRecordSchema.index({ communityId: 1, studentId: 1 }, { unique: true });

module.exports = {
  ACTIVE_CLASSES,
  User: mongoose.model('User', userSchema),
  Community: mongoose.model('Community', communitySchema),
  Invite: mongoose.model('Invite', inviteSchema),
  Connection: mongoose.model('Connection', connectionSchema),
  Prediction: mongoose.model('Prediction', predictionSchema),
  StudentRecord: mongoose.model('StudentRecord', studentRecordSchema)
};

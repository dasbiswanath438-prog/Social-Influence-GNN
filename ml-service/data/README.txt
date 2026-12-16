REQUIRED BEFORE LIVE GCN INFERENCE:
Copy the ORIGINAL student feature CSV used when training the uploaded checkpoint to this folder as base_students.csv.
It must include user_id or student_id and these exact six feature columns:
content_engagement_rate, discussion_participation, knowledge_sharing_frequency,
content_creation_rate, interaction_diversity, learning_activity.
Do not use historical_predictions.csv as a replacement: predictions are not model input features.
The supplied friendship_edges.csv is the original edge list and has 3,117 rows.

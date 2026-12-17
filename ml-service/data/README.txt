REQUIRED FOR LIVE GCN INFERENCE & EVALUATION:
The active student feature dataset at base_students.csv includes user_id (or student_id), name, gender,
the six engagement feature columns:
  JSON columns: content_engagement_rate, interaction_diversity, learning_activity
  Text columns: discussion_participation, knowledge_sharing_frequency, content_creation_rate
and the target column behaviour_category (Catalyst, Collaborator, Observer).
The supplied friendship_edges.csv contains 2,802 undirected edges (source, target) across USR10001-USR10600.
The updated historical_predictions.csv contains 300 disjoint inductive validation predictions (USR20001-USR20300)
with predicted_category, actual_category, is_correct, and class probabilities.
Legacy artifacts are backed up under ml-service/data/backup/.
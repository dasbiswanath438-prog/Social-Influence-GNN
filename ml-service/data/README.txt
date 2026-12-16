REQUIRED FOR LIVE GCN INFERENCE & EVALUATION:
The active student feature dataset at base_students.csv includes user_id (or student_id), name, gender,
the six engagement feature columns:
  content_engagement_rate, discussion_participation, knowledge_sharing_frequency,
  content_creation_rate, interaction_diversity, learning_activity
and the target column behaviour_category (Catalyst, Collaborator, Observer).
The supplied friendship_edges.csv is the 3,117-edge undirected reference graph across all 600 base nodes.
The updated historical_predictions.csv contains 500 predictions for USR10601-USR11100 (Catalyst/Collaborator/Observer).
Legacy base_students_legacy_good_bad_average.csv and historical_predictions_legacy_good_bad_average.csv
are backed up under ml-service/data/backup/.

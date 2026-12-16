# GNN Methodology & Scientific Audit

## 1. Problem Formulation
Given a social interaction network $G = (V, E)$ of students and six textual/JSON-structured digital-engagement attributes per student (`content_engagement_rate`, `discussion_participation`, `knowledge_sharing_frequency`, `content_creation_rate`, `interaction_diversity`, `learning_activity`), the task is **transductive multi-class node classification** over three behavioural categories (`target_column = behaviour_category`): `Catalyst` (index `0`), `Collaborator` (index `1`), and `Observer` (index `2`).

## 2. Graph Construction & Topology (`base_students.csv` + `friendship_edges.csv`)
- **Nodes**: 600 unique users (`USR10001`–`USR10600`), 0 missing feature fields.
  - Class balance (`behaviour_category`): `Collaborator`: 303 (50.5%), `Catalyst`: 186 (31.0%), `Observer`: 111 (18.5%).
- **Edges**: 3,117 undirected, unweighted edges with 0 self-loops and 0 duplicate pairs.
- **Structural Metrics** (computed via `GraphRuntime.graph_summary()`):
  - Connected components: `1` (fully connected)
  - Graph density: `0.01735`
  - Average clustering coefficient: `0.085`
  - Degree distribution: min `1`, median `5.0`, mean `10.39`, max `78`
  - **Edge homophily**: `1,759 / 3,117` (`56.43%`) of edges connect students with the same `behaviour_category` label (`0.1488` class assortativity; `label_source: "ground_truth"`).

## 3. Feature Engineering
Each student record is formatted via `make_doc(row)` into a single string concatenating `"<column>: <value>"` across all six engagement columns, then mapped to a 512-dimensional vector using `TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)` with the exact 512-term vocabulary and IDF weights (`min=1.0000`, `max=3.6609`) stored in `social_influence_gcn_model.pth`.

## 4. GCN Architecture
Implemented in `ml-service/app/models.py` (`GraphConvolution` and `GCN`):
- Symmetric normalized adjacency with self-loops:
  $$\hat{A} = \tilde{D}^{-1/2}(A + I)\tilde{D}^{-1/2}$$
- Forward pass (`37,187` total parameters):
  $$H^{(1)} = \text{ReLU}(\hat{A}(X W^{(1)} + b^{(1)})), \quad H^{(1)} \in \mathbb{R}^{N \times 64}$$
  $$H^{(2)} = \text{ReLU}(\hat{A}(H^{(1)} W^{(2)} + b^{(2)})), \quad H^{(2)} \in \mathbb{R}^{N \times 64}$$
  $$\hat{Y} = \text{softmax}(H^{(2)} W^{(3)} + b^{(3)}), \quad \hat{Y} \in \mathbb{R}^{N \times 3}$$
  During inference (`model.eval()`), `Dropout(0.3)` is disabled.

## 5. Community Transductive Inference & Explainability
- **Baseline (`kind="baseline"`)**: Evaluates the student node appended to the 600-node reference graph with self-loop only (`edges=[]`).
- **Updated (`kind="updated"`)**: Appends **all** imported `community_students` alongside the requesting student and injects all community-declared undirected `edges` into $\hat{A}$, enabling 2-hop neighborhood propagation across community peers.
- **Explainability (`POST /explain`)**: Computes **Gradient × Input** attributions ($\nabla_{x_i} z_{i, c^*} \odot x_i$) on the student's active TF-IDF terms alongside the probability delta (`updated - baseline`) and neighbor class predictions.

## 6. Scientific Limitations
1. The dataset uses a two-way split (`480` training / `120` validation) with no separate held-out test set.
2. Original training notebook source code was not included in the repository, so checkpoint training hyperparameters and split-generation seed are inferred/benchmarked rather than directly observed.
3. Transductive inference captures statistical correlation/homophily, not causal social influence.

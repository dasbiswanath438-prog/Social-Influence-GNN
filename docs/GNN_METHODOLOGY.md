# GNN Methodology & Scientific Audit

## 1. Problem Formulation
Given a social interaction network $G = (V, E)$ of students and six digital-engagement attributes per student (3 JSON-structured attributes: `content_engagement_rate`, `interaction_diversity`, `learning_activity`; and 3 text attributes: `discussion_participation`, `knowledge_sharing_frequency`, `content_creation_rate`), the task is **inductive / transductive multi-class node classification** over three behavioural categories (`target_column = behaviour_category`): `Catalyst` (index `0`), `Collaborator` (index `1`), and `Observer` (index `2`).

## 2. Graph Construction & Topology (`base_students.csv` + `friendship_edges.csv`)
- **Base Training Graph Nodes**: `600` unique users (`USR10001`–`USR10600`), `0` missing values.
  - Class balance (`behaviour_category`): `Observer`: `228` (`38.0%`), `Catalyst`: `189` (`31.5%`), `Collaborator`: `183` (`30.5%`).
- **Base Edges**: `2,802` undirected, unweighted edges (`source`, `target`) with `0` self-loops and `0` duplicate pairs.
- **Structural Metrics** (computed via `GraphRuntime.graph_summary()`):
  - Connected components: `1` (fully connected)
  - Graph density: `0.01559`
  - **Edge homophily**: `1,704 / 2,802` (`60.81%`) of edges connect students with the same `behaviour_category` label (`0.4107` class assortativity; `label_source: "ground_truth"`).
- **Disjoint Inductive Validation Graph (`historical_predictions.csv`)**: `300` unseen validation users (`USR20001`–`USR20300`, `0` ID overlap with `base_students.csv`), `276 / 300` (`92.00%`) accuracy, `0.9191` macro F1.

## 3. Hybrid Feature Engineering (287 Dimensions)
Replaced the legacy concatenated 512-token TF-IDF representation with a zero-leakage hybrid vector built by `HybridFeaturePreprocessor`:
- **Parsed JSON Blocks (`47` dims)**:
  - `content_engagement_rate`: `14` sorted platform keys (`value / 100.0`) + `3` summary stats (`breadth`, normalized Shannon `entropy`, `peak`) = `17` dims.
  - `interaction_diversity`: `16` sorted topic keys + `3` summary stats = `19` dims.
  - `learning_activity`: `8` sorted activity keys + `3` summary stats = `11` dims.
- **Column-Wise TF-IDF Blocks (`240` dims)**:
  - `discussion_participation`: `80` terms (`ngram_range=(1, 2)`, `sublinear_tf=True`) + saved `idf_`.
  - `knowledge_sharing_frequency`: `80` terms + saved `idf_`.
  - `content_creation_rate`: `80` terms + saved `idf_`.

## 4. `InductiveTwoHopGCN` Architecture (`287 -> 48 -> 48 -> 3`, `32,693` Parameters)
Implemented in `ml-service/app/models.py` (`ResidualGraphConv` and `InductiveTwoHopGCN`):
- Symmetric normalized adjacency with self-loops: $\hat{A} = \tilde{D}^{-1/2}(A + I)\tilde{D}^{-1/2}$.
- Gated convolution block: $\text{Conv}(X, \hat{A}) = \alpha (X W_{\text{self}} + b_{\text{self}}) + (1 - \alpha)(\hat{A}(X W_{\text{neigh}} + b_{\text{neigh}}))$, where $\alpha = \sigma(\text{gate\_logit})$.
- Forward pass:
  - $H^{(0)} = \text{InputDropout}_{0.15}(X)$
  - $H^{(1)} = \text{Dropout}_{0.4}(\text{GELU}(\text{LayerNorm}(\text{gcn1}(H^{(0)}, \hat{A}))))$, learned $\alpha_1 \approx 0.4435$
  - $H^{(2)} = \text{Dropout}_{0.4}(\text{GELU}(\text{LayerNorm}(\text{gcn2}(H^{(1)}, \hat{A}) + H^{(1)})))$, learned $\alpha_2 \approx 0.4634$
  - $\hat{Y} = \text{softmax}(H^{(2)} W_{\text{out}} + b_{\text{out}})$
  During inference (`model.eval()`), all dropout layers are disabled.

## 5. Community Inference & Explainability
- **Baseline (`kind="baseline"`)**: Evaluates the student node appended to the 600-node reference graph with self-loop only (`edges=[]`).
- **Updated (`kind="updated"`)**: Appends all imported `community_students` alongside the requesting student and injects community-declared undirected edges into $\hat{A}$.
- **Explainability (`POST /explain`)**: Computes **6-feature masking sensitivity** (counterfactual probability shift when zeroing each of the 6 behavioural feature blocks), **Gradient × Input** attributions across all 287 hybrid dimensions, probability shift (`updated - baseline`), learned hop gate values, and neighbor predictions.

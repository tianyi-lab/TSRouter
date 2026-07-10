"""
TS-Router: Time Series Router with 4-partite GNN.

4-partite graph:
  Task nodes (4)  → Query nodes (4125)  → Modality nodes (3) ↔ Model nodes (6)
"""

import random
import numpy as np
import torch
import pandas as pd
import json
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))
from graph_nn import FormData, GNNPrediction, MergedFormData, MergedGNNPrediction

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'data_processing'))
from utils import loadjson, loadpkl

device = "cuda" if torch.cuda.is_available() else "cpu"



class TSRouterPrediction:
    """Main TS-Router class: data preparation, training, and prediction."""

    def __init__(self, router_data_path, model_desc_path, candidate_embedding_path, config):
        self.config = config
        self.data_df = pd.read_csv(router_data_path)
        self.model_desc = loadjson(model_desc_path)

        # Build candidate list (same order as in construct_router_data.py)
        self.candidate_names = self._build_candidate_names()
        self.num_candidates = len(self.candidate_names)
        self.num_query = int(len(self.data_df) / self.num_candidates)
        self.num_task = config['num_task']
        self.num_modality = config['num_modality']
        self.num_model = config['num_model']

        print(f"Loaded router data: {len(self.data_df)} rows")
        print(f"  Queries: {self.num_query}")
        print(f"  Candidates: {self.num_candidates}")
        print(f"  Tasks: {self.num_task}")
        print(f"  Modalities: {self.num_modality}")
        print(f"  Models: {self.num_model}")

        self.set_seed(self.config['seed'])

        self.prepare_data_for_GNN()
        self.split_data()

        self.form_data = FormData(device)

        # Feature dimensions
        self.task_dim = self.task_node_features.shape[1]
        self.query_dim = self.query_embedding_list.shape[1]
        self.modality_dim = self.modality_embeddings.shape[1]
        self.model_dim = self.model_embeddings.shape[1]

        ts_stat_dim = self.ts_stat_features.shape[1] if self.ts_stat_features is not None else 0
        self.GNN_predict = GNNPrediction(
            task_dim=self.task_dim,
            query_dim=self.query_dim,
            modality_dim=self.modality_dim,
            model_dim=self.model_dim,
            hidden_features_size=self.config['embedding_dim'],
            in_edges_size=self.config['edge_dim'],
            config=self.config,
            device=device,
            num_layers=self.config.get('num_layers', 2),
            heads=self.config.get('heads', 2),
            use_reverse_edges=self.config.get('use_reverse_edges', False),
            skip_query_model_edges=self.config.get('skip_query_model_edges', False),
            ts_stat_dim=ts_stat_dim,
            pred_mode=self.config.get('pred_mode', 'mlp'),
        )
        print("GNN training successfully initialized.")
        self.train_GNN()

    def _build_candidate_names(self):
        """Build ordered list of adopted candidate names matching data construction order."""
        names = []
        for model_name, info in self.model_desc["LLMs"].items():
            if info.get("split", "adopted") != "adopted":
                continue
            names.append(f"text|{model_name}")
        for model_name, info in self.model_desc["VLMs"].items():
            if info.get("split", "adopted") != "adopted":
                continue
            for modality in info.get("modalities", ["visual", "mix"]):
                names.append(f"{modality}|{model_name}")
        return names

    def _build_candidate_decomposition(self):
        """Build mapping: candidate_idx → (modality_local_idx, model_local_idx).

        Also builds modality_names and model_names lists for reference.
        """
        modality_names = ["text", "visual", "mix"]
        # Model order: LLMs first, then VLMs (adopted only)
        model_names = []
        for name, info in self.model_desc["LLMs"].items():
            if info.get("split", "adopted") == "adopted":
                model_names.append(name)
        for name, info in self.model_desc["VLMs"].items():
            if info.get("split", "adopted") == "adopted":
                model_names.append(name)

        modality_to_idx = {m: i for i, m in enumerate(modality_names)}
        model_to_idx = {m: i for i, m in enumerate(model_names)}

        decomp = []
        for cand_name in self.candidate_names:
            modality, model = cand_name.split("|")
            decomp.append((modality_to_idx[modality], model_to_idx[model]))

        self.modality_names = modality_names
        self.model_names_list = model_names
        self.candidate_decomposition = decomp
        return decomp

    def set_seed(self, seed):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    def _aggregate_task_features_from_queries(self, data_dir, task_categories, category_to_idx, task_category_map):
        """Aggregate per-query task description embeddings into per-category features."""
        task_emb_per_query = np.load(os.path.join(data_dir, "task_desc_embeddings.npy")).astype(np.float32)
        dim = task_emb_per_query.shape[1]
        features = np.zeros((len(task_categories), dim), dtype=np.float32)
        counts = np.zeros(len(task_categories))
        for q_idx in range(self.num_query):
            raw_tt = self.data_df.iloc[q_idx * self.num_candidates]['task_type']
            cat = task_category_map.get(raw_tt, raw_tt)
            cat_idx = category_to_idx.get(cat)
            if cat_idx is not None:
                features[cat_idx] += task_emb_per_query[q_idx]
                counts[cat_idx] += 1
        for i in range(len(task_categories)):
            if counts[i] > 0:
                features[i] /= counts[i]
        return features

    def prepare_data_for_GNN(self):
        """Load precomputed embeddings and features for the 4-partite graph."""
        data_dir = os.path.dirname(self.config['saved_router_data_path'])

        # Query embeddings
        self.query_embedding_list = np.load(
            os.path.join(data_dir, "query_embeddings.npy")
        ).astype(np.float32)
        print(f"  Query features: {self.query_embedding_list.shape}")

        # Task category mapping
        task_categories = self.config['task_types']
        category_to_idx = {t: i for i, t in enumerate(task_categories)}
        task_category_map = self.config.get('task_category_map', {})

        # Task node features
        task_node_path = os.path.join(data_dir, "task_node_features.npy")
        if os.path.exists(task_node_path):
            raw_task_features = np.load(task_node_path).astype(np.float32)
            if raw_task_features.shape[0] == len(task_categories):
                self.task_node_features = raw_task_features
            else:
                print(f"  Re-aggregating task features: {raw_task_features.shape[0]} → {len(task_categories)} categories")
                self.task_node_features = self._aggregate_task_features_from_queries(
                    data_dir, task_categories, category_to_idx, task_category_map)
        else:
            self.task_node_features = self._aggregate_task_features_from_queries(
                data_dir, task_categories, category_to_idx, task_category_map)
        print(f"  Task node features: {self.task_node_features.shape}")

        # Task type index per query
        self.task_type_indices = np.array([
            category_to_idx.get(
                task_category_map.get(
                    self.data_df.iloc[q * self.num_candidates]['task_type'],
                    self.data_df.iloc[q * self.num_candidates]['task_type']
                ), 0)
            for q in range(self.num_query)
        ], dtype=np.int64)
        print(f"  Task type indices: {self.task_type_indices.shape}, unique={np.unique(self.task_type_indices)}")

        # Modality embeddings (3, D)
        modality_emb_path = os.path.join(data_dir, "modality_embeddings.npy")
        self.modality_embeddings = np.load(modality_emb_path).astype(np.float32)
        print(f"  Modality features: {self.modality_embeddings.shape}")

        # Model embeddings (6, D)
        model_emb_path = os.path.join(data_dir, "model_embeddings.npy")
        self.model_embeddings = np.load(model_emb_path).astype(np.float32)
        print(f"  Model features: {self.model_embeddings.shape}")

        # Candidate decomposition
        self._build_candidate_decomposition()
        print(f"  Candidate decomposition: {len(self.candidate_decomposition)} candidates")
        for i, (m, l) in enumerate(self.candidate_decomposition):
            print(f"    [{i}] {self.candidate_names[i]} → modality={m} ({self.modality_names[m]}), model={l} ({self.model_names_list[l]})")

        # TS statistical features + KNN edges (optional)
        self.ts_stat_features = None
        self.qq_edge_index = None
        knn_k = self.config.get('knn_k', 0)
        if knn_k > 0:
            knn_source = self.config.get('knn_source', 'ts_stat')
            # Load source features for KNN
            if knn_source == 'ts_stat':
                knn_feat = np.load(os.path.join(data_dir, "ts_stat_features.npy")).astype(np.float32)
            elif knn_source == 'query_emb':
                knn_feat = self.query_embedding_list
            else:  # 'both'
                ts_stat = np.load(os.path.join(data_dir, "ts_stat_features.npy")).astype(np.float32)
                knn_feat = np.concatenate([self.query_embedding_list, ts_stat], axis=-1)
            from sklearn.neighbors import NearestNeighbors
            nn_model = NearestNeighbors(n_neighbors=knn_k + 1, metric='euclidean')
            nn_model.fit(knn_feat)
            _, indices = nn_model.kneighbors(knn_feat)
            src = np.repeat(np.arange(self.num_query), knn_k)
            dst = indices[:, 1:].flatten()
            self.qq_edge_index = torch.tensor(np.stack([src, dst], axis=0), dtype=torch.long)
            print(f"  KNN edges: k={knn_k}, source={knn_source}, edges={self.qq_edge_index.shape[1]}")

            # Load ts_stat_features for learnable projection (if available)
            ts_stat_path = os.path.join(data_dir, "ts_stat_features.npy")
            if os.path.exists(ts_stat_path):
                self.ts_stat_features = np.load(ts_stat_path).astype(np.float32)

        # Raw effect and cost
        self.effect_list = np.array(self.data_df['effect'].tolist())
        self.cost_list = np.array(self.data_df['cost'].tolist())

    def _compute_qm_ql_edge_features(self, effect_matrix, cost_matrix):
        """Compute aggregated edge features for Q→Modality and Q→Model edges.

        For each (query, modality): average effect/cost across valid models with that modality.
        For each (query, model): average effect/cost across valid modalities with that model.

        Returns:
            qm_features: (Q*M, 4) with [0, 0, avg_effect, avg_cost]
            ql_features: (Q*L, 4) with [0, 0, avg_effect, avg_cost]
        """
        Q = self.num_query
        M = self.num_modality
        L = self.num_model
        C = self.num_candidates

        # Build reverse maps: modality_idx → list of candidate indices
        modality_to_cands = {m: [] for m in range(M)}
        model_to_cands = {l: [] for l in range(L)}
        for c_idx, (m_idx, l_idx) in enumerate(self.candidate_decomposition):
            modality_to_cands[m_idx].append(c_idx)
            model_to_cands[l_idx].append(c_idx)

        # Q→Modality features
        qm_features = np.zeros((Q * M, 4), dtype=np.float32)
        for q in range(Q):
            for m in range(M):
                cands = modality_to_cands[m]
                if cands:
                    avg_eff = np.mean([effect_matrix[q, c] for c in cands])
                    avg_cost = np.mean([cost_matrix[q, c] for c in cands])
                    idx = q * M + m
                    qm_features[idx] = [0.0, 0.0, avg_eff, avg_cost]

        # Q→Model features
        ql_features = np.zeros((Q * L, 4), dtype=np.float32)
        for q in range(Q):
            for l in range(L):
                cands = model_to_cands[l]
                if cands:
                    avg_eff = np.mean([effect_matrix[q, c] for c in cands])
                    avg_cost = np.mean([cost_matrix[q, c] for c in cands])
                    idx = q * L + l
                    ql_features[idx] = [0.0, 0.0, avg_eff, avg_cost]

        return qm_features, ql_features

    def split_data(self):
        """Split data into train/validate/test sets globally by query index."""
        split_ratio = self.config['split_ratio']

        train_size = int(self.num_query * split_ratio[0])
        val_size = int(self.num_query * split_ratio[1])

        # Shuffle query indices for random split
        query_indices = list(range(self.num_query))
        rng = random.Random(self.config['seed'])
        rng.shuffle(query_indices)

        train_queries = set(query_indices[:train_size])
        val_queries = set(query_indices[train_size:train_size + val_size])
        test_queries = set(query_indices[train_size + val_size:])

        # Per-(query, candidate) edge masks
        train_idx = []
        validate_idx = []
        test_idx = []

        for q in range(self.num_query):
            edge_start = q * self.num_candidates
            edge_range = list(range(edge_start, edge_start + self.num_candidates))
            if q in train_queries:
                train_idx.extend(edge_range)
            elif q in val_queries:
                validate_idx.extend(edge_range)
            else:
                test_idx.extend(edge_range)

        print(f"  Split: train={len(train_queries)} val={len(val_queries)} test={len(test_queries)} queries")

        # Save raw effect/cost before scenario weighting (for Q→M/Q→L edge features)
        raw_effect = self.effect_list.copy()
        raw_cost = self.cost_list.copy()

        # Apply scenario weighting: weighted_effect = alpha * effect - beta * cost
        alpha = self.config.get('alpha', None)
        beta = self.config.get('beta', None)
        if alpha is not None and beta is not None:
            self.effect_list = alpha * self.effect_list - beta * self.cost_list
        else:
            scenario = self.config['scenario']
            if scenario == "Performance First":
                self.effect_list = 1.0 * self.effect_list - 0.0 * self.cost_list
            elif scenario == "Balance":
                self.effect_list = 0.5 * self.effect_list - 0.5 * self.cost_list
            else:  # Cost First
                self.effect_list = 0.2 * self.effect_list - 0.8 * self.cost_list

        # Compute soft labels from weighted effect (softmax with temperature)
        effect_re = self.effect_list.reshape(-1, self.num_candidates)
        temperature = self.config.get('label_temperature', 0.1)
        scaled = effect_re / temperature
        scaled = scaled - scaled.max(axis=1, keepdims=True)  # numerical stability
        exp_scaled = np.exp(scaled)
        soft_labels = exp_scaled / exp_scaled.sum(axis=1, keepdims=True)
        self.label = soft_labels.reshape(-1)

        # Compute Q→Modality and Q→Model aggregated edge features (from raw data)
        raw_effect_matrix = raw_effect.reshape(-1, self.num_candidates)
        raw_cost_matrix = raw_cost.reshape(-1, self.num_candidates)
        self.qm_edge_features, self.ql_edge_features = self._compute_qm_ql_edge_features(
            raw_effect_matrix, raw_cost_matrix)
        print(f"  Q→Modality edge features: {self.qm_edge_features.shape}")
        print(f"  Q→Model edge features: {self.ql_edge_features.shape}")

        # Per-(query, candidate) masks
        num_qc_edges = self.num_query * self.num_candidates
        self.mask_train = torch.zeros(num_qc_edges)
        self.mask_train[train_idx] = 1

        self.mask_validate = torch.zeros(num_qc_edges)
        self.mask_validate[validate_idx] = 1

        self.mask_test = torch.zeros(num_qc_edges)
        self.mask_test[test_idx] = 1

        # Per-query masks (for Q→M/Q→L edge visibility)
        self.query_train_mask = torch.zeros(self.num_query, dtype=torch.bool)
        for q in train_queries:
            self.query_train_mask[q] = True

        self.query_val_mask = torch.zeros(self.num_query, dtype=torch.bool)
        for q in val_queries:
            self.query_val_mask[q] = True

        self.query_test_mask = torch.zeros(self.num_query, dtype=torch.bool)
        for q in test_queries:
            self.query_test_mask[q] = True

    def train_GNN(self):
        """Formulate 4-partite graph data and train GNN."""

        def _form(edge_mask):
            return self.form_data.formulation(
                task_features=self.task_node_features,
                query_features=self.query_embedding_list,
                modality_features=self.modality_embeddings,
                model_features=self.model_embeddings,
                task_type_indices=self.task_type_indices,
                candidate_decomposition=self.candidate_decomposition,
                num_task=self.num_task,
                num_modality=self.num_modality,
                num_model=self.num_model,
                num_candidates=self.num_candidates,
                qm_edge_features=self.qm_edge_features,
                ql_edge_features=self.ql_edge_features,
                effect_list=self.effect_list,
                label=self.label,
                edge_mask=edge_mask,
                train_mask=self.mask_train,
                valide_mask=self.mask_validate,
                test_mask=self.mask_test,
                query_train_mask=self.query_train_mask,
                query_val_mask=self.query_val_mask,
                query_test_mask=self.query_test_mask,
                qq_edge_index=self.qq_edge_index,
                ts_stat_features=self.ts_stat_features,
            )

        self.data_for_GNN_train = _form(self.mask_train)
        self.data_for_GNN_validate = _form(self.mask_validate)
        self.data_for_test = _form(self.mask_test)

        print("\n" + "=" * 60)
        print("Starting GNN Training (4-partite graph)")
        print(f"  Nodes: {self.num_task} task + {self.num_query} query + "
              f"{self.num_modality} modality + {self.num_model} model = "
              f"{self.num_task + self.num_query + self.num_modality + self.num_model} total")
        print("=" * 60)
        self.train_results = self.GNN_predict.train_validate(
            data=self.data_for_GNN_train,
            data_validate=self.data_for_GNN_validate,
            data_for_test=self.data_for_test,
        )

    def test_GNN(self):
        """Run test and decode predictions."""
        result, loss = self.GNN_predict.test(
            data=self.data_for_test,
            model_path=self.config['model_path'],
        )
        print(f"\nTest Result - Predicted score: {result:.4f}, Loss: {loss:.4f}")

        # Decode predictions
        self.decode_predictions()
        return result

    def decode_predictions(self):
        """Decode predicted candidate indices into (modality, model) pairs."""
        self.GNN_predict.model.eval()
        candidate_num = self.config['candidate_num']
        mask = self.data_for_test.edge_mask.clone().bool()
        query_can_see = torch.logical_or(self.query_val_mask.bool(), self.query_train_mask.bool())

        with torch.no_grad():
            edge_predict = self.GNN_predict._forward(
                self.data_for_test, query_can_see, mask)

        edge_predict = edge_predict.reshape(-1, candidate_num)
        pred_idx = torch.argmax(edge_predict, 1).cpu().numpy()

        # Decode
        print("\n" + "=" * 60)
        print("Prediction Decoding (Test Set)")
        print("=" * 60)

        modality_count = {"text": 0, "visual": 0, "mix": 0}
        model_count = {}

        for idx in pred_idx:
            cand_name = self.candidate_names[idx]
            modality, model = cand_name.split("|")
            modality_count[modality] += 1
            model_count[model] = model_count.get(model, 0) + 1

        total = len(pred_idx)
        print(f"\nModality distribution ({total} test queries):")
        for m, c in modality_count.items():
            print(f"  {m}: {c} ({c/total*100:.1f}%)")

        print(f"\nModel distribution:")
        for m, c in sorted(model_count.items(), key=lambda x: -x[1]):
            print(f"  {m}: {c} ({c/total*100:.1f}%)")

        # Per-candidate frequency
        from collections import Counter
        cand_counter = Counter()
        for idx in pred_idx:
            cand_counter[self.candidate_names[idx]] += 1
        print(f"\nTop candidates:")
        for name, count in cand_counter.most_common(10):
            print(f"  {name}: {count} ({count/total*100:.1f}%)")


class MergedTSRouterPrediction:
    """TS-Router ablation: 3-partite graph with merged candidate nodes.

    Instead of separate modality (3) and model (6) nodes,
    uses 9 candidate nodes with features = concat(modality_emb, model_emb).
    """

    def __init__(self, router_data_path, model_desc_path, candidate_embedding_path, config):
        self.config = config
        self.data_df = pd.read_csv(router_data_path)
        self.model_desc = loadjson(model_desc_path)

        self.candidate_names = self._build_candidate_names()
        self.num_candidates = len(self.candidate_names)
        self.num_query = int(len(self.data_df) / self.num_candidates)
        self.num_task = config['num_task']

        print(f"[Merged] Loaded router data: {len(self.data_df)} rows")
        print(f"  Queries: {self.num_query}, Candidates: {self.num_candidates}, Tasks: {self.num_task}")

        self.set_seed(self.config['seed'])
        self.prepare_data_for_GNN()
        self.split_data()

        self.form_data = MergedFormData(device)

        self.task_dim = self.task_node_features.shape[1]
        self.query_dim = self.query_embedding_list.shape[1]
        self.candidate_dim = self.candidate_features.shape[1]

        ts_stat_dim = self.ts_stat_features.shape[1] if self.ts_stat_features is not None else 0
        self.GNN_predict = MergedGNNPrediction(
            task_dim=self.task_dim,
            query_dim=self.query_dim,
            candidate_dim=self.candidate_dim,
            hidden_features_size=self.config['embedding_dim'],
            config=self.config,
            device=device,
            num_layers=self.config.get('num_layers', 2),
            heads=self.config.get('heads', 2),
            use_reverse_edges=self.config.get('use_reverse_edges', False),
            ts_stat_dim=ts_stat_dim,
        )
        print("Merged GNN training successfully initialized.")
        self.train_GNN()

    def _build_candidate_names(self):
        names = []
        for model_name, info in self.model_desc["LLMs"].items():
            if info.get("split", "adopted") != "adopted":
                continue
            names.append(f"text|{model_name}")
        for model_name, info in self.model_desc["VLMs"].items():
            if info.get("split", "adopted") != "adopted":
                continue
            for modality in info.get("modalities", ["visual", "mix"]):
                names.append(f"{modality}|{model_name}")
        return names

    def set_seed(self, seed):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    def _aggregate_task_features_from_queries(self, data_dir, task_categories, category_to_idx, task_category_map):
        task_emb_per_query = np.load(os.path.join(data_dir, "task_desc_embeddings.npy")).astype(np.float32)
        dim = task_emb_per_query.shape[1]
        features = np.zeros((len(task_categories), dim), dtype=np.float32)
        counts = np.zeros(len(task_categories))
        for q_idx in range(self.num_query):
            raw_tt = self.data_df.iloc[q_idx * self.num_candidates]['task_type']
            cat = task_category_map.get(raw_tt, raw_tt)
            cat_idx = category_to_idx.get(cat)
            if cat_idx is not None:
                features[cat_idx] += task_emb_per_query[q_idx]
                counts[cat_idx] += 1
        for i in range(len(task_categories)):
            if counts[i] > 0:
                features[i] /= counts[i]
        return features

    def prepare_data_for_GNN(self):
        data_dir = os.path.dirname(self.config['saved_router_data_path'])

        self.query_embedding_list = np.load(
            os.path.join(data_dir, "query_embeddings.npy")
        ).astype(np.float32)

        task_categories = self.config['task_types']
        category_to_idx = {t: i for i, t in enumerate(task_categories)}
        task_category_map = self.config.get('task_category_map', {})

        task_node_path = os.path.join(data_dir, "task_node_features.npy")
        if os.path.exists(task_node_path):
            raw_task_features = np.load(task_node_path).astype(np.float32)
            if raw_task_features.shape[0] == len(task_categories):
                self.task_node_features = raw_task_features
            else:
                self.task_node_features = self._aggregate_task_features_from_queries(
                    data_dir, task_categories, category_to_idx, task_category_map)
        else:
            self.task_node_features = self._aggregate_task_features_from_queries(
                data_dir, task_categories, category_to_idx, task_category_map)

        self.task_type_indices = np.array([
            category_to_idx.get(
                task_category_map.get(
                    self.data_df.iloc[q * self.num_candidates]['task_type'],
                    self.data_df.iloc[q * self.num_candidates]['task_type']
                ), 0)
            for q in range(self.num_query)
        ], dtype=np.int64)

        # Candidate features = concat(modality_emb, model_emb)
        modality_emb = np.load(os.path.join(data_dir, "modality_embeddings.npy")).astype(np.float32)
        model_emb = np.load(os.path.join(data_dir, "model_embeddings.npy")).astype(np.float32)

        modality_names = ["text", "visual", "mix"]
        model_names = []
        for name, info in self.model_desc["LLMs"].items():
            if info.get("split", "adopted") == "adopted":
                model_names.append(name)
        for name, info in self.model_desc["VLMs"].items():
            if info.get("split", "adopted") == "adopted":
                model_names.append(name)
        modality_to_idx = {m: i for i, m in enumerate(modality_names)}
        model_to_idx = {m: i for i, m in enumerate(model_names)}

        cand_feats = []
        for cand_name in self.candidate_names:
            mod, mdl = cand_name.split("|")
            m_idx = modality_to_idx[mod]
            l_idx = model_to_idx[mdl]
            cand_feats.append(modality_emb[m_idx] + model_emb[l_idx])
        self.candidate_features = np.array(cand_feats, dtype=np.float32)
        print(f"  Candidate features (merged): {self.candidate_features.shape}")

        # KNN edges (optional)
        self.ts_stat_features = None
        self.qq_edge_index = None
        knn_k = self.config.get('knn_k', 0)
        if knn_k > 0:
            knn_source = self.config.get('knn_source', 'ts_stat')
            if knn_source == 'ts_stat':
                knn_feat = np.load(os.path.join(data_dir, "ts_stat_features.npy")).astype(np.float32)
            elif knn_source == 'query_emb':
                knn_feat = self.query_embedding_list
            else:
                ts_stat = np.load(os.path.join(data_dir, "ts_stat_features.npy")).astype(np.float32)
                knn_feat = np.concatenate([self.query_embedding_list, ts_stat], axis=-1)
            from sklearn.neighbors import NearestNeighbors
            nn_model = NearestNeighbors(n_neighbors=knn_k + 1, metric='euclidean')
            nn_model.fit(knn_feat)
            _, indices = nn_model.kneighbors(knn_feat)
            src = np.repeat(np.arange(self.num_query), knn_k)
            dst = indices[:, 1:].flatten()
            self.qq_edge_index = torch.tensor(np.stack([src, dst], axis=0), dtype=torch.long)
            print(f"  KNN edges: k={knn_k}, source={knn_source}, edges={self.qq_edge_index.shape[1]}")
            ts_stat_path = os.path.join(data_dir, "ts_stat_features.npy")
            if os.path.exists(ts_stat_path):
                self.ts_stat_features = np.load(ts_stat_path).astype(np.float32)

        self.effect_list = np.array(self.data_df['effect'].tolist())
        self.cost_list = np.array(self.data_df['cost'].tolist())

    def split_data(self):
        split_ratio = self.config['split_ratio']
        train_size = int(self.num_query * split_ratio[0])
        val_size = int(self.num_query * split_ratio[1])

        query_indices = list(range(self.num_query))
        rng = random.Random(self.config['seed'])
        rng.shuffle(query_indices)

        train_queries = set(query_indices[:train_size])
        val_queries = set(query_indices[train_size:train_size + val_size])
        test_queries = set(query_indices[train_size + val_size:])

        train_idx, validate_idx, test_idx = [], [], []
        for q in range(self.num_query):
            edge_start = q * self.num_candidates
            edge_range = list(range(edge_start, edge_start + self.num_candidates))
            if q in train_queries:
                train_idx.extend(edge_range)
            elif q in val_queries:
                validate_idx.extend(edge_range)
            else:
                test_idx.extend(edge_range)

        print(f"  Split: train={len(train_queries)} val={len(val_queries)} test={len(test_queries)} queries")

        alpha = self.config.get('alpha', None)
        beta = self.config.get('beta', None)
        if alpha is not None and beta is not None:
            self.effect_list = alpha * self.effect_list - beta * self.cost_list
        else:
            scenario = self.config['scenario']
            if scenario == "Performance First":
                self.effect_list = 1.0 * self.effect_list - 0.0 * self.cost_list
            elif scenario == "Balance":
                self.effect_list = 0.5 * self.effect_list - 0.5 * self.cost_list
            else:
                self.effect_list = 0.2 * self.effect_list - 0.8 * self.cost_list

        effect_re = self.effect_list.reshape(-1, self.num_candidates)
        temperature = self.config.get('label_temperature', 0.1)
        scaled = effect_re / temperature
        scaled = scaled - scaled.max(axis=1, keepdims=True)
        exp_scaled = np.exp(scaled)
        soft_labels = exp_scaled / exp_scaled.sum(axis=1, keepdims=True)
        self.label = soft_labels.reshape(-1)

        num_qc_edges = self.num_query * self.num_candidates
        self.mask_train = torch.zeros(num_qc_edges)
        self.mask_train[train_idx] = 1
        self.mask_validate = torch.zeros(num_qc_edges)
        self.mask_validate[validate_idx] = 1
        self.mask_test = torch.zeros(num_qc_edges)
        self.mask_test[test_idx] = 1

        self.query_train_mask = torch.zeros(self.num_query, dtype=torch.bool)
        for q in train_queries:
            self.query_train_mask[q] = True
        self.query_val_mask = torch.zeros(self.num_query, dtype=torch.bool)
        for q in val_queries:
            self.query_val_mask[q] = True
        self.query_test_mask = torch.zeros(self.num_query, dtype=torch.bool)
        for q in test_queries:
            self.query_test_mask[q] = True

    def train_GNN(self):
        def _form(edge_mask):
            return self.form_data.formulation(
                task_features=self.task_node_features,
                query_features=self.query_embedding_list,
                candidate_features=self.candidate_features,
                task_type_indices=self.task_type_indices,
                num_task=self.num_task,
                num_candidates=self.num_candidates,
                effect_list=self.effect_list,
                label=self.label,
                edge_mask=edge_mask,
                train_mask=self.mask_train,
                valide_mask=self.mask_validate,
                test_mask=self.mask_test,
                query_train_mask=self.query_train_mask,
                query_val_mask=self.query_val_mask,
                query_test_mask=self.query_test_mask,
                qq_edge_index=self.qq_edge_index,
                ts_stat_features=self.ts_stat_features,
            )

        self.data_for_GNN_train = _form(self.mask_train)
        self.data_for_GNN_validate = _form(self.mask_validate)
        self.data_for_test = _form(self.mask_test)

        print(f"\nStarting Merged GNN Training (3-partite graph)")
        print(f"  Nodes: {self.num_task} task + {self.num_query} query + "
              f"{self.num_candidates} candidate = "
              f"{self.num_task + self.num_query + self.num_candidates} total")
        self.train_results = self.GNN_predict.train_validate(
            data=self.data_for_GNN_train,
            data_validate=self.data_for_GNN_validate,
            data_for_test=self.data_for_test,
        )

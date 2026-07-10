"""
GNN model for TS-Router — 4-partite heterogeneous graph architecture.

Four node types:
  - Task nodes     (4)    : one per macro task category
  - Query nodes    (4125) : question embedding + TS statistical features
  - Modality nodes (3)    : text, visual, mix
  - Model nodes    (6)    : one per adopted model

Five edge types (heterogeneous):
  - (task,    to,       query)    — structural, always visible
  - (modality, to,      model)    — structural, always visible
  - (model,   to,       modality) — structural, always visible
  - (query,   to_mod,   modality) — visible for train queries only
  - (query,   to_model, model)    — visible for train queries only

Prediction: MLP score(q, m, l) = MLP(h_q ⊙ (h_m + h_l))  with residual HGT
"""

import torch
import torch.nn.functional as F
from torch_geometric.nn import HGTConv
from torch_geometric.data import Data
import torch.nn as nn
from torch.optim import AdamW

# ── Heterogeneous graph metadata ──────────────────────────────────────────
NODE_TYPES = ['task', 'query', 'modality', 'model']
EDGE_TYPES = [
    ('task',     'to',       'query'),
    ('modality', 'to',       'model'),
    ('model',    'to',       'modality'),
    ('query',    'to_mod',   'modality'),
    ('query',    'to_model', 'model'),
    ('query',    'similar_to', 'query'),
    # Reverse edges (bidirectional message passing)
    ('query',    'belongs_to', 'task'),
    ('modality', 'chosen_by',  'query'),
    ('model',    'chosen_by',  'query'),
]
METADATA = (NODE_TYPES, EDGE_TYPES)


class FeatureAlign(nn.Module):
    """Project task, query, modality, and model features into a common space."""

    def __init__(self, task_dim, query_dim, modality_dim, model_dim, common_dim,
                 ts_stat_dim=0):
        super().__init__()
        self.ts_stat_dim = ts_stat_dim
        self.task_transform = nn.Linear(task_dim, common_dim * 2)
        self.modality_transform = nn.Linear(modality_dim, common_dim * 2)
        self.model_transform = nn.Linear(model_dim, common_dim * 2)
        if ts_stat_dim > 0:
            self.ts_projection = nn.Sequential(
                nn.Linear(ts_stat_dim, query_dim // 2),
                nn.ReLU(),
                nn.Linear(query_dim // 2, query_dim),
            )
            self.query_transform = nn.Linear(query_dim * 2, common_dim * 2)
        else:
            self.query_transform = nn.Linear(query_dim, common_dim * 2)

    def forward(self, task_features, query_features, modality_features, model_features,
                ts_stat_features=None):
        """Return dict of aligned features per node type."""
        if self.ts_stat_dim > 0 and ts_stat_features is not None:
            ts_projected = self.ts_projection(ts_stat_features)
            query_input = torch.cat([query_features, ts_projected], dim=-1)
        else:
            query_input = query_features
        return {
            'task': self.task_transform(task_features),
            'query': self.query_transform(query_input),
            'modality': self.modality_transform(modality_features),
            'model': self.model_transform(model_features),
        }


class EncoderDecoderNet(nn.Module):
    """HGT encoder-decoder for 4-partite heterogeneous graph."""

    def __init__(self, task_dim, query_dim, modality_dim, model_dim,
                 hidden_features, in_edges, num_layers=2, heads=2,
                 use_reverse_edges=False, ts_stat_dim=0,
                 skip_query_model_edges=False, pred_mode='mlp'):
        super().__init__()
        self.num_layers = num_layers
        self.hidden_dim = hidden_features * 2
        self.use_reverse_edges = use_reverse_edges
        self.skip_query_model_edges = skip_query_model_edges
        self.pred_mode = pred_mode
        self.model_align = FeatureAlign(
            task_dim, query_dim, modality_dim, model_dim, hidden_features,
            ts_stat_dim=ts_stat_dim,
        )
        self.convs = nn.ModuleList([
            HGTConv(
                in_channels=self.hidden_dim,
                out_channels=self.hidden_dim,
                metadata=METADATA,
                heads=heads,
            )
            for _ in range(num_layers)
        ])
        if pred_mode == 'mlp':
            self.pred_mlp = nn.Sequential(
                nn.Linear(self.hidden_dim, hidden_features),
                nn.ReLU(),
                nn.Linear(hidden_features, 1),
            )

    def _build_edge_index_dict(self, tq_edge_index, ml_edge_index,
                                qm_edge_index, ql_edge_index,
                                query_can_see,
                                num_task, num_query, num_modality, num_model,
                                qq_edge_index=None):
        """Convert global edge indices to per-type LOCAL edge indices for HGTConv."""
        m_off = num_task + num_query
        l_off = m_off + num_modality

        # Task → Query (always visible)
        # tq_edge_index[0] is already local task idx (0..T-1)
        # tq_edge_index[1] is query_global, need to subtract num_task
        tq_local = torch.stack([tq_edge_index[0], tq_edge_index[1] - num_task])

        # Modality ↔ Model (always visible, split bidirectional edges)
        ml_src = ml_edge_index[0]
        ml_dst = ml_edge_index[1]
        is_m2l = (ml_src >= m_off) & (ml_src < l_off)
        m2l_idx = torch.stack([ml_src[is_m2l] - m_off, ml_dst[is_m2l] - l_off])
        l2m_idx = torch.stack([ml_src[~is_m2l] - l_off, ml_dst[~is_m2l] - m_off])

        # Query → Modality (visible for train queries only)
        qm_vis = query_can_see.repeat_interleave(num_modality)
        qm_vis_edges = qm_edge_index[:, qm_vis]
        qm_local = torch.stack([qm_vis_edges[0] - num_task, qm_vis_edges[1] - m_off])

        # Query → Model (visible for train queries only)
        ql_vis = query_can_see.repeat_interleave(num_model)
        ql_vis_edges = ql_edge_index[:, ql_vis]
        ql_local = torch.stack([ql_vis_edges[0] - num_task, ql_vis_edges[1] - l_off])

        edge_dict = {
            ('task',     'to',       'query'):    tq_local,
            ('modality', 'to',       'model'):    m2l_idx,
            ('model',    'to',       'modality'): l2m_idx,
            ('query',    'to_mod',   'modality'): qm_local,
        }

        if not self.skip_query_model_edges:
            edge_dict[('query', 'to_model', 'model')] = ql_local

        # Reverse edges (bidirectional message passing, optional)
        if self.use_reverse_edges:
            # Query → Task (reverse of Task → Query, always visible)
            edge_dict[('query', 'belongs_to', 'task')] = torch.stack([tq_local[1], tq_local[0]])
            # Modality → Query (reverse of Query → Modality, train-only)
            edge_dict[('modality', 'chosen_by', 'query')] = torch.stack([qm_local[1], qm_local[0]])
            # Model → Query (reverse of Query → Model, train-only)
            if not self.skip_query_model_edges:
                edge_dict[('model', 'chosen_by', 'query')] = torch.stack([ql_local[1], ql_local[0]])

        # Query-Query similarity edges (already local indices)
        if qq_edge_index is not None:
            edge_dict[('query', 'similar_to', 'query')] = qq_edge_index

        return edge_dict

    def forward(self, task_features, query_features, modality_features, model_features,
                tq_edge_index, tq_edge_weight,
                ml_edge_index, ml_edge_weight,
                qm_edge_index, qm_edge_weight,
                ql_edge_index, ql_edge_weight,
                query_can_see, pred_mask, candidate_decomp, num_candidates,
                qq_edge_index=None, ts_stat_features=None):
        """
        4-partite heterogeneous graph forward pass using HGTConv.
        """
        num_task = task_features.shape[0]
        num_query = query_features.shape[0]
        num_modality = modality_features.shape[0]
        num_model = model_features.shape[0]

        # ── Node feature alignment → x_dict ──────────────────────────
        x_dict = self.model_align(task_features, query_features,
                                  modality_features, model_features,
                                  ts_stat_features=ts_stat_features)

        # ── Build heterogeneous edge_index_dict (local indices) ──────
        edge_index_dict = self._build_edge_index_dict(
            tq_edge_index, ml_edge_index, qm_edge_index, ql_edge_index,
            query_can_see, num_task, num_query, num_modality, num_model,
            qq_edge_index=qq_edge_index,
        )

        # ── HGT message passing with residual connections ────────────
        # Note: HGTConv only returns updated features for node types with
        # incoming edges. 'task' has no incoming edges (only outgoing to query),
        # so it won't appear in x_dict_new — keep its features unchanged.
        for conv in self.convs:
            x_dict_new = conv(x_dict, edge_index_dict)
            x_dict = {
                key: x_dict[key] + x_dict_new[key] if key in x_dict_new
                else x_dict[key]
                for key in x_dict
            }

        # ── Reconstruct stacked tensor for prediction ────────────────
        x = torch.cat([x_dict['task'], x_dict['query'],
                        x_dict['modality'], x_dict['model']], dim=0)

        # ── MLP prediction on (query, modality, model) triples ───────
        pred_indices = pred_mask.nonzero(as_tuple=True)[0]
        pred_q = pred_indices // num_candidates
        pred_c = pred_indices % num_candidates

        q_global = pred_q + num_task
        m_global = candidate_decomp[pred_c, 0] + num_task + num_query
        l_global = candidate_decomp[pred_c, 1] + num_task + num_query + num_modality

        combined = x[q_global] * (x[m_global] + x[l_global])
        if self.pred_mode == 'mlp':
            logits = self.pred_mlp(combined).squeeze(-1)
        else:
            logits = combined.sum(dim=-1)
        return logits


class FormData:
    """Build PyG Data object for the 4-partite graph."""

    def __init__(self, device):
        self.device = device

    def formulation(self, task_features, query_features, modality_features, model_features,
                    task_type_indices, candidate_decomposition,
                    num_task, num_modality, num_model, num_candidates,
                    qm_edge_features, ql_edge_features,
                    effect_list, label,
                    edge_mask, train_mask, valide_mask, test_mask,
                    query_train_mask, query_val_mask, query_test_mask,
                    qq_edge_index=None, ts_stat_features=None):
        """
        Build 4-partite graph Data object.

        candidate_decomposition : list of (modality_idx, model_idx) per candidate
        qm_edge_features        : (Q*M, edge_dim) — Q→Modality edge features
        ql_edge_features        : (Q*L, edge_dim) — Q→Model edge features
        effect_list             : (Q*C,) — weighted effect per (q,c) for evaluation
        """
        dev = self.device
        num_query = len(query_features)

        task_feat = torch.tensor(task_features, dtype=torch.float).to(dev)
        query_feat = torch.tensor(query_features, dtype=torch.float).to(dev)
        mod_feat = torch.tensor(modality_features, dtype=torch.float).to(dev)
        model_feat = torch.tensor(model_features, dtype=torch.float).to(dev)

        # Node offsets: [Task | Query | Modality | Model]
        q_off = num_task
        m_off = num_task + num_query
        l_off = m_off + num_modality

        # ── Task → Query edges (structural, always visible) ────────────
        tq_src = torch.tensor(task_type_indices, dtype=torch.long)
        tq_dst = torch.arange(num_query, dtype=torch.long) + q_off
        tq_edge_index = torch.stack([tq_src, tq_dst], dim=0).to(dev)
        tq_edge_weight = torch.zeros(num_query, 4, dtype=torch.float).to(dev)
        tq_edge_weight[:, 0] = 1.0  # [1, 0, 0, 0]

        # ── Modality ↔ Model structural edges (bidirectional, unique) ──
        ml_src, ml_dst = [], []
        seen_pairs = set()
        for m_idx, l_idx in candidate_decomposition:
            if (m_idx, l_idx) not in seen_pairs:
                seen_pairs.add((m_idx, l_idx))
                ml_src.extend([m_idx + m_off, l_idx + l_off])
                ml_dst.extend([l_idx + l_off, m_idx + m_off])
        ml_edge_index = torch.tensor([ml_src, ml_dst], dtype=torch.long).to(dev)
        ml_edge_weight = torch.zeros(len(ml_src), 4, dtype=torch.float).to(dev)
        ml_edge_weight[:, 1] = 1.0  # [0, 1, 0, 0]

        # ── Query → Modality edges (Q × M) ────────────────────────────
        qm_src = []
        qm_dst = []
        for q in range(num_query):
            for m in range(num_modality):
                qm_src.append(q + q_off)
                qm_dst.append(m + m_off)
        qm_edge_index = torch.tensor([qm_src, qm_dst], dtype=torch.long).to(dev)
        qm_ew = torch.tensor(qm_edge_features, dtype=torch.float).to(dev)

        # ── Query → Model edges (Q × L) ───────────────────────────────
        ql_src = []
        ql_dst = []
        for q in range(num_query):
            for l in range(num_model):
                ql_src.append(q + q_off)
                ql_dst.append(l + l_off)
        ql_edge_index = torch.tensor([ql_src, ql_dst], dtype=torch.long).to(dev)
        ql_ew = torch.tensor(ql_edge_features, dtype=torch.float).to(dev)

        # ── Candidate decomposition tensor ─────────────────────────────
        cand_decomp = torch.tensor(candidate_decomposition, dtype=torch.long).to(dev)

        # TS statistical features (optional, for learnable projection)
        ts_stat_feat = (torch.tensor(ts_stat_features, dtype=torch.float).to(dev)
                        if ts_stat_features is not None else None)

        # Query-Query KNN edges (local query indices, already 0-based)
        qq_ei = qq_edge_index.to(dev) if qq_edge_index is not None else None

        data = Data(
            task_features=task_feat,
            query_features=query_feat,
            modality_features=mod_feat,
            model_features=model_feat,
            ts_stat_features=ts_stat_feat,
            tq_edge_index=tq_edge_index,
            tq_edge_weight=tq_edge_weight,
            ml_edge_index=ml_edge_index,
            ml_edge_weight=ml_edge_weight,
            qm_edge_index=qm_edge_index,
            qm_edge_weight=qm_ew,
            ql_edge_index=ql_edge_index,
            ql_edge_weight=ql_ew,
            qq_edge_index=qq_ei,
            candidate_decomp=cand_decomp,
            num_candidates=num_candidates,
            edge_attr=torch.tensor(effect_list, dtype=torch.float).reshape(-1, 1).to(dev),
            label=torch.tensor(label, dtype=torch.float).to(dev),
            edge_mask=edge_mask,
            train_mask=train_mask,
            valide_mask=valide_mask,
            test_mask=test_mask,
            query_train_mask=query_train_mask,
            query_val_mask=query_val_mask,
            query_test_mask=query_test_mask,
        )
        return data


class GNNPrediction:
    """GNN training and prediction wrapper for 4-partite graph."""

    def __init__(self, task_dim, query_dim, modality_dim, model_dim,
                 hidden_features_size, in_edges_size, config, device,
                 num_layers=2, heads=2, use_reverse_edges=False,
                 ts_stat_dim=0, skip_query_model_edges=False,
                 pred_mode='mlp'):
        self.model = EncoderDecoderNet(
            task_dim=task_dim,
            query_dim=query_dim,
            modality_dim=modality_dim,
            model_dim=model_dim,
            hidden_features=hidden_features_size,
            in_edges=in_edges_size,
            num_layers=num_layers,
            heads=heads,
            use_reverse_edges=use_reverse_edges,
            ts_stat_dim=ts_stat_dim,
            skip_query_model_edges=skip_query_model_edges,
            pred_mode=pred_mode,
        ).to(device)
        self.config = config
        self.optimizer = AdamW(
            self.model.parameters(),
            lr=self.config['learning_rate'],
            weight_decay=self.config['weight_decay'],
        )
        loss_type = config.get('loss_type', 'bce')
        self.loss_type = loss_type
        if loss_type == 'kl':
            self.criterion = nn.KLDivLoss(reduction='batchmean')
        else:
            self.criterion = nn.BCEWithLogitsLoss()

    def _compute_loss(self, logits, labels, candidate_num):
        """Compute loss: BCE or KL depending on config."""
        if self.loss_type == 'kl':
            logits_2d = logits.reshape(-1, candidate_num)
            labels_2d = labels.reshape(-1, candidate_num)
            log_probs = torch.nn.functional.log_softmax(logits_2d, dim=1)
            return self.criterion(log_probs, labels_2d)
        else:
            return self.criterion(logits, labels)

    def _forward(self, data, query_can_see, pred_mask):
        """Shared forward call for 4-partite graph."""
        return self.model(
            task_features=data.task_features,
            query_features=data.query_features,
            modality_features=data.modality_features,
            model_features=data.model_features,
            tq_edge_index=data.tq_edge_index,
            tq_edge_weight=data.tq_edge_weight,
            ml_edge_index=data.ml_edge_index,
            ml_edge_weight=data.ml_edge_weight,
            qm_edge_index=data.qm_edge_index,
            qm_edge_weight=data.qm_edge_weight,
            ql_edge_index=data.ql_edge_index,
            ql_edge_weight=data.ql_edge_weight,
            query_can_see=query_can_see,
            pred_mask=pred_mask,
            candidate_decomp=data.candidate_decomp,
            num_candidates=data.num_candidates,
            qq_edge_index=getattr(data, 'qq_edge_index', None),
            ts_stat_features=getattr(data, 'ts_stat_features', None),
        )

    def train_validate(self, data, data_validate, data_for_test):
        self.save_path = self.config['model_path']
        self.train_mask = data.train_mask.clone().bool()
        self.valide_mask = data.valide_mask.clone().bool()
        self.test_mask = data.test_mask.clone().bool()
        self.query_train_mask = data.query_train_mask.clone().bool()
        self.query_val_mask = data.query_val_mask.clone().bool()

        candidate_num = self.config['candidate_num']
        best_reward = -float('inf')
        best_test_at_best_val = -float('inf')
        best_test = -float('inf')
        best_epoch = 0

        for epoch in range(self.config['train_epoch']):
            # ── Train ────────────────────────────────────────────────
            self.model.train()
            mask_train = data.edge_mask.clone().bool()
            query_can_see = self.query_train_mask

            self.optimizer.zero_grad()
            logits_train = self._forward(data, query_can_see, mask_train)
            loss_mean = self._compute_loss(logits_train, data.label[mask_train], candidate_num)
            loss_mean.backward()
            self.optimizer.step()

            # ── Validate ─────────────────────────────────────────────
            self.model.eval()
            mask_validate = data_validate.edge_mask.clone().bool()
            query_can_see = self.query_train_mask

            with torch.no_grad():
                logits_val = self._forward(data_validate, query_can_see, mask_validate)
                logits_val_2d = logits_val.reshape(-1, candidate_num)
                observe_idx = torch.argmax(logits_val_2d, 1)
                value_validate = data_validate.edge_attr[mask_validate].reshape(-1, candidate_num)
                label_idx = torch.argmax(value_validate, 1)

                row_indices = torch.arange(len(value_validate))
                val_reward = value_validate[row_indices, observe_idx].mean().item()
                val_reward_golden = value_validate[row_indices, label_idx].mean().item()
                regret = val_reward_golden - val_reward

                correct = (observe_idx == label_idx).sum().item()
                validate_accuracy = correct / label_idx.size(0)

                loss_validate = self._compute_loss(
                    logits_val, data_validate.label[mask_validate], candidate_num)

                test_result, test_loss = self.test(data_for_test, self.config['model_path'])
                test_val = test_result.item() if torch.is_tensor(test_result) else test_result
                if test_val > best_test:
                    best_test = test_val
                    best_test_epoch = epoch + 1
                    # Save best-test model separately
                    best_test_path = self.save_path.replace('.pth', '_best_test.pth')
                    torch.save(self.model.state_dict(), best_test_path)

                if val_reward > best_reward:
                    best_reward = val_reward
                    best_test_at_best_val = test_val
                    best_epoch = epoch + 1
                    torch.save(self.model.state_dict(), self.save_path)

                if (epoch + 1) % 10 == 0 or epoch == 0:
                    print(f"Epoch {epoch+1:4d} | "
                          f"train_loss: {loss_mean:.4f} | "
                          f"val_loss: {loss_validate:.4f} | "
                          f"val_acc: {validate_accuracy:.4f} | "
                          f"val_reward: {val_reward:.4f} | "
                          f"golden: {val_reward_golden:.4f} | "
                          f"regret: {regret:.4f} | "
                          f"test_score: {test_result:.4f} | "
                          f"best_test: {best_test_at_best_val:.4f}")

        print(f"\nBest val_reward: {best_reward:.4f} @ epoch {best_epoch} | "
              f"test@best_val: {best_test_at_best_val:.4f} | "
              f"best_test: {best_test:.4f} @ epoch {best_test_epoch} | "
              f"golden: {val_reward_golden:.4f}")

        return {
            'best_val_reward': best_reward,
            'best_val_epoch': best_epoch,
            'test_at_best_val': best_test_at_best_val,
            'best_test': best_test,
            'best_test_epoch': best_test_epoch,
        }

    def test(self, data, model_path):
        self.model.eval()
        candidate_num = self.config['candidate_num']
        mask = data.edge_mask.clone().bool()
        query_can_see = torch.logical_or(self.query_val_mask, self.query_train_mask)

        with torch.no_grad():
            logits = self._forward(data, query_can_see, mask)

        logits_2d = logits.reshape(-1, candidate_num)
        loss_test = self._compute_loss(logits, data.label[mask], candidate_num)

        max_idx = torch.argmax(logits_2d, 1)
        value_test = data.edge_attr[mask].reshape(-1, candidate_num)
        row_indices = torch.arange(len(value_test))

        result = value_test[row_indices, max_idx].mean()
        return result, loss_test


# ── Merged 3-partite model (task, query, candidate) ─────────────────────────
# Ablation: merge modality+model into single candidate nodes

MERGED_NODE_TYPES = ['task', 'query', 'candidate']
MERGED_EDGE_TYPES = [
    ('task',      'to',         'query'),
    ('query',     'to_cand',    'candidate'),
    ('query',     'similar_to', 'query'),
    ('query',     'belongs_to', 'task'),
    ('candidate', 'chosen_by',  'query'),
]
MERGED_METADATA = (MERGED_NODE_TYPES, MERGED_EDGE_TYPES)


class MergedFeatureAlign(nn.Module):
    """Project task, query, candidate features into a common space."""

    def __init__(self, task_dim, query_dim, candidate_dim, common_dim,
                 ts_stat_dim=0):
        super().__init__()
        self.ts_stat_dim = ts_stat_dim
        self.task_transform = nn.Linear(task_dim, common_dim * 2)
        self.candidate_transform = nn.Linear(candidate_dim, common_dim * 2)
        if ts_stat_dim > 0:
            self.ts_projection = nn.Sequential(
                nn.Linear(ts_stat_dim, query_dim // 2),
                nn.ReLU(),
                nn.Linear(query_dim // 2, query_dim),
            )
            self.query_transform = nn.Linear(query_dim * 2, common_dim * 2)
        else:
            self.query_transform = nn.Linear(query_dim, common_dim * 2)

    def forward(self, task_features, query_features, candidate_features,
                ts_stat_features=None):
        if self.ts_stat_dim > 0 and ts_stat_features is not None:
            ts_projected = self.ts_projection(ts_stat_features)
            query_input = torch.cat([query_features, ts_projected], dim=-1)
        else:
            query_input = query_features
        return {
            'task': self.task_transform(task_features),
            'query': self.query_transform(query_input),
            'candidate': self.candidate_transform(candidate_features),
        }


class MergedEncoderDecoderNet(nn.Module):
    """HGT encoder-decoder for 3-partite graph (task, query, candidate).

    Ablation: modality and model merged into single candidate nodes.
    Prediction: MLP(h_q ⊙ h_c)
    """

    def __init__(self, task_dim, query_dim, candidate_dim,
                 hidden_features, num_layers=2, heads=2,
                 use_reverse_edges=False, ts_stat_dim=0):
        super().__init__()
        self.num_layers = num_layers
        self.hidden_dim = hidden_features * 2
        self.use_reverse_edges = use_reverse_edges
        self.model_align = MergedFeatureAlign(
            task_dim, query_dim, candidate_dim, hidden_features,
            ts_stat_dim=ts_stat_dim,
        )
        self.convs = nn.ModuleList([
            HGTConv(
                in_channels=self.hidden_dim,
                out_channels=self.hidden_dim,
                metadata=MERGED_METADATA,
                heads=heads,
            )
            for _ in range(num_layers)
        ])
        self.pred_mlp = nn.Sequential(
            nn.Linear(self.hidden_dim, hidden_features),
            nn.ReLU(),
            nn.Linear(hidden_features, 1),
        )

    def forward(self, task_features, query_features, candidate_features,
                tq_edge_index, qc_edge_index,
                query_can_see, pred_mask, num_candidates,
                qq_edge_index=None, ts_stat_features=None):
        num_task = task_features.shape[0]
        num_query = query_features.shape[0]
        num_cand = candidate_features.shape[0]

        x_dict = self.model_align(task_features, query_features,
                                  candidate_features,
                                  ts_stat_features=ts_stat_features)

        # Build edge_index_dict (local indices)
        tq_local = torch.stack([tq_edge_index[0],
                                tq_edge_index[1] - num_task])

        # Query → Candidate (visible for train queries only)
        qc_vis = query_can_see.repeat_interleave(num_cand)
        qc_vis_edges = qc_edge_index[:, qc_vis]
        qc_local = torch.stack([qc_vis_edges[0] - num_task,
                                qc_vis_edges[1] - num_task - num_query])

        edge_dict = {
            ('task',  'to',      'query'):     tq_local,
            ('query', 'to_cand', 'candidate'): qc_local,
        }

        if self.use_reverse_edges:
            edge_dict[('query', 'belongs_to', 'task')] = torch.stack(
                [tq_local[1], tq_local[0]])
            edge_dict[('candidate', 'chosen_by', 'query')] = torch.stack(
                [qc_local[1], qc_local[0]])

        if qq_edge_index is not None:
            edge_dict[('query', 'similar_to', 'query')] = qq_edge_index

        # HGT message passing with residual
        for conv in self.convs:
            x_dict_new = conv(x_dict, edge_dict)
            x_dict = {
                key: x_dict[key] + x_dict_new[key]
                if key in x_dict_new and x_dict_new[key] is not None
                else x_dict[key]
                for key in x_dict
            }

        # Prediction: MLP(h_q ⊙ h_c)
        x = torch.cat([x_dict['task'], x_dict['query'],
                        x_dict['candidate']], dim=0)

        pred_indices = pred_mask.nonzero(as_tuple=True)[0]
        pred_q = pred_indices // num_candidates
        pred_c = pred_indices % num_candidates

        q_global = pred_q + num_task
        c_global = pred_c + num_task + num_query

        combined = x[q_global] * x[c_global]
        logits = self.pred_mlp(combined).squeeze(-1)
        return logits


class MergedFormData:
    """Build PyG Data object for the 3-partite merged graph."""

    def __init__(self, device):
        self.device = device

    def formulation(self, task_features, query_features, candidate_features,
                    task_type_indices, num_task, num_candidates,
                    effect_list, label,
                    edge_mask, train_mask, valide_mask, test_mask,
                    query_train_mask, query_val_mask, query_test_mask,
                    qq_edge_index=None, ts_stat_features=None):
        dev = self.device
        num_query = len(query_features)
        num_cand = len(candidate_features)

        task_feat = torch.tensor(task_features, dtype=torch.float).to(dev)
        query_feat = torch.tensor(query_features, dtype=torch.float).to(dev)
        cand_feat = torch.tensor(candidate_features, dtype=torch.float).to(dev)

        q_off = num_task
        c_off = num_task + num_query

        # Task → Query edges
        tq_src = torch.tensor(task_type_indices, dtype=torch.long)
        tq_dst = torch.arange(num_query, dtype=torch.long) + q_off
        tq_edge_index = torch.stack([tq_src, tq_dst], dim=0).to(dev)

        # Query → Candidate edges (Q × C, full bipartite)
        qc_src, qc_dst = [], []
        for q in range(num_query):
            for c in range(num_cand):
                qc_src.append(q + q_off)
                qc_dst.append(c + c_off)
        qc_edge_index = torch.tensor([qc_src, qc_dst], dtype=torch.long).to(dev)

        ts_stat_feat = (torch.tensor(ts_stat_features, dtype=torch.float).to(dev)
                        if ts_stat_features is not None else None)
        qq_ei = qq_edge_index.to(dev) if qq_edge_index is not None else None

        data = Data(
            task_features=task_feat,
            query_features=query_feat,
            candidate_features=cand_feat,
            ts_stat_features=ts_stat_feat,
            tq_edge_index=tq_edge_index,
            qc_edge_index=qc_edge_index,
            qq_edge_index=qq_ei,
            num_candidates=num_candidates,
            edge_attr=torch.tensor(effect_list, dtype=torch.float).reshape(-1, 1).to(dev),
            label=torch.tensor(label, dtype=torch.float).to(dev),
            edge_mask=edge_mask,
            train_mask=train_mask,
            valide_mask=valide_mask,
            test_mask=test_mask,
            query_train_mask=query_train_mask,
            query_val_mask=query_val_mask,
            query_test_mask=query_test_mask,
        )
        return data


class MergedGNNPrediction:
    """GNN training and prediction wrapper for merged 3-partite graph."""

    def __init__(self, task_dim, query_dim, candidate_dim,
                 hidden_features_size, config, device,
                 num_layers=2, heads=2, use_reverse_edges=False,
                 ts_stat_dim=0):
        self.model = MergedEncoderDecoderNet(
            task_dim=task_dim,
            query_dim=query_dim,
            candidate_dim=candidate_dim,
            hidden_features=hidden_features_size,
            num_layers=num_layers,
            heads=heads,
            use_reverse_edges=use_reverse_edges,
            ts_stat_dim=ts_stat_dim,
        ).to(device)
        self.config = config
        self.optimizer = AdamW(
            self.model.parameters(),
            lr=self.config['learning_rate'],
            weight_decay=self.config['weight_decay'],
        )
        loss_type = config.get('loss_type', 'bce')
        self.loss_type = loss_type
        if loss_type == 'kl':
            self.criterion = nn.KLDivLoss(reduction='batchmean')
        else:
            self.criterion = nn.BCEWithLogitsLoss()

    def _compute_loss(self, logits, labels, candidate_num):
        if self.loss_type == 'kl':
            logits_2d = logits.reshape(-1, candidate_num)
            labels_2d = labels.reshape(-1, candidate_num)
            log_probs = torch.nn.functional.log_softmax(logits_2d, dim=1)
            return self.criterion(log_probs, labels_2d)
        else:
            return self.criterion(logits, labels)

    def _forward(self, data, query_can_see, pred_mask):
        return self.model(
            task_features=data.task_features,
            query_features=data.query_features,
            candidate_features=data.candidate_features,
            tq_edge_index=data.tq_edge_index,
            qc_edge_index=data.qc_edge_index,
            query_can_see=query_can_see,
            pred_mask=pred_mask,
            num_candidates=data.num_candidates,
            qq_edge_index=getattr(data, 'qq_edge_index', None),
            ts_stat_features=getattr(data, 'ts_stat_features', None),
        )

    def train_validate(self, data, data_validate, data_for_test):
        self.save_path = self.config['model_path']
        self.train_mask = data.train_mask.clone().bool()
        self.valide_mask = data.valide_mask.clone().bool()
        self.test_mask = data.test_mask.clone().bool()
        self.query_train_mask = data.query_train_mask.clone().bool()
        self.query_val_mask = data.query_val_mask.clone().bool()

        candidate_num = self.config['candidate_num']
        best_reward = -float('inf')
        best_test_at_best_val = -float('inf')
        best_test = -float('inf')
        best_epoch = 0

        for epoch in range(self.config['train_epoch']):
            self.model.train()
            mask_train = data.edge_mask.clone().bool()
            query_can_see = self.query_train_mask

            self.optimizer.zero_grad()
            logits_train = self._forward(data, query_can_see, mask_train)
            loss_mean = self._compute_loss(logits_train, data.label[mask_train], candidate_num)
            loss_mean.backward()
            self.optimizer.step()

            self.model.eval()
            mask_validate = data_validate.edge_mask.clone().bool()
            query_can_see = self.query_train_mask

            with torch.no_grad():
                logits_val = self._forward(data_validate, query_can_see, mask_validate)
                logits_val_2d = logits_val.reshape(-1, candidate_num)
                observe_idx = torch.argmax(logits_val_2d, 1)
                value_validate = data_validate.edge_attr[mask_validate].reshape(-1, candidate_num)
                label_idx = torch.argmax(value_validate, 1)

                row_indices = torch.arange(len(value_validate))
                val_reward = value_validate[row_indices, observe_idx].mean().item()
                val_reward_golden = value_validate[row_indices, label_idx].mean().item()
                regret = val_reward_golden - val_reward

                correct = (observe_idx == label_idx).sum().item()
                validate_accuracy = correct / label_idx.size(0)

                loss_validate = self._compute_loss(
                    logits_val, data_validate.label[mask_validate], candidate_num)

                test_result, test_loss = self.test(data_for_test, self.config['model_path'])
                test_val = test_result.item() if torch.is_tensor(test_result) else test_result
                if test_val > best_test:
                    best_test = test_val
                    best_test_epoch = epoch + 1
                    best_test_path = self.save_path.replace('.pth', '_best_test.pth')
                    torch.save(self.model.state_dict(), best_test_path)

                if val_reward > best_reward:
                    best_reward = val_reward
                    best_test_at_best_val = test_val
                    best_epoch = epoch + 1
                    torch.save(self.model.state_dict(), self.save_path)

                if (epoch + 1) % 10 == 0 or epoch == 0:
                    print(f"Epoch {epoch+1:4d} | "
                          f"train_loss: {loss_mean:.4f} | "
                          f"val_loss: {loss_validate:.4f} | "
                          f"val_acc: {validate_accuracy:.4f} | "
                          f"val_reward: {val_reward:.4f} | "
                          f"golden: {val_reward_golden:.4f} | "
                          f"regret: {regret:.4f} | "
                          f"test_score: {test_result:.4f} | "
                          f"best_test: {best_test_at_best_val:.4f}")

        print(f"\nBest val_reward: {best_reward:.4f} @ epoch {best_epoch} | "
              f"test@best_val: {best_test_at_best_val:.4f} | "
              f"best_test: {best_test:.4f} @ epoch {best_test_epoch} | "
              f"golden: {val_reward_golden:.4f}")

        return {
            'best_val_reward': best_reward,
            'best_val_epoch': best_epoch,
            'test_at_best_val': best_test_at_best_val,
            'best_test': best_test,
            'best_test_epoch': best_test_epoch,
        }

    def test(self, data, model_path):
        self.model.eval()
        candidate_num = self.config['candidate_num']
        mask = data.edge_mask.clone().bool()
        query_can_see = torch.logical_or(self.query_val_mask, self.query_train_mask)

        with torch.no_grad():
            logits = self._forward(data, query_can_see, mask)

        logits_2d = logits.reshape(-1, candidate_num)
        loss_test = self._compute_loss(logits, data.label[mask], candidate_num)

        max_idx = torch.argmax(logits_2d, 1)
        value_test = data.edge_attr[mask].reshape(-1, candidate_num)
        row_indices = torch.arange(len(value_test))

        result = value_test[row_indices, max_idx].mean()
        return result, loss_test

"""
BERT-based Track Sorting Model (Track-level Sequence Generation)
将无序的hits重排为：噪声组 + [SEP] + Track1 + [SEP] + Track2 + ...
使用BERT Encoder + Transformer Decoder，自回归预测指针索引。

混合训练版本：支持多数据源 + 不同轨道数联合训练，推理时支持已知/未知轨道数。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import BertModel, BertConfig, get_linear_schedule_with_warmup
import numpy as np
import random
import os
import glob
import math
import json
import shutil
from pathlib import Path
from tqdm import tqdm
import matplotlib.pyplot as plt
from typing import List, Dict, Tuple, Optional, Union

# ==================== 配置参数 ====================
class Config:
    # 模型
    BERT_MODEL_NAME = "bert-base-uncased"
    HIDDEN_SIZE = 768
    FEATURE_DIM = 8               # 每个hit的特征维度（不含标签列）
    TOTAL_DIM = 9                 # 输出时包含标签列
    PAD_TOKEN_ID = -100
    SEP_TOKEN_ID = -1             # 在目标序列中表示分隔符
    DECODER_LAYERS = 6
    DECODER_HEADS = 8
    DROPOUT = 0.1

    # ---- 混合训练数据源 ----
    # 每项为 (glob_pattern, num_tracks)
    DATA_SOURCES = [
        ("./batch_processing_results/single_pi+_*_0/", 1),
        ("./batch_scanformat/multi_*_0/", 2),
        ("./batch_processing_results/pipiJpsi_*_0/", 4),
        ("./batch_scanformat_lowpt/single_sim_*_0/", 1),
    ]

    # 单数据源兼容字段（main_generalize / --test 模式使用）
    DATA_DIR = "./batch_scanformat_lowpt/single_sim_*_0/"
    NUM_TRACKS = 1

    # 推理时自由模式最多允许多少个 SEP（上限，防止无限循环）
    MAX_FREE_SEPS = 8

    # 训练
    EPOCHS = 50
    BATCH_SIZE = 30                # 每GPU batch size
    LEARNING_RATE = 5e-5
    WARMUP_STEPS = 1000
    MAX_GRAD_NORM = 1.0
    LABEL_SMOOTHING = 0.0

    # 数据
    MAX_HITS = 500
    MAX_TGT_LEN = 500
    SEPARATOR_VALUES = [999.0] * TOTAL_DIM
    NOISE_LABEL = 0

    # 多GPU
    MULTI_GPU = False
    GPU_IDS = [0, 1, 2]

    # 路径
    SAVE_DIR = "./track_sorting_model"

    # 随机种子
    SEED = 23

    # GPU 设备
    GPU_ID = 2

config = Config()

# ==================== 工具函数 ====================
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def is_separator(vector):
    """判断一个9维向量是否为分隔符"""
    if len(vector) != config.TOTAL_DIM:
        return False
    return all(abs(v - 999.0) < 1e-6 for v in vector)

def read_hit_file(file_path) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    读取文件，返回 (完整数据[n,9], 特征数组[n,8], 标签数组[n])
    """
    data = []
    with open(file_path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            values = [float(x) for x in line.split(',')]
            if len(values) == config.TOTAL_DIM:
                data.append(values)

    if not data:
        return np.zeros((0, config.TOTAL_DIM)), np.zeros((0, config.FEATURE_DIM)), np.zeros((0,))

    data = np.array(data)
    labels = data[:, 0].astype(int)
    features = data[:, 1:]  # shape (n, 8)

    return data, features, labels

def match_hit(feature, candidate_features):
    """在候选特征集中查找与feature完全相等的行索引，找不到返回-1"""
    diff = np.abs(candidate_features - feature)
    matches = np.all(diff < 1e-6, axis=1)
    idx = np.where(matches)[0]
    return idx[0] if len(idx) > 0 else -1

def build_full_target(n_hits, num_tracks, q_labels):
    """
    【修复版】按你的逻辑构建目标序列：
    输入：hits已按phi扇形顺序排列
    输出：噪声组(phi序) + [SEP] + Track1(phi序) + [SEP] + Track2(phi序) + ...
    完全基于标签自动构建，不依赖answer文件顺序
    返回：target_indices (list of int)，SEP 用 n_hits 表示。
    """
    noise_indices = []
    track_hit_indices = {}

    for idx in range(n_hits):
        label = q_labels[idx]
        if label == config.NOISE_LABEL:
            noise_indices.append(idx)
        elif label > 0:
            if label not in track_hit_indices:
                track_hit_indices[label] = []
            track_hit_indices[label].append(idx)

    sorted_track_labels = sorted(track_hit_indices.keys())
    sorted_track_labels = sorted_track_labels[:num_tracks]
    while len(sorted_track_labels) < num_tracks:
        sorted_track_labels.append(-1)

    target = []
    target.extend(noise_indices)
    for track_label in sorted_track_labels:
        target.append(n_hits)  # SEP
        if track_label != -1:
            target.extend(track_hit_indices[track_label])

    assert len(target) == n_hits + num_tracks, \
        f"Length mismatch: {len(target)} vs {n_hits + num_tracks}"
    assert set(x for x in target if x != n_hits) == set(range(n_hits)), \
        "Missing some hit indices"
    return target

# ==================== 数据集 ====================
class TrackSortingDataset(Dataset):
    """每个样本为一个事件：输入无序hits，输出重排索引序列"""

    def __init__(self, question_file, answer_file=None, num_tracks=None):
        folder_prefix = question_file.parent.name
        self.q_file = f"{folder_prefix}/{question_file.name}"
        self.a_file = f"{folder_prefix}/{answer_file.name}" if answer_file else None
        # 每样本自己的 num_tracks，不依赖全局 config
        self.num_tracks = num_tracks if num_tracks is not None else config.NUM_TRACKS

        q_data, q_features, q_labels = read_hit_file(question_file)

        self.q_data = q_data
        self.q_features = q_features
        self.q_labels = q_labels

        original_len = len(q_features)
        if original_len > config.MAX_HITS:
            print(f"警告: {question_file.name} 包含 {original_len} hits，截断至 {config.MAX_HITS}")
            self.q_data = self.q_data[:config.MAX_HITS]
            self.q_features = self.q_features[:config.MAX_HITS]
            self.q_labels = self.q_labels[:config.MAX_HITS]

        self.num_hits = len(self.q_features)

        self.target_indices = build_full_target(
            self.num_hits, self.num_tracks, self.q_labels
        )

        valid_target = []
        for idx in self.target_indices:
            if idx == self.num_hits:
                valid_target.append(idx)
            elif 0 <= idx < self.num_hits:
                valid_target.append(idx)
        num_filtered = len(self.target_indices) - len(valid_target)
        if num_filtered > 0:
            print(f"警告: {question_file.name} 中有 {num_filtered} 个目标索引无效，已过滤掉")
        self.target_indices = valid_target

        if len(self.target_indices) > config.MAX_TGT_LEN:
            print(f"警告: 目标序列过长 {len(self.target_indices)}，截断至 {config.MAX_TGT_LEN}")
            self.target_indices = self.target_indices[:config.MAX_TGT_LEN]

        self.stats = {
            'file': question_file.name,
            'num_hits': self.num_hits,
            'target_len': len(self.target_indices),
            'num_sep': sum(1 for idx in self.target_indices if idx == self.num_hits),
            'num_tracks': self.num_tracks,
        }

    def __len__(self):
        return 1

    def __getitem__(self, idx):
        features = torch.tensor(self.q_features, dtype=torch.float32)
        target = torch.tensor(self.target_indices, dtype=torch.long)
        q_labels = torch.tensor(self.q_labels, dtype=torch.long)
        q_data = torch.tensor(self.q_data, dtype=torch.float32)

        return {
            'features': features,          # (n, 8)
            'target': target,              # (tgt_len,)
            'num_hits': self.num_hits,
            'num_tracks': self.num_tracks, # int，本样本的轨道数
            'q_labels': q_labels,          # (n,)
            'q_data': q_data,              # (n, 9)
            'file_name': self.q_file
        }

def collate_fn(batch):
    """批处理：对特征进行padding，对目标进行padding并创建mask"""
    max_hits = max(item['features'].size(0) for item in batch)
    max_tgt_len = max(item['target'].size(0) for item in batch)
    batch_size = len(batch)

    padded_features = torch.zeros(batch_size, max_hits, config.FEATURE_DIM, dtype=torch.float32)
    padded_target = torch.full((batch_size, max_tgt_len), config.PAD_TOKEN_ID, dtype=torch.long)
    src_key_padding_mask = torch.ones(batch_size, max_hits, dtype=torch.bool)
    tgt_key_padding_mask = torch.ones(batch_size, max_tgt_len, dtype=torch.bool)

    padded_q_labels = torch.zeros(batch_size, max_hits, dtype=torch.long)
    padded_q_data = torch.zeros(batch_size, max_hits, config.TOTAL_DIM, dtype=torch.float32)

    num_hits_list = []
    num_tracks_list = []
    file_names = []

    for i, item in enumerate(batch):
        n_hits = item['features'].size(0)
        tgt_len = item['target'].size(0)

        padded_features[i, :n_hits] = item['features']
        src_key_padding_mask[i, :n_hits] = False

        padded_target[i, :tgt_len] = item['target']
        tgt_key_padding_mask[i, :tgt_len] = False

        padded_q_labels[i, :n_hits] = item['q_labels']
        padded_q_data[i, :n_hits] = item['q_data']

        num_hits_list.append(n_hits)
        num_tracks_list.append(item['num_tracks'])
        file_names.append(item['file_name'])

    return {
        'features': padded_features,
        'target': padded_target,
        'src_key_padding_mask': src_key_padding_mask,
        'tgt_key_padding_mask': tgt_key_padding_mask,
        'num_hits': torch.tensor(num_hits_list, dtype=torch.long),
        'num_tracks': torch.tensor(num_tracks_list, dtype=torch.long),  # (B,) 每样本轨道数
        'q_labels': padded_q_labels,
        'q_data': padded_q_data,
        'file_names': file_names
    }

# ==================== 模型定义 ====================
class PointerDecoder(nn.Module):
    """自回归解码器，每一步输出对encoder输出的注意力权重作为指针分布"""

    def __init__(self, d_model, nhead, num_layers, dropout=0.1):
        super().__init__()
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=4*d_model,
            dropout=dropout, activation='gelu', batch_first=True
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)
        self.d_model = d_model

        self.ptr_proj = nn.Linear(d_model, d_model, bias=False)
        self.sep_key = nn.Parameter(torch.randn(d_model) * 0.02)

    def forward(self, tgt_emb, memory, tgt_mask=None, tgt_key_padding_mask=None, memory_key_padding_mask=None):
        """
        Returns:
            ptr_logits: (B, tgt_len, src_len+1) 指针分布（+1为分隔符）
        """
        decoded = self.decoder(
            tgt=tgt_emb,
            memory=memory,
            tgt_mask=tgt_mask,
            tgt_key_padding_mask=tgt_key_padding_mask,
            memory_key_padding_mask=memory_key_padding_mask
        )  # (B, tgt_len, hidden_size)

        query = self.ptr_proj(decoded)
        attn_scores = torch.matmul(query, memory.transpose(1, 2))
        attn_scores = attn_scores / math.sqrt(self.d_model)

        if memory_key_padding_mask is not None:
            attn_scores = attn_scores.masked_fill(
                memory_key_padding_mask.unsqueeze(1), float('-inf')
            )

        batch_size, tgt_len, _ = attn_scores.shape
        sep_scores = torch.matmul(query, self.sep_key.unsqueeze(-1)) / math.sqrt(self.d_model)
        ptr_logits = torch.cat([attn_scores, sep_scores], dim=-1)  # (B, tgt_len, src_len+1)

        return ptr_logits

class TrackSortingModel(nn.Module):
    """BERT Encoder + Pointer Decoder"""

    def __init__(self, config):
        super().__init__()
        bert_config = BertConfig.from_pretrained(config.BERT_MODEL_NAME)
        self.bert = BertModel.from_pretrained(config.BERT_MODEL_NAME, config=bert_config)

        self.feat_proj = nn.Linear(config.FEATURE_DIM, bert_config.hidden_size)
        self.feat_norm = nn.LayerNorm(bert_config.hidden_size)

        self.pos_embedding = nn.Embedding(config.MAX_HITS + 2, bert_config.hidden_size)

        self.decoder = PointerDecoder(
            d_model=bert_config.hidden_size,
            nhead=config.DECODER_HEADS,
            num_layers=config.DECODER_LAYERS,
            dropout=config.DROPOUT
        )

        # 索引范围：0 ~ MAX_HITS-1 (hit索引), MAX_HITS (分隔符), MAX_HITS+1 (起始符)
        self.tgt_embedding = nn.Embedding(config.MAX_HITS + 2, bert_config.hidden_size)
        self.start_token_id = config.MAX_HITS + 1
        self.sep_token_id = config.MAX_HITS

        self.hidden_size = bert_config.hidden_size
        self.max_hits = config.MAX_HITS

        self._init_weights()

    def _init_weights(self):
        nn.init.xavier_uniform_(self.feat_proj.weight)
        nn.init.zeros_(self.feat_proj.bias)
        nn.init.normal_(self.pos_embedding.weight, std=0.02)
        nn.init.normal_(self.tgt_embedding.weight, std=0.02)

    def encode(self, features, src_key_padding_mask):
        batch_size, max_hits, _ = features.shape

        feat_emb = self.feat_proj(features)
        feat_emb = self.feat_norm(feat_emb)

        positions = torch.arange(max_hits, device=features.device).unsqueeze(0).expand(batch_size, -1)
        positions = torch.clamp(positions, max=self.max_hits)
        pos_emb = self.pos_embedding(positions)

        inputs_embeds = feat_emb + pos_emb

        outputs = self.bert(
            inputs_embeds=inputs_embeds,
            attention_mask=~src_key_padding_mask,
            return_dict=True
        )
        return outputs.last_hidden_state

    def forward(self, features, target, src_key_padding_mask, tgt_key_padding_mask):
        target = target.clone()
        memory = self.encode(features, src_key_padding_mask)
        batch_size, tgt_len = target.shape
        device = features.device

        tgt_input = target[:, :-1].clone()

        pad_mask = (tgt_input == config.PAD_TOKEN_ID)
        tgt_input[pad_mask] = 0

        src_lens = (~src_key_padding_mask).sum(dim=1, keepdim=True)
        sep_mask = (tgt_input == src_lens)
        tgt_input[sep_mask] = self.sep_token_id

        tgt_input = torch.clamp(tgt_input, min=0, max=self.max_hits + 1)

        start_tokens = torch.full((batch_size, 1), self.start_token_id, device=device, dtype=torch.long)
        tgt_input = torch.cat([start_tokens, tgt_input], dim=1)

        tgt_emb = self.tgt_embedding(tgt_input)

        tgt_mask = torch.triu(torch.ones(tgt_len, tgt_len, device=device), diagonal=1).bool()

        ptr_logits = self.decoder(
            tgt_emb=tgt_emb,
            memory=memory,
            tgt_mask=tgt_mask,
            tgt_key_padding_mask=tgt_key_padding_mask,
            memory_key_padding_mask=src_key_padding_mask
        )

        return ptr_logits

    @torch.no_grad()
    def generate(self, features, src_key_padding_mask,
                 num_tracks: Union[int, List, None] = None):
        """
        批量并行自回归解码。

        num_tracks 参数控制推理时的 SEP 行为：
          - int  : 所有样本使用相同的固定轨道数
          - list : 每样本独立指定（list[int | None]），None 表示该样本使用自由模式
          - None : 所有样本使用自由模式——模型自主决定插入多少个 SEP

        自由模式 (free mode)：
          不限制 SEP 数量，当所有 hit 均被选择后停止解码，
          输出序列中的 SEP 数量即为预测的轨道数。
        """
        MAX_FREE_SEPS = config.MAX_FREE_SEPS
        self.eval()
        device = features.device

        memory = self.encode(features, src_key_padding_mask)
        batch_size = memory.shape[0]
        src_lens = (~src_key_padding_mask).sum(dim=1).long()
        max_src_len = int(src_lens.max().item())

        # 标准化为每样本 list
        if num_tracks is None:
            nt_list: List[Optional[int]] = [None] * batch_size
        elif isinstance(num_tracks, int):
            nt_list = [num_tracks] * batch_size
        else:
            nt_list = list(num_tracks)
            assert len(nt_list) == batch_size, "num_tracks list length must match batch size"

        free_mask = torch.tensor(
            [nt is None for nt in nt_list], dtype=torch.bool, device=device
        )
        nt_tensor = torch.tensor(
            [nt if nt is not None else MAX_FREE_SEPS for nt in nt_list],
            dtype=torch.long, device=device
        )

        max_steps = max_src_len + int(nt_tensor.max().item())

        generated_ids = torch.full(
            (batch_size, 1), self.start_token_id, device=device, dtype=torch.long
        )
        selected_mask = torch.zeros(batch_size, max_src_len, dtype=torch.bool, device=device)
        sep_count = torch.zeros(batch_size, dtype=torch.long, device=device)
        last_was_sep = torch.zeros(batch_size, dtype=torch.bool, device=device)
        steps_taken = torch.zeros(batch_size, dtype=torch.long, device=device)

        range_idx = torch.arange(max_src_len, device=device).unsqueeze(0)
        padding_hit_mask = range_idx >= src_lens.unsqueeze(1)

        step_outputs: List[Tuple[torch.Tensor, torch.Tensor]] = []

        for _ in range(max_steps):
            # fixed mode: 生成 src_lens + nt 个 token 后停止
            # free mode : 所有 hit 被选完后停止
            fixed_done = ~free_mask & (steps_taken >= src_lens + nt_tensor)
            free_done  = free_mask  & (selected_mask.sum(dim=1) >= src_lens)
            active = ~fixed_done & ~free_done

            if not active.any():
                break

            seq_len = generated_ids.shape[1]
            current_emb = self.tgt_embedding(generated_ids)
            tgt_mask = torch.triu(torch.ones(seq_len, seq_len, device=device), diagonal=1).bool()

            ptr_logits = self.decoder(
                tgt_emb=current_emb,
                memory=memory,
                tgt_mask=tgt_mask,
                memory_key_padding_mask=src_key_padding_mask
            )
            logits = ptr_logits[:, -1, :].clone()
            sep_idx = logits.shape[1] - 1

            # ---- 约束 ----
            logits[:, :max_src_len].masked_fill_(selected_mask, -float('inf'))
            logits[:, :max_src_len].masked_fill_(padding_hit_mask, -float('inf'))
            # 禁止连续 SEP（对所有模式）
            logits[last_was_sep, sep_idx] = -float('inf')
            # fixed mode：SEP 数量已达上限时禁止再选 SEP
            logits[~free_mask & (sep_count >= nt_tensor), sep_idx] = -float('inf')

            next_tokens = torch.argmax(logits, dim=1)

            # 兜底：极少数情况下所有 logit 都是 -inf
            all_inf = logits.max(dim=1).values.isinf() & active
            if all_inf.any():
                for b in all_inf.nonzero(as_tuple=True)[0]:
                    remaining = (~selected_mask[b] & ~padding_hit_mask[b]).nonzero(as_tuple=True)[0]
                    if len(remaining) > 0:
                        next_tokens[b] = remaining[0]
                    elif free_mask[b] or sep_count[b] < nt_tensor[b]:
                        next_tokens[b] = sep_idx

            is_sep = (next_tokens == sep_idx)
            is_hit = ~is_sep

            update_hit = is_hit & active
            if update_hit.any():
                b_idx = update_hit.nonzero(as_tuple=True)[0]
                selected_mask[b_idx, next_tokens[b_idx].clamp(0, max_src_len - 1)] = True

            sep_count = sep_count + (is_sep & active).long()
            last_was_sep = is_sep & active

            emb_token = torch.where(
                is_sep, torch.full_like(next_tokens, self.sep_token_id),
                next_tokens.clamp(0, max_src_len - 1)
            )
            emb_token = torch.where(active, emb_token, torch.zeros_like(emb_token))
            generated_ids = torch.cat([generated_ids, emb_token.unsqueeze(1)], dim=1)

            ext_token = torch.where(is_sep, src_lens, next_tokens)
            step_outputs.append((ext_token.cpu(), active.cpu()))

            steps_taken = steps_taken + active.long()

        # 重建每个样本的输出序列
        all_outputs = []
        for i in range(batch_size):
            n_hits_i = src_lens[i].item()
            nt_i = nt_list[i]

            seq = []
            for ext_token, active_mask in step_outputs:
                if not active_mask[i]:
                    break
                seq.append(ext_token[i].item())

            if nt_i is not None:
                # fixed mode：强制修正长度和 SEP 数量
                expected_len = n_hits_i + nt_i
                needed_sep = nt_i - sum(1 for x in seq if x == n_hits_i)
                if needed_sep > 0:
                    seq = seq[:expected_len - needed_sep] + [n_hits_i] * needed_sep
                if len(seq) > expected_len:
                    seq = seq[:expected_len]
            # free mode：直接使用模型输出

            all_outputs.append(seq)

        return all_outputs

# ==================== 训练器 ====================
class Trainer:
    def __init__(self, model, train_loader, val_loader=None):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader

        self.device = torch.device(f"cuda:{config.GPU_ID}" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)

        if config.MULTI_GPU and torch.cuda.is_available() and torch.cuda.device_count() > 1:
            print(f"使用 {torch.cuda.device_count()} GPUs: {config.GPU_IDS}")
            self.model = nn.DataParallel(self.model, device_ids=config.GPU_IDS)

        no_decay = ['bias', 'LayerNorm.weight']
        optimizer_grouped_parameters = [
            {'params': [p for n, p in self.model.named_parameters() if not any(nd in n for nd in no_decay)],
             'weight_decay': 0.01},
            {'params': [p for n, p in self.model.named_parameters() if any(nd in n for nd in no_decay)],
             'weight_decay': 0.0}
        ]
        self.optimizer = torch.optim.AdamW(optimizer_grouped_parameters, lr=config.LEARNING_RATE)

        total_steps = len(train_loader) * config.EPOCHS
        self.scheduler = get_linear_schedule_with_warmup(
            self.optimizer, num_warmup_steps=config.WARMUP_STEPS, num_training_steps=total_steps
        )

        self.criterion = nn.CrossEntropyLoss(ignore_index=config.PAD_TOKEN_ID, reduction='none')
        self.sep_loss_weight = 30.0

        self.train_losses = []
        self.val_losses = []
        self.best_val_loss = float('inf')

    def _compute_loss(self, logits, target, src_mask):
        src_lens = (~src_mask).sum(dim=1)
        target_mapped = target.clone()
        for i in range(target.size(0)):
            n_hits_i = src_lens[i].item()
            target_mapped[i][target_mapped[i] == n_hits_i] = logits.size(-1) - 1

        losses = self.criterion(logits.reshape(-1, logits.size(-1)), target_mapped.reshape(-1))
        target_flat = target_mapped.reshape(-1)
        sep_mask = (target_flat == logits.size(-1) - 1)
        losses[sep_mask] *= self.sep_loss_weight
        return losses.mean()

    def train_epoch(self):
        self.model.train()
        total_loss = 0
        progress = tqdm(self.train_loader, desc='Training')

        for batch in progress:
            features = batch['features'].to(self.device)
            target   = batch['target'].to(self.device)
            src_mask = batch['src_key_padding_mask'].to(self.device)
            tgt_mask = batch['tgt_key_padding_mask'].to(self.device)

            self.optimizer.zero_grad()

            if isinstance(self.model, nn.DataParallel):
                logits = self.model.module(features, target, src_mask, tgt_mask)
            else:
                logits = self.model(features, target, src_mask, tgt_mask)

            loss = self._compute_loss(logits, target, src_mask)

            if torch.isnan(loss) or torch.isinf(loss):
                print(f"NaN/Inf loss detected at batch No. {progress.n}")
                break

            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), config.MAX_GRAD_NORM)
            self.optimizer.step()
            self.scheduler.step()

            total_loss += loss.item()
            progress.set_postfix({'loss': f'{loss.item():.4f}'})

        return total_loss / len(self.train_loader)

    @torch.no_grad()
    def validate(self):
        self.model.eval()
        total_loss = 0

        for batch in tqdm(self.val_loader, desc='Validation'):
            features = batch['features'].to(self.device)
            target   = batch['target'].to(self.device)
            src_mask = batch['src_key_padding_mask'].to(self.device)
            tgt_mask = batch['tgt_key_padding_mask'].to(self.device)

            if isinstance(self.model, nn.DataParallel):
                logits = self.model.module(features, target, src_mask, tgt_mask)
            else:
                logits = self.model(features, target, src_mask, tgt_mask)

            loss = self._compute_loss(logits, target, src_mask)
            total_loss += loss.item()

        return total_loss / len(self.val_loader)

    def train(self):
        os.makedirs(config.SAVE_DIR, exist_ok=True)

        for epoch in range(config.EPOCHS):
            train_loss = self.train_epoch()
            self.train_losses.append(train_loss)

            if self.val_loader:
                val_loss = self.validate()
                self.val_losses.append(val_loss)
                print(f"Epoch {epoch+1}/{config.EPOCHS}: Train Loss = {train_loss:.4f}, Val Loss = {val_loss:.4f}")

                if val_loss < self.best_val_loss:
                    self.best_val_loss = val_loss
                    self.save_model('best_model')
            else:
                print(f"Epoch {epoch+1}/{config.EPOCHS}: Train Loss = {train_loss:.4f}")

            if (epoch + 1) % 100 == 0:
                self.save_checkpoint(epoch + 1)

        self.save_model('final_model')
        self.plot_losses()

    def save_checkpoint(self, epoch):
        path = os.path.join(config.SAVE_DIR, f'checkpoint_epoch{epoch}.pt')
        model_state = self.model.module.state_dict() if isinstance(self.model, nn.DataParallel) else self.model.state_dict()
        torch.save({
            'epoch': epoch,
            'model_state_dict': model_state,
            'optimizer_state_dict': self.optimizer.state_dict(),
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
        }, path)
        print(f"Checkpoint saved to {path}")

    def save_model(self, name):
        path = os.path.join(config.SAVE_DIR, f'{name}.pt')
        model_to_save = self.model.module if isinstance(self.model, nn.DataParallel) else self.model
        torch.save(model_to_save.state_dict(), path)
        print(f"Model saved to {path}")

    def plot_losses(self):
        plt.figure(figsize=(10, 6))
        plt.plot(self.train_losses, label='Train Loss')
        if self.val_losses:
            plt.plot(self.val_losses, label='Val Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title('Training and Validation Loss')
        plt.legend()
        plt.grid(True)
        plt.savefig(os.path.join(config.SAVE_DIR, 'loss_curve.png'))
        plt.close()

# ==================== 评估与推理 ====================
def reconstruct_sequence(indices, q_data, n_hits):
    output_lines = []
    for idx in indices:
        if idx >= n_hits:
            output_lines.append(config.SEPARATOR_VALUES)
        else:
            output_lines.append(q_data[idx].tolist())
    return output_lines

def sequence_accuracy(pred_indices, true_indices):
    if len(pred_indices) != len(true_indices):
        return 0.0
    return 1.0 if pred_indices == true_indices else 0.0

def evaluate_model(model, test_loader, save_results=True, free_mode=False, tag=None):
    """
    评估模型并生成预测文件。

    free_mode=True : 覆盖 batch 中的 num_tracks，让模型自由预测 SEP 数量。
                     输出中额外统计轨道数预测准确率。
    free_mode=False: 使用 batch 中每样本的 num_tracks（混合训练后推理默认选项）。
    tag            : 自定义输出子目录/文件名后缀（默认根据 free_mode 自动命名）。
    """
    model.eval()
    device = next(model.parameters()).device

    all_results = []
    em_scores = []

    with torch.no_grad():
        for batch in tqdm(test_loader, desc='Evaluating'):
            features    = batch['features'].to(device)
            src_mask    = batch['src_key_padding_mask'].to(device)
            targets     = batch['target']
            num_hits    = batch['num_hits'].tolist()
            q_data      = batch['q_data']
            file_names  = batch['file_names']
            batch_nt    = batch['num_tracks'].tolist()   # list[int], per sample

            # free mode 时传 None，让 generate 自主决定 SEP
            gen_nt = None if free_mode else batch_nt

            if isinstance(model, nn.DataParallel):
                generated = model.module.generate(features, src_mask, gen_nt)
            else:
                generated = model.generate(features, src_mask, gen_nt)

            for i in range(len(file_names)):
                n_hits  = num_hits[i]
                nt_true = batch_nt[i]
                pred_indices = generated[i]

                true_mask    = targets[i] != config.PAD_TOKEN_ID
                true_indices = targets[i][true_mask].tolist()

                pred_nt = sum(1 for x in pred_indices if x == n_hits)

                if not free_mode:
                    expected_len = n_hits + nt_true
                    if len(pred_indices) != expected_len:
                        print(f"Warning: pred len {len(pred_indices)} != expected {expected_len} "
                              f"for {file_names[i]}")

                em = sequence_accuracy(pred_indices, true_indices)
                em_scores.append(em)

                q_data_i = q_data[i, :n_hits].cpu().numpy()
                pred_seq = reconstruct_sequence(pred_indices, q_data_i, n_hits)
                true_seq = reconstruct_sequence(true_indices, q_data_i, n_hits)

                all_results.append({
                    'file': file_names[i],
                    'num_hits': n_hits,
                    'true_num_tracks': nt_true,
                    'pred_num_tracks': pred_nt,
                    'pred_len': len(pred_indices),
                    'true_len': len(true_indices),
                    'em': em,
                    'pred_indices': pred_indices,
                    'true_indices': true_indices,
                    'pred_sequence': pred_seq,
                    'true_sequence': true_seq
                })

    avg_em = np.mean(em_scores) if em_scores else 0.0
    mode_str = 'free SEP mode' if free_mode else 'fixed tracks mode'
    print(f"\n{'='*50}")
    print(f"Evaluation Results ({mode_str})")
    print(f"{'='*50}")
    print(f"Total samples: {len(all_results)}")
    print(f"Exact Match (EM): {avg_em:.4f}")

    if free_mode:
        track_acc = np.mean([r['pred_num_tracks'] == r['true_num_tracks'] for r in all_results])
        print(f"Track Count Accuracy: {track_acc:.4f}")
        # 按真实 num_tracks 分组统计 EM
        from collections import defaultdict
        group_em: Dict[int, List[float]] = defaultdict(list)
        for r in all_results:
            group_em[r['true_num_tracks']].append(r['em'])
        for nt, scores in sorted(group_em.items()):
            print(f"  num_tracks={nt}: EM={np.mean(scores):.4f} ({len(scores)} samples)")
    else:
        # 按数据源的 num_tracks 分组统计 EM
        from collections import defaultdict
        group_em: Dict[int, List[float]] = defaultdict(list)
        for r in all_results:
            group_em[r['true_num_tracks']].append(r['em'])
        if len(group_em) > 1:
            print("EM by num_tracks:")
            for nt, scores in sorted(group_em.items()):
                print(f"  num_tracks={nt}: EM={np.mean(scores):.4f} ({len(scores)} samples)")

    edit_distances = [abs(r['pred_len'] - r['true_len']) for r in all_results]
    print(f"Avg Length Difference: {np.mean(edit_distances) if edit_distances else 0.0:.2f}")

    if save_results:
        summary = [{
            'file': r['file'],
            'num_hits': r['num_hits'],
            'true_num_tracks': r['true_num_tracks'],
            'pred_num_tracks': r['pred_num_tracks'],
            'pred_len': r['pred_len'],
            'true_len': r['true_len'],
            'em': r['em'],
            'pred_indices': r['pred_indices'],
            'true_indices': r['true_indices']
        } for r in all_results]
        suffix = tag if tag else ('free' if free_mode else 'fixed')
        result_path = os.path.join(config.SAVE_DIR, f'evaluation_results_{suffix}.json')
        with open(result_path, 'w') as f:
            json.dump(summary, f, indent=2)
        print(f"Results saved to {result_path}")

    suffix = tag if tag else ('free' if free_mode else 'fixed')
    sample_dir = os.path.join(config.SAVE_DIR, f'predictions_{suffix}')
    os.makedirs(sample_dir, exist_ok=True)
    for res in all_results:
        base = Path(res['file']).stem
        with open(os.path.join(sample_dir, f"{base}_pred.txt"), 'w') as f:
            for line in res['pred_sequence']:
                f.write(','.join(map(str, line)) + '\n')
        with open(os.path.join(sample_dir, f"{base}_true.txt"), 'w') as f:
            for line in res['true_sequence']:
                f.write(','.join(map(str, line)) + '\n')

    print(f"Predictions saved to {sample_dir}")
    return all_results

# ==================== 数据加载 ====================
_SPLIT_CACHE = "data_split.json"

def _save_split(save_dir, train_pairs, val_pairs, test_pairs):
    """保存数据划分缓存，格式：[[q_path, a_path, num_tracks], ...]"""
    path = os.path.join(save_dir, _SPLIT_CACHE)
    split = {
        'train': [[str(q), str(a), nt] for q, a, nt in train_pairs],
        'val':   [[str(q), str(a), nt] for q, a, nt in val_pairs],
        'test':  [[str(q), str(a), nt] for q, a, nt in test_pairs],
    }
    with open(path, 'w') as f:
        json.dump(split, f)
    print(f"Data split cached to {path}")

def _load_split(save_dir):
    """加载数据划分缓存，兼容旧版 [q, a] 格式（自动填充 config.NUM_TRACKS）"""
    path = os.path.join(save_dir, _SPLIT_CACHE)
    if not os.path.exists(path):
        return None
    with open(path) as f:
        split = json.load(f)

    def to_triples(lst):
        result = []
        for item in lst:
            if len(item) == 3:
                q, a, nt = item
            else:
                q, a = item
                nt = config.NUM_TRACKS  # 旧格式向后兼容
            result.append((Path(q), Path(a), int(nt)))
        return result

    train_triples = to_triples(split['train'])
    val_triples   = to_triples(split['val'])
    test_triples  = to_triples(split['test'])
    print(f"Loaded split from cache: Train={len(train_triples)}, "
          f"Val={len(val_triples)}, Test={len(test_triples)}")
    return train_triples, val_triples, test_triples

def load_data_splits(data_sources, train_ratio=0.7, val_ratio=0.15):
    """
    加载多数据源数据并划分训练/验证/测试集。

    data_sources:
      - list of (glob_pattern, num_tracks)  ← 混合训练
      - single str pattern                  ← 单源（向后兼容），使用 config.NUM_TRACKS

    Returns: list of (qf, af, num_tracks) triples，已随机打乱
    """
    if isinstance(data_sources, str):
        data_sources = [(data_sources, config.NUM_TRACKS)]

    all_triples = []
    for pattern, num_tracks in data_sources:
        data_dirs = glob.glob(pattern)
        if not data_dirs:
            print(f"警告: 没有匹配的目录: {pattern}")
            continue

        count = 0
        for d in data_dirs:
            d = Path(d)
            for qf in d.glob("*_Q_Seq.txt"):
                af = d / qf.name.replace("_Q_Seq.txt", "_A_Seq.txt")
                if af.exists():
                    all_triples.append((qf.resolve(), af.resolve(), num_tracks))
                    count += 1
        print(f"  {pattern} → {count} pairs (num_tracks={num_tracks})")

    print(f"总计: {len(all_triples)} 文件对")
    if not all_triples:
        raise ValueError("No valid file pairs found!")

    random.shuffle(all_triples)
    n_train = int(len(all_triples) * train_ratio)
    n_val   = int(len(all_triples) * val_ratio)

    train_triples = all_triples[:n_train]
    val_triples   = all_triples[n_train:n_train+n_val]
    test_triples  = all_triples[n_train+n_val:]

    print(f"Train: {len(train_triples)}, Val: {len(val_triples)}, Test: {len(test_triples)}")
    return train_triples, val_triples, test_triples

class CombinedDataset(Dataset):
    """合并多个事件文件（支持混合 num_tracks）"""

    def __init__(self, file_triples):
        """
        file_triples: list of (qf, af, num_tracks)
                      兼容旧版 (qf, af) 二元组（自动使用 config.NUM_TRACKS）
        """
        self.samples = []
        for item in file_triples:
            if len(item) == 3:
                qf, af, num_tracks = item
            else:
                qf, af = item
                num_tracks = config.NUM_TRACKS

            try:
                line_num = sum(1 for _ in open(qf))
                if line_num > config.MAX_HITS:
                    print(f"警告: {qf.name} 行数超过 {config.MAX_HITS}，已跳过")
                    continue
                ds = TrackSortingDataset(qf, af, num_tracks=num_tracks)
                if ds.num_hits > 0 and len(ds.target_indices) > 0:
                    self.samples.append(ds)
            except Exception as e:
                print(f"Error loading {qf}: {e}")

        print(f"Loaded {len(self.samples)} valid samples")

        # 统计各 num_tracks 的样本数
        from collections import Counter
        nt_counter = Counter(s.num_tracks for s in self.samples)
        for nt, cnt in sorted(nt_counter.items()):
            print(f"  num_tracks={nt}: {cnt} samples")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx][0]

# ==================== 主程序 ====================
def main(eval_only=False, checkpoint_name="best_model",
         max_eval_samples=None, free_mode=False, eval_tag=None):
    set_seed(config.SEED)
    print("="*60)
    print("Track Sorting with BERT Encoder + Pointer Decoder (Mixed Training)")
    print("="*60)

    if torch.cuda.is_available():
        print(f"GPU available: {torch.cuda.get_device_name(0)}")
        print(f"Number of GPUs: {torch.cuda.device_count()}")
    else:
        print("No GPU available, using CPU")

    # 确定数据源
    data_sources = config.DATA_SOURCES if config.DATA_SOURCES else [(config.DATA_DIR, config.NUM_TRACKS)]

    cached = _load_split(config.SAVE_DIR) if eval_only else None

    try:
        if cached is not None:
            train_triples, val_triples, test_triples = cached
        else:
            train_triples, val_triples, test_triples = load_data_splits(data_sources)
    except Exception as e:
        print(f"Error loading data: {e}")
        import traceback; traceback.print_exc()
        return

    if not train_triples:
        print("No data found! Please check DATA_SOURCES in Config.")
        return

    print("\nCreating datasets...")
    if max_eval_samples is not None:
        test_triples = test_triples[:max_eval_samples]
    test_dataset = CombinedDataset(test_triples) if test_triples else None

    test_loader = None
    if test_dataset and len(test_dataset) > 0:
        test_loader = DataLoader(
            test_dataset, batch_size=config.BATCH_SIZE,
            shuffle=False, collate_fn=collate_fn, num_workers=0, pin_memory=True
        )

    print("\nCreating model...")
    model = TrackSortingModel(config)
    total_params    = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")

    if eval_only:
        ckpt_path = os.path.join(config.SAVE_DIR, f'{checkpoint_name}.pt')
        if not os.path.exists(ckpt_path):
            print(f"Checkpoint not found: {ckpt_path}")
            return
        device = torch.device(f"cuda:{config.GPU_ID}" if torch.cuda.is_available() else "cpu")
        state = torch.load(ckpt_path, map_location=device)
        if isinstance(state, dict) and 'model_state_dict' in state:
            model.load_state_dict(state['model_state_dict'])
        else:
            model.load_state_dict(state)
        model.to(device)
        print(f"Loaded model from {ckpt_path}")

        if test_loader:
            for fm in ([free_mode] if free_mode else [False, True]):
                print(f"\nEvaluating on test set (free_mode={fm})...")
                try:
                    evaluate_model(model, test_loader, free_mode=fm, tag=eval_tag)
                except Exception as e:
                    print(f"Evaluation error: {e}")
                    import traceback; traceback.print_exc()
        else:
            print("No test data available for evaluation.")
        print("\nDone!")
        return

    # ---- 正常训练模式 ----
    os.makedirs(config.SAVE_DIR, exist_ok=True)
    _save_split(config.SAVE_DIR, train_triples, val_triples, test_triples)

    train_dataset = CombinedDataset(train_triples)
    val_dataset   = CombinedDataset(val_triples) if val_triples else None

    train_loader = DataLoader(
        train_dataset, batch_size=config.BATCH_SIZE,
        shuffle=True, collate_fn=collate_fn, num_workers=0
    )
    val_loader = None
    if val_dataset and len(val_dataset) > 0:
        val_loader = DataLoader(
            val_dataset, batch_size=config.BATCH_SIZE,
            shuffle=False, collate_fn=collate_fn, num_workers=0
        )

    print("\nStarting training...")
    trainer = Trainer(model, train_loader, val_loader)

    try:
        trainer.train()
    except KeyboardInterrupt:
        print("\nTraining interrupted by user")
    except Exception as e:
        print(f"Training error: {e}")
        import traceback; traceback.print_exc()

    if test_loader:
        for fm in ([free_mode] if free_mode else [False, True]):
            print(f"\nEvaluating on test set (free_mode={fm})...")
            try:
                evaluate_model(trainer.model, test_loader, free_mode=fm, tag=eval_tag)
            except Exception as e:
                print(f"Evaluation error: {e}")
                import traceback; traceback.print_exc()

    print("\nDone!")

# ==================== 泛化测试 ====================
def main_generalize(model_path, max_eval_samples=None, free_mode=False, eval_tag=None):
    """加载预训练模型，在新数据集上进行泛化测试（不训练）"""
    set_seed(config.SEED)
    print("="*60)
    print("Generalization Test (no training)")
    print(f"Model : {model_path}")
    print(f"Data  : {config.DATA_DIR}")
    print(f"Tracks: {'free' if free_mode else config.NUM_TRACKS}")
    print("="*60)

    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(config.GPU_ID)}")
    else:
        print("No GPU, using CPU")

    data_dirs = glob.glob(config.DATA_DIR)
    if not data_dirs:
        raise ValueError(f"No directories match: {config.DATA_DIR}")

    file_triples = []
    for d in data_dirs:
        d = Path(d)
        for qf in d.glob("*_Q_Seq.txt"):
            af = d / qf.name.replace("_Q_Seq.txt", "_A_Seq.txt")
            file_triples.append((qf.resolve(), af.resolve() if af.exists() else None, config.NUM_TRACKS))

    print(f"Found {len(file_triples)} file pairs.")
    if not file_triples:
        print("No data found!")
        return

    if max_eval_samples is not None:
        file_triples = file_triples[:max_eval_samples]

    test_dataset = CombinedDataset(file_triples)
    if len(test_dataset) == 0:
        print("No valid samples loaded!")
        return

    test_loader = DataLoader(
        test_dataset, batch_size=config.BATCH_SIZE,
        shuffle=False, collate_fn=collate_fn, num_workers=0, pin_memory=True
    )

    print("\nLoading model...")
    model = TrackSortingModel(config)
    device = torch.device(f"cuda:{config.GPU_ID}" if torch.cuda.is_available() else "cpu")
    state = torch.load(model_path, map_location=device)
    if isinstance(state, dict) and 'model_state_dict' in state:
        model.load_state_dict(state['model_state_dict'])
    else:
        model.load_state_dict(state)
    model.to(device)
    print(f"Model loaded from {model_path}")

    os.makedirs(config.SAVE_DIR, exist_ok=True)
    for fm in ([free_mode] if free_mode else [False, True]):
        print(f"\nEvaluating {len(test_dataset)} samples (free_mode={fm})...")
        try:
            evaluate_model(model, test_loader, free_mode=fm, tag=eval_tag)
        except Exception as e:
            print(f"Evaluation error: {e}")
            import traceback; traceback.print_exc()

    print("\nDone!")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", action="store_true",
                        help="测试模式：单文件夹数据 + 独立存档目录")
    parser.add_argument("--epochs", type=int, default=None,
                        help="覆盖训练轮数")
    parser.add_argument("--eval", action="store_true",
                        help="eval-only 模式：加载已训练模型进行评估，跳过训练")
    parser.add_argument("--checkpoint", type=str, default="best_model",
                        help="--eval 模式下加载的模型文件名（不含.pt，默认 best_model）")
    parser.add_argument("--max-eval", type=int, default=None,
                        help="限制评估样本数量（如 --max-eval 100）")
    parser.add_argument("--gpu", type=int, default=None,
                        help="指定使用的 GPU 编号（默认 Config.GPU_ID=2）")
    parser.add_argument("--save-dir", type=str, default=None,
                        help="模型保存目录（默认 Config.SAVE_DIR=./track_sorting_model）")
    parser.add_argument("--free", action="store_true",
                        help="自由SEP预测模式：推理时不限制SEP数量，模型自主预测轨道数。"
                             "适用于 --eval / --generalize / 训练结束后的自动评估。")
    parser.add_argument("--eval-tag", type=str, default=None,
                        help="评估输出的自定义标签，决定预测文件夹名（predictions_<tag>）和结果文件名"
                             "（evaluation_results_<tag>.json）。不指定时按 free_mode 自动命名。")
    # 泛化测试参数
    parser.add_argument("--generalize", action="store_true",
                        help="泛化测试模式：加载预训练模型在新数据集上评估，不训练")
    parser.add_argument("--model-path", type=str,
                        default="../03BERT_TUNE/round3_2track_track_sorting_model/best_model.pt",
                        help="泛化测试时加载的 .pt 模型路径")
    parser.add_argument("--gen-data", type=str,
                        default="../02SeqData/batch_scanformat_data/data_001_0/",
                        help="泛化测试数据目录（支持 glob 通配符）")
    parser.add_argument("--num-tracks", type=int, default=None,
                        help="泛化测试时指定轨道数（--free 时忽略）")
    args = parser.parse_args()

    if args.test:
        config.DATA_SOURCES = [
            ("./batch_scanformat_lowpt/single_sim_030_0/", 1)
        ]
        config.DATA_DIR = "./batch_scanformat_lowpt/single_sim_030_0/"
        config.SAVE_DIR = "./track_sorting_model_test"
        if args.epochs is None:
            config.EPOCHS = 2

    if args.epochs is not None:
        config.EPOCHS = args.epochs
    if args.gpu is not None:
        config.GPU_ID = args.gpu
    if args.save_dir is not None:
        config.SAVE_DIR = args.save_dir

    if args.generalize:
        config.DATA_DIR = args.gen_data
        config.NUM_TRACKS = args.num_tracks if args.num_tracks is not None else 2
        config.SAVE_DIR = "./generalize_results"
        main_generalize(args.model_path, max_eval_samples=args.max_eval,
                        free_mode=args.free, eval_tag=args.eval_tag)
    else:
        main(eval_only=args.eval, checkpoint_name=args.checkpoint,
             max_eval_samples=args.max_eval, free_mode=args.free, eval_tag=args.eval_tag)

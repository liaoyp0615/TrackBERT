"""
BERT-based Track Sorting Model (Track-level Sequence Generation)
将无序的hits重排为：噪声组 + [SEP] + Track1 + [SEP] + Track2 + ...
使用BERT Encoder + Transformer Decoder，自回归预测指针索引。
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
from typing import List, Dict, Tuple, Optional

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
    
    # 样本
    DATA_DIR = "./batch_scanformat_lowpt/single_sim_*_0/" # 3
    NUM_TRACKS = 1
    
    # 训练
    EPOCHS = 50
    
    BATCH_SIZE = 30                # 每GPU batch size
    LEARNING_RATE = 5e-5
    WARMUP_STEPS = 1000
    MAX_GRAD_NORM = 1.0
    LABEL_SMOOTHING = 0.0
    
    # 数据
    # MAX_HITS = 1500                # 单个事件最多hits数（超过则截断）
    # MAX_TGT_LEN = 1500             # 最大目标序列长度
    MAX_HITS = 500                # 单个事件最多hits数（超过则截断） # CANDO: BERT 限制512 
    MAX_TGT_LEN = 500             # 最大目标序列长度
    SEPARATOR_VALUES = [999.0] * TOTAL_DIM
    NOISE_LABEL = 0               # 噪声标签定义（标签=0为噪声，≥1为轨道索引）
    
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
    # 1. 分离噪声和轨道hit（保持输入的phi扇形顺序）
    noise_indices = []      # 噪声hit索引（标签=0，phi序）
    track_hit_indices = {}  # key: trackIndex, value: hit索引列表（phi序）

    for idx in range(n_hits):
        label = q_labels[idx]
        if label == config.NOISE_LABEL:
            noise_indices.append(idx)
        elif label > 0:
            if label not in track_hit_indices:
                track_hit_indices[label] = []
            track_hit_indices[label].append(idx)

    # 2. 按trackIndex升序排列轨道
    sorted_track_labels = sorted(track_hit_indices.keys())
    # 截断/补全到配置的轨道数量
    sorted_track_labels = sorted_track_labels[:num_tracks]
    while len(sorted_track_labels) < num_tracks:
        sorted_track_labels.append(-1)  # 占位，保证SEP数量正确

    # 3. 构建目标序列：噪声 + SEP + 轨道1 + SEP + 轨道2 + ...
    target = []
    # 添加噪声组
    target.extend(noise_indices)
    # 添加轨道组+分隔符
    for track_label in sorted_track_labels:
        target.append(n_hits)  # 添加SEP
        if track_label != -1:
            target.extend(track_hit_indices[track_label])

    # 4. 最终校验（保证所有hit都被包含，长度正确）
    assert len(target) == n_hits + num_tracks, \
        f"Length mismatch: {len(target)} vs {n_hits + num_tracks}"
    assert set(x for x in target if x != n_hits) == set(range(n_hits)), \
        "Missing some hit indices"
    return target

# ==================== 数据集 ====================
class TrackSortingDataset(Dataset):
    """每个样本为一个事件：输入无序hits，输出重排索引序列"""
    
    def __init__(self, question_file, answer_file=None):
        folder_prefix = question_file.parent.name
        self.q_file = f"{folder_prefix}/{question_file.name}"
        self.a_file = f"{folder_prefix}/{answer_file.name}" if answer_file else None

        # 读取数据（A 文件可选，泛化测试时可缺省）
        q_data, q_features, q_labels = read_hit_file(question_file)
        
        # print(f"Loaded {self.q_file}: {len(q_data)} hits, {self.a_file}: {len(a_data)} hits")
        
        self.q_data = q_data          # (n, 9) 完整数据
        self.q_features = q_features  # (n, 8)
        self.q_labels = q_labels      # (n,)
        
        
        # TODO: 处理不同类型的数据（离散，双峰等等）
        
        
        # 截断至最大长度
        original_len = len(q_features)
        if original_len > config.MAX_HITS:
            print(f"警告: {question_file.name} 包含 {original_len} hits，截断至 {config.MAX_HITS}")
            self.q_data = self.q_data[:config.MAX_HITS]
            self.q_features = self.q_features[:config.MAX_HITS]
            self.q_labels = self.q_labels[:config.MAX_HITS]
        
        self.num_hits = len(self.q_features)
        
        # 构建目标索引序列（使用截断后的n_hits）
        self.target_indices = build_full_target(
            self.num_hits, config.NUM_TRACKS, self.q_labels
        )
        # print("target: ", self.target_indices)
        
        # 过滤超出范围的目标索引
        valid_target = []
        for idx in self.target_indices:
            if idx == self.num_hits:  # 分隔符
                valid_target.append(idx)
            elif 0 <= idx < self.num_hits:  # 有效的hit索引
                valid_target.append(idx)
        self.target_indices = valid_target
        
        # 判断有多少被过滤掉的目标
        num_filtered = len(self.target_indices) - len(valid_target)
        if num_filtered > 0:
            print(f"警告: {question_file.name} 中有 {num_filtered} 个目标索引无效，已过滤掉")
        
        
        # 截断目标序列长度
        if len(self.target_indices) > config.MAX_TGT_LEN:
            print(f"警告: 目标序列过长 {len(self.target_indices)}，截断至 {config.MAX_TGT_LEN}")
            self.target_indices = self.target_indices[:config.MAX_TGT_LEN]
        
        # 统计信息
        self.stats = {
            'file': question_file.name,
            'num_hits': self.num_hits,
            'target_len': len(self.target_indices),
            'num_sep': sum(1 for idx in self.target_indices if idx == self.num_hits)
        }
        
        # print(f"  num_hits: {self.num_hits}, target_len: {len(self.target_indices)}, "
        #       f"target_max: {max(self.target_indices) if self.target_indices else 'empty'}")
        
    def __len__(self):
        return 1   # 每个事件作为一个样本
    
    def __getitem__(self, idx):
        # 特征转换为tensor
        features = torch.tensor(self.q_features, dtype=torch.float32)
        target = torch.tensor(self.target_indices, dtype=torch.long) 
        q_labels = torch.tensor(self.q_labels, dtype=torch.long)
        q_data = torch.tensor(self.q_data, dtype=torch.float32)
        
        return {
            'features': features,          # (n, 8)
            'target': target,              # (tgt_len,)
            'num_hits': self.num_hits,
            'q_labels': q_labels,          # (n,)
            'q_data': q_data,              # (n, 9)
            'file_name': self.q_file
        }

def collate_fn(batch):
    """批处理：对特征进行padding，对目标进行padding并创建mask"""
    # 找出最大hits数和最大目标长度
    max_hits = max(item['features'].size(0) for item in batch)
    max_tgt_len = max(item['target'].size(0) for item in batch)
    batch_size = len(batch)
    
    # 初始化填充tensor
    padded_features = torch.zeros(batch_size, max_hits, config.FEATURE_DIM, dtype=torch.float32)
    padded_target = torch.full((batch_size, max_tgt_len), config.PAD_TOKEN_ID, dtype=torch.long) # 填入默认的 Pad_token_id
    src_key_padding_mask = torch.ones(batch_size, max_hits, dtype=torch.bool)   # True表示padding
    tgt_key_padding_mask = torch.ones(batch_size, max_tgt_len, dtype=torch.bool)
    
    # 用于评估的数据
    padded_q_labels = torch.zeros(batch_size, max_hits, dtype=torch.long)
    padded_q_data = torch.zeros(batch_size, max_hits, config.TOTAL_DIM, dtype=torch.float32)
    
    num_hits = []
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
        
        num_hits.append(n_hits)
        file_names.append(item['file_name'])
    
    return {
        'features': padded_features,                # (B, max_hits, 8)
        'target': padded_target,                    # (B, max_tgt_len)
        'src_key_padding_mask': src_key_padding_mask,  # (B, max_hits)
        'tgt_key_padding_mask': tgt_key_padding_mask,  # (B, max_tgt_len)
        'num_hits': torch.tensor(num_hits, dtype=torch.long),
        'q_labels': padded_q_labels,                # (B, max_hits)
        'q_data': padded_q_data,                    # (B, max_hits, 9)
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
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_layers) # (B, seq_len, hidden_size) -> (B, seq_len, hidden_size)
        self.d_model = d_model
        
        # *下游任务* 指针生成层：将decoder输出与encoder输出点积得到注意力分数
        self.ptr_proj = nn.Linear(d_model, d_model, bias=False) # hidden_size -> hidden_size
        
        # 分隔符的可学习 key 向量（与 query 做点积，上下文相关）
        self.sep_key = nn.Parameter(torch.randn(d_model) * 0.02)
        
    def forward(self, tgt_emb, memory, tgt_mask=None, tgt_key_padding_mask=None, memory_key_padding_mask=None):
        """
        Args:
            tgt_emb: (B, tgt_len, hidden_size) 解码器输入嵌入
            memory: (B, src_len, hidden_size) 编码器输出
            tgt_mask: (tgt_len, tgt_len) 自回归掩码
            tgt_key_padding_mask: (B, tgt_len) 目标padding掩码
            memory_key_padding_mask: (B, src_len) 源padding掩码
        Returns:
            ptr_logits: (B, tgt_len, src_len+1) 指针分布（+1为分隔符）
        """
        # Transformer解码
        decoded = self.decoder(
            tgt=tgt_emb,
            memory=memory,
            tgt_mask=tgt_mask,
            tgt_key_padding_mask=tgt_key_padding_mask,
            memory_key_padding_mask=memory_key_padding_mask
        )  # (B, tgt_len, hidden_size)
        
        # 计算对memory的注意力分数：BERT已经将所有的信息编码到memory中，所以直接用decoder输出作为查询，点积计算指针分布
        query = self.ptr_proj(decoded)  # (B, tgt_len, hidden_size) ??
        attn_scores = torch.matmul(query, memory.transpose(1, 2))  # 矩阵相乘 Q * M^T -> (B, tgt_len, src_len)
        attn_scores = attn_scores / math.sqrt(self.d_model) # scale -> (B, tgt_len, src_len)
        
        # 对padding位置施加极大负值
        if memory_key_padding_mask is not None:
            attn_scores = attn_scores.masked_fill(
                memory_key_padding_mask.unsqueeze(1), float('-inf')
            ) # attn_score: (B, tgt_len, src_len) 不变； memory_key_padding_mask: (B, src_len) -> (B, 1, src_len) 广播
        
        # 添加分隔符通道：query · sep_key / sqrt(d)，与 hit 分数同一尺度
        batch_size, tgt_len, _ = attn_scores.shape
        sep_scores = torch.matmul(query, self.sep_key.unsqueeze(-1)) / math.sqrt(self.d_model)  # (B, tgt_len, 1)
        ptr_logits = torch.cat([attn_scores, sep_scores], dim=-1)  # (B, tgt_len, src_len+1)
        
        return ptr_logits

class TrackSortingModel(nn.Module):
    """BERT Encoder + Pointer Decoder"""
    
    def __init__(self, config):
        super().__init__()
        # BERT编码器
        bert_config = BertConfig.from_pretrained(config.BERT_MODEL_NAME)
        self.bert = BertModel.from_pretrained(config.BERT_MODEL_NAME, config=bert_config)
        
        # # 拓展BERT，但是BERT-base的预训练位置编码只有512，超过部分会随机初始化，可能影响性能
        # bert_config = BertConfig.from_pretrained(config.BERT_MODEL_NAME)
        # bert_config.max_position_embeddings = 1024 # 增加位置编码长度以适应更长输入
        # self.bert = BertModel.from_pretrained(config.BERT_MODEL_NAME, config=bert_config, ignore_mismatched_sizes=True)
        
        # 特征投影层
        self.feat_proj = nn.Linear(config.FEATURE_DIM, bert_config.hidden_size) # 8 -> hidden_size (768)
        self.feat_norm = nn.LayerNorm(bert_config.hidden_size) # 特征投影后归一化
        
        # 位置编码，让模型知道生成顺序
        self.pos_embedding = nn.Embedding(config.MAX_HITS + 2, bert_config.hidden_size)
        
        # 解码器
        self.decoder = PointerDecoder(
            d_model=bert_config.hidden_size,
            nhead=config.DECODER_HEADS,
            num_layers=config.DECODER_LAYERS,
            dropout=config.DROPOUT
        )
        
        # 输出嵌入（用于解码器输入）
        # 索引范围：0 ~ MAX_HITS-1 (hit索引), MAX_HITS (分隔符), MAX_HITS+1 (起始符)
        self.tgt_embedding = nn.Embedding(config.MAX_HITS + 2, bert_config.hidden_size)
        self.start_token_id = config.MAX_HITS + 1  # 用于解码开始
        self.sep_token_id = config.MAX_HITS        # 分隔符对应的嵌入索引
        
        self.hidden_size = bert_config.hidden_size
        self.max_hits = config.MAX_HITS
        
        # 初始化权重
        self._init_weights()
        
    def _init_weights(self):
        nn.init.xavier_uniform_(self.feat_proj.weight)
        nn.init.zeros_(self.feat_proj.bias)
        nn.init.normal_(self.pos_embedding.weight, std=0.02)
        nn.init.normal_(self.tgt_embedding.weight, std=0.02)
    
    def encode(self, features, src_key_padding_mask):
        """
        features: (B, n_hits, 8)
        src_key_padding_mask: (B, n_hits) True为padding
        Returns: memory (B, n_hits, hidden)
        """
        batch_size, max_hits, _ = features.shape
        
        # 特征投影
        feat_emb = self.feat_proj(features)  # (B, max_hits, 8) -> (B, max_hits, hidden_size)
        feat_emb = self.feat_norm(feat_emb)  # 归一化
        
        # 添加位置编码
        positions = torch.arange(max_hits, device=features.device).unsqueeze(0).expand(batch_size, -1) # 加入位置索引 (B, max_hits)
        positions = torch.clamp(positions, max=self.max_hits)
        pos_emb = self.pos_embedding(positions)
        
        # 输入嵌入
        inputs_embeds = feat_emb + pos_emb  # (B, max_hits, hidden_size)
        # inputs_embeds = feat_emb  # 仅使用特征本身
        
        # 通过BERT编码器
        outputs = self.bert(
            inputs_embeds=inputs_embeds,
            attention_mask=~src_key_padding_mask,
            return_dict=True
        )
        memory = outputs.last_hidden_state  # (B, max_hits, hidden_size)
        return memory
    
    def forward(self, features, target, src_key_padding_mask, tgt_key_padding_mask):
        """
        训练前向传播。
        target: (B, tgt_len) 目标索引序列，其中分隔符为 n_hits
        """
        
        target = target.clone()
        memory = self.encode(features, src_key_padding_mask) # 将输入hit信息编码为高维表示，供解码器使用；同时根据src_key_padding_mask来进行 变长处理
        batch_size, tgt_len = target.shape
        device = features.device
        
        # 解码器输入：右移一位，用起始符填充开头
        # 目标中的分隔符索引（n_hits）映射到 self.sep_token_id
        #  *训练解码器的标准操作*： 只能看前 t-1 步，预测第 t 步，自回归训练
        tgt_input = target[:, :-1].clone()  # (B, tgt_len-1)
        
        # 将 padding 位置（PAD_TOKEN_ID = -100）替换为 0（安全索引）
        pad_mask = (tgt_input == config.PAD_TOKEN_ID)
        tgt_input[pad_mask] = 0   # 任意有效索引均可，因为会被 mask 忽略
        
        # 将 target 中的 n_hits（分隔符）映射到 self.sep_token_id
        # 注意：由于 batch 中每个样本的 n_hits 可能不同，需要根据 src_key_padding_mask 计算
        src_lens = (~src_key_padding_mask).sum(dim=1, keepdim=True)
        sep_mask = (tgt_input == src_lens)
        tgt_input[sep_mask] = self.sep_token_id
        
        # 限制最大值
        tgt_input = torch.clamp(tgt_input, min=0, max=self.max_hits + 1)
        
        # 拼接起始符 <START>
        start_tokens = torch.full((batch_size, 1), self.start_token_id, device=device, dtype=torch.long)
        tgt_input = torch.cat([start_tokens, tgt_input], dim=1) # 在开头添加起始符，(B, tgt_len-1) -> (B, tgt_len)
        
        # 目标嵌入
        tgt_emb = self.tgt_embedding(tgt_input)
        
        # 创建自回归掩码，保证从左到右生成
        tgt_mask = torch.triu(torch.ones(tgt_len, tgt_len, device=device), diagonal=1).bool()
        
        # 解码器前向
        ptr_logits = self.decoder(
            tgt_emb=tgt_emb,
            memory=memory,
            tgt_mask=tgt_mask,
            tgt_key_padding_mask=tgt_key_padding_mask,
            memory_key_padding_mask=src_key_padding_mask
        )  # (B, tgt_len, src_len+1)
        
        return ptr_logits
    
    
    @torch.no_grad()
    def generate(self, features, src_key_padding_mask, num_tracks=1):
        """批量并行自回归解码：所有样本共享同一个步骤循环，GPU每步处理整个batch。"""
        self.eval()
        device = features.device

        memory = self.encode(features, src_key_padding_mask)
        batch_size = memory.shape[0]
        src_lens = (~src_key_padding_mask).sum(dim=1).long()  # (B,)
        max_src_len = int(src_lens.max().item())
        max_steps = max_src_len + num_tracks

        # 解码器输入：所有样本从 <START> 开始
        generated_ids = torch.full((batch_size, 1), self.start_token_id, device=device, dtype=torch.long)

        # 每个样本的约束状态
        selected_mask = torch.zeros(batch_size, max_src_len, dtype=torch.bool, device=device)
        sep_count = torch.zeros(batch_size, dtype=torch.long, device=device)
        last_was_sep = torch.zeros(batch_size, dtype=torch.bool, device=device)
        steps_taken = torch.zeros(batch_size, dtype=torch.long, device=device)
        target_steps = src_lens + num_tracks  # (B,) 每个样本需要生成的token数

        # padding位掩码：sample i 中位置 j >= src_lens[i] 是padding hit，不可选
        range_idx = torch.arange(max_src_len, device=device).unsqueeze(0)  # (1, max_src_len)
        padding_hit_mask = range_idx >= src_lens.unsqueeze(1)              # (B, max_src_len)

        # 记录每步输出：(外部token tensor (B,), active掩码 (B,))
        step_outputs: List[Tuple[torch.Tensor, torch.Tensor]] = []

        for _ in range(max_steps):
            active = steps_taken < target_steps  # (B,)
            if not active.any():
                break

            seq_len = generated_ids.shape[1]
            current_emb = self.tgt_embedding(generated_ids)  # (B, seq_len, d_model)
            tgt_mask = torch.triu(torch.ones(seq_len, seq_len, device=device), diagonal=1).bool()

            ptr_logits = self.decoder(
                tgt_emb=current_emb,
                memory=memory,
                tgt_mask=tgt_mask,
                memory_key_padding_mask=src_key_padding_mask
            )  # (B, seq_len, max_src_len+1)
            logits = ptr_logits[:, -1, :].clone()  # (B, max_src_len+1)
            sep_idx = logits.shape[1] - 1  # SEP 通道始终在最后

            # ---- 强约束（向量化，无Python循环）----
            logits[:, :max_src_len].masked_fill_(selected_mask, -float('inf'))     # 已选不能再选
            logits[:, :max_src_len].masked_fill_(padding_hit_mask, -float('inf'))  # padding位不可选
            logits[last_was_sep, sep_idx] = -float('inf')                          # 禁止连续SEP
            logits[sep_count >= num_tracks, sep_idx] = -float('inf')               # SEP已满

            next_tokens = torch.argmax(logits, dim=1)  # (B,)

            # 兜底：极少数情况下所有logit都是-inf
            all_inf = logits.max(dim=1).values.isinf() & active
            if all_inf.any():
                for b in all_inf.nonzero(as_tuple=True)[0]:
                    remaining = (~selected_mask[b] & ~padding_hit_mask[b]).nonzero(as_tuple=True)[0]
                    if len(remaining) > 0:
                        next_tokens[b] = remaining[0]
                    elif sep_count[b] < num_tracks:
                        next_tokens[b] = sep_idx

            is_sep = (next_tokens == sep_idx)  # (B,)
            is_hit = ~is_sep

            # 更新 selected_mask（只更新active hit样本）
            update_hit = is_hit & active
            if update_hit.any():
                b_idx = update_hit.nonzero(as_tuple=True)[0]
                selected_mask[b_idx, next_tokens[b_idx].clamp(0, max_src_len - 1)] = True

            sep_count = sep_count + (is_sep & active).long()
            last_was_sep = is_sep & active

            # 向解码器追加新token（SEP映射到内部embedding id）
            emb_token = torch.where(is_sep,
                                    torch.full_like(next_tokens, self.sep_token_id),
                                    next_tokens.clamp(0, max_src_len - 1))
            emb_token = torch.where(active, emb_token, torch.zeros_like(emb_token))
            generated_ids = torch.cat([generated_ids, emb_token.unsqueeze(1)], dim=1)

            # 外部表示：SEP = src_lens[i]（每样本不同）
            ext_token = torch.where(is_sep, src_lens, next_tokens)
            step_outputs.append((ext_token.cpu(), active.cpu()))

            steps_taken = steps_taken + active.long()

        # 重建每个样本的输出序列
        all_outputs = []
        for i in range(batch_size):
            n_hits_i = src_lens[i].item()
            seq = []
            for ext_token, active_mask in step_outputs:
                if not active_mask[i]:
                    break
                seq.append(ext_token[i].item())

            # 强制修正长度和SEP数量
            expected_len = n_hits_i + num_tracks
            needed_sep = num_tracks - sum(1 for x in seq if x == n_hits_i)
            if needed_sep > 0:
                seq = seq[:expected_len - needed_sep] + [n_hits_i] * needed_sep
            if len(seq) > expected_len:
                seq = seq[:expected_len]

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
        
        # 优化器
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
        self.sep_loss_weight = 30.0  # SEP 损失加权，让模型重视分隔符
        
        self.train_losses = []
        self.val_losses = []
        self.best_val_loss = float('inf')
    
    def train_epoch(self):
        self.model.train()
        total_loss = 0
        progress = tqdm(self.train_loader, desc='Training')
        
        for batch in progress:
            features = batch['features'].to(self.device)
            target = batch['target'].to(self.device)
            src_mask = batch['src_key_padding_mask'].to(self.device)
            tgt_mask = batch['tgt_key_padding_mask'].to(self.device)
            
            self.optimizer.zero_grad()
            
            # 处理DataParallel
            if isinstance(self.model, nn.DataParallel):
                logits = self.model.module(features, target, src_mask, tgt_mask)
            else:
                logits = self.model(features, target, src_mask, tgt_mask)
            
            # 将 target 中的分隔符索引（n_hits）映射到输出维度（src_len）
            # 计算每个样本的实际 src_len
            src_lens = (~src_mask).sum(dim=1)  # (B,)
            target_mapped = target.clone()
            for i in range(target.size(0)):
                n_hits_i = src_lens[i].item()
                target_mapped[i][target_mapped[i] == n_hits_i] = logits.size(-1) - 1  # 最后一个位置是分隔符
            
            # 计算每个token的loss
            losses = self.criterion(logits.reshape(-1, logits.size(-1)), target_mapped.reshape(-1))
            target_flat = target_mapped.reshape(-1)
            sep_mask = (target_flat == logits.size(-1) - 1)
            losses[sep_mask] *= self.sep_loss_weight
            loss = losses.mean()  # 最终一定是标量
            
            if torch.isnan(loss) or torch.isinf(loss):
                print(f"NaN/Inf loss detected at batch No. {progress.n}")
                print(f"Logits range: {logits.min().item():.2f} to {logits.max().item():.2f}")
                print(f"Target range: {target.min().item()} to {target.max().item()}")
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
            target = batch['target'].to(self.device)
            src_mask = batch['src_key_padding_mask'].to(self.device)
            tgt_mask = batch['tgt_key_padding_mask'].to(self.device)
            
            if isinstance(self.model, nn.DataParallel):
                logits = self.model.module(features, target, src_mask, tgt_mask)
            else:
                logits = self.model(features, target, src_mask, tgt_mask)
            
            # 映射分隔符索引
            src_lens = (~src_mask).sum(dim=1)
            target_mapped = target.clone()
            for i in range(target.size(0)):
                n_hits_i = src_lens[i].item()
                target_mapped[i][target_mapped[i] == n_hits_i] = logits.size(-1) - 1
            
            
            losses = self.criterion(logits.reshape(-1, logits.size(-1)), target_mapped.reshape(-1))
            target_flat = target_mapped.reshape(-1)
            sep_mask = (target_flat == logits.size(-1) - 1)
            losses[sep_mask] *= self.sep_loss_weight
            loss = losses.mean()
            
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
    """
    根据索引序列重建输出序列（9维向量列表）
    indices: list of int, n_hits表示分隔符
    q_data: (n_hits, 9) 完整数据
    """
    output_lines = []
    for idx in indices:
        if idx >= n_hits:
            output_lines.append(config.SEPARATOR_VALUES)
        else:
            output_lines.append(q_data[idx].tolist())
    return output_lines

def sequence_accuracy(pred_indices, true_indices):
    """序列完全匹配率"""
    if len(pred_indices) != len(true_indices):
        return 0.0
    return 1.0 if pred_indices == true_indices else 0.0

def evaluate_model(model, test_loader, save_results=True, num_tracks=1):
    """评估模型并生成预测文件，适配硬性全 hit 约束的解码器"""
    model.eval()
    device = next(model.parameters()).device

    all_results = []
    em_scores = []

    with torch.no_grad():
        for batch in tqdm(test_loader, desc='Evaluating'):
            features = batch['features'].to(device)
            src_mask = batch['src_key_padding_mask'].to(device)
            targets = batch['target']          # (B, max_tgt_len) padded
            num_hits = batch['num_hits'].tolist()
            q_data = batch['q_data']           # (B, max_hits, 9)
            file_names = batch['file_names']

            # ---- 调用新的约束生成函数 ----
            # generate 接受 batch 特征，内部逐样本处理，返回 list of list of int
            if isinstance(model, nn.DataParallel):
                generated = model.module.generate(features, src_mask, num_tracks)
            else:
                generated = model.generate(features, src_mask, num_tracks)

            # 遍历每个样本
            for i in range(len(file_names)):
                n_hits = num_hits[i]
                pred_indices = generated[i]

                # 从 padding 目标中提取真实目标（去除 PAD_TOKEN_ID）
                true_mask = targets[i] != config.PAD_TOKEN_ID
                true_indices = targets[i][true_mask].tolist()

                # 检查预测长度是否等于 n_hits + num_tracks
                expected_len = n_hits + num_tracks
                assert len(pred_indices) == expected_len, \
                    f"Prediction length {len(pred_indices)} != {expected_len} for {file_names[i]}"

                # 完全匹配率（考虑整个序列，包括 SEP 位置）
                em = sequence_accuracy(pred_indices, true_indices)
                em_scores.append(em)

                # 重建序列（用于保存预测文件）
                q_data_i = q_data[i, :n_hits].cpu().numpy()
                pred_seq = reconstruct_sequence(pred_indices, q_data_i, n_hits)
                true_seq = reconstruct_sequence(true_indices, q_data_i, n_hits)

                all_results.append({
                    'file': file_names[i],
                    'num_hits': n_hits,
                    'pred_len': len(pred_indices),
                    'true_len': len(true_indices),
                    'em': em,
                    'pred_indices': pred_indices,
                    'true_indices': true_indices,
                    'pred_sequence': pred_seq,
                    'true_sequence': true_seq
                })

    # 打印统计信息
    avg_em = np.mean(em_scores) if em_scores else 0.0
    print(f"\n{'='*50}")
    print(f"Evaluation Results (with full-hit constraint)")
    print(f"{'='*50}")
    print(f"Total samples: {len(all_results)}")
    print(f"Exact Match (EM): {avg_em:.4f}")

    # 计算预测序列与真实序列的长度差异（理论上若约束正确，差异为 0）
    edit_distances = []
    for res in all_results:
        edit_distances.append(abs(res['pred_len'] - res['true_len']))
    avg_edit_dist = np.mean(edit_distances) if edit_distances else 0.0
    print(f"Avg Length Difference: {avg_edit_dist:.2f}")

    # 保存详细结果（不含完整序列以减小文件）
    if save_results:
        summary_results = []
        for res in all_results:
            summary_results.append({
                'file': res['file'],
                'num_hits': res['num_hits'],
                'pred_len': res['pred_len'],
                'true_len': res['true_len'],
                'em': res['em'],
                'pred_indices': res['pred_indices'],
                'true_indices': res['true_indices']
            })

        with open(os.path.join(config.SAVE_DIR, 'evaluation_results.json'), 'w') as f:
            json.dump(summary_results, f, indent=2)
        print(f"Results saved to {config.SAVE_DIR}/evaluation_results.json")

    # 生成预测文件
    sample_dir = os.path.join(config.SAVE_DIR, 'predictions')
    os.makedirs(sample_dir, exist_ok=True)
    for res in all_results: # TEST HERE
        base = Path(res['file']).stem
        with open(os.path.join(sample_dir, f"{base}_pred.txt"), 'w') as f:
            for line in res['pred_sequence']:
                f.write(','.join(map(str, line)) + '\n')
        with open(os.path.join(sample_dir, f"{base}_true.txt"), 'w') as f:
            for line in res['true_sequence']:
                f.write(','.join(map(str, line)) + '\n')
        # # 复制对应的输入的“{base}_Q_Seq.txt”文件过来：
        # input_q_path = Path(res['file'])
        # if input_q_path.exists():
        #     shutil.copy(input_q_path, os.path.join(sample_dir, f"{base}_Q_Seq.txt"))
        

    print(f"Sample predictions saved to {sample_dir}")
    return all_results

# ==================== 数据加载 ====================
_SPLIT_CACHE = "data_split.json"

def _save_split(save_dir, train_pairs, val_pairs, test_pairs):
    path = os.path.join(save_dir, _SPLIT_CACHE)
    split = {
        'train': [[str(q), str(a)] for q, a in train_pairs],
        'val':   [[str(q), str(a)] for q, a in val_pairs],
        'test':  [[str(q), str(a)] for q, a in test_pairs],
    }
    with open(path, 'w') as f:
        json.dump(split, f)
    print(f"Data split cached to {path}")

def _load_split(save_dir):
    path = os.path.join(save_dir, _SPLIT_CACHE)
    if not os.path.exists(path):
        return None
    with open(path) as f:
        split = json.load(f)
    to_pairs = lambda lst: [(Path(q), Path(a)) for q, a in lst]
    train_pairs, val_pairs, test_pairs = (
        to_pairs(split['train']), to_pairs(split['val']), to_pairs(split['test'])
    )
    print(f"Loaded split from cache: Train={len(train_pairs)}, Val={len(val_pairs)}, Test={len(test_pairs)}")
    return train_pairs, val_pairs, test_pairs

def load_data_splits(data_dir_pattern, train_ratio=0.7, val_ratio=0.15):
    """加载数据并划分训练/验证/测试集"""
    data_dirs = glob.glob(data_dir_pattern)
    if not data_dirs:
        raise ValueError(f"No directories match pattern: {data_dir_pattern}")
    
    file_pairs = []
    for d in data_dirs:
        d = Path(d)
        q_files = list(d.glob("*_Q_Seq.txt"))
        
        for qf in q_files:
            a_name = qf.name.replace("_Q_Seq.txt", "_A_Seq.txt")
            af = d / a_name
            if af.exists():
                file_pairs.append((qf.resolve(), af.resolve()))
                # print(f"Found pair: {qf.name} & {a_name}")
    
    print(f"Found {len(file_pairs)} file pairs.")
    
    if len(file_pairs) == 0:
        raise ValueError("No valid file pairs found!")
    
    random.shuffle(file_pairs)
    n_train = int(len(file_pairs) * train_ratio)
    n_val = int(len(file_pairs) * val_ratio)
    
    train_pairs = file_pairs[:n_train]
    val_pairs = file_pairs[n_train:n_train+n_val]
    test_pairs = file_pairs[n_train+n_val:]
    
    print(f"Train: {len(train_pairs)}, Val: {len(val_pairs)}, Test: {len(test_pairs)}")
    
    return train_pairs, val_pairs, test_pairs

class CombinedDataset(Dataset):
    """合并多个事件文件"""
    def __init__(self, file_pairs):
        self.samples = []
        for qf, af in file_pairs:
            try:
                # 如果行数大于 max， 跳过文件并警告
                line_num = sum(1 for _ in open(qf))
                if sum(1 for _ in open(qf)) > config.MAX_HITS:
                    print(f"警告: {qf.name} 中的行数超过 {config.MAX_HITS}，已跳过")
                    continue
                ds = TrackSortingDataset(qf, af)
                if ds.num_hits > 0 and len(ds.target_indices) > 0:
                    self.samples.append(ds)
            except Exception as e:
                print(f"Error loading {qf}: {e}")
        
        print(f"Loaded {len(self.samples)} valid samples")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        return self.samples[idx][0]  # 每个dataset只有一个样本

# ==================== 主程序 ====================
def main(eval_only=False, checkpoint_name="best_model", max_eval_samples=None):
    set_seed(config.SEED)
    print("="*60)
    print("Track Sorting with BERT Encoder + Pointer Decoder")
    print("="*60)

    # 检测GPU
    if torch.cuda.is_available():
        print(f"GPU available: {torch.cuda.get_device_name(0)}")
        print(f"Number of GPUs: {torch.cuda.device_count()}")
    else:
        print("No GPU available, using CPU")

    # 数据路径（请根据实际情况修改）
    data_pattern = config.DATA_DIR

    # eval 模式优先从缓存加载 split，避免与训练集重叠
    cached = _load_split(config.SAVE_DIR) if eval_only else None

    try:
        if cached is not None:
            train_pairs, val_pairs, test_pairs = cached
        else:
            train_pairs, val_pairs, test_pairs = load_data_splits(data_pattern)
    except Exception as e:
        print(f"Error loading data: {e}")
        print("Trying current directory...")
        # 尝试当前目录
        q_files = list(Path(".").glob("*_Q_Seq.txt"))
        train_pairs = []
        for qf in q_files[:10]:  # 取前10个作为示例
            af = Path(str(qf).replace("_Q_Seq.txt", "_A_Seq.txt"))
            if af.exists():
                train_pairs.append((qf, af))
        val_pairs = train_pairs[:2] if len(train_pairs) > 2 else train_pairs
        test_pairs = train_pairs[2:4] if len(train_pairs) > 4 else train_pairs
        train_pairs = train_pairs[4:] if len(train_pairs) > 4 else train_pairs

    if len(train_pairs) == 0:
        print("No data found! Please check the data path.")
        return

    # 创建数据集
    print("\nCreating datasets...")
    if max_eval_samples is not None:
        test_pairs = test_pairs[:max_eval_samples]
    test_dataset = CombinedDataset(test_pairs) if test_pairs else None

    test_loader = None
    if test_dataset and len(test_dataset) > 0:
        test_loader = DataLoader(
            test_dataset,
            batch_size=config.BATCH_SIZE,
            shuffle=False,
            collate_fn=collate_fn,
            num_workers=0,
            pin_memory=True
        )

    # 创建模型
    print("\nCreating model...")
    model = TrackSortingModel(config)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")

    if eval_only:
        # ---- eval-only 模式：加载 checkpoint 直接评估 ----
        ckpt_path = os.path.join(config.SAVE_DIR, f'{checkpoint_name}.pt')
        if not os.path.exists(ckpt_path):
            print(f"Checkpoint not found: {ckpt_path}")
            return
        device = torch.device(f"cuda:{config.GPU_ID}" if torch.cuda.is_available() else "cpu")
        state = torch.load(ckpt_path, map_location=device)
        # save_checkpoint 保存的是 dict，save_model 直接保存 state_dict
        if isinstance(state, dict) and 'model_state_dict' in state:
            model.load_state_dict(state['model_state_dict'])
        else:
            model.load_state_dict(state)
        model.to(device)
        print(f"Loaded model from {ckpt_path}")

        if test_loader:
            print("\nEvaluating on test set...")
            try:
                evaluate_model(model, test_loader, num_tracks=config.NUM_TRACKS)
            except Exception as e:
                print(f"Evaluation error: {e}")
                import traceback
                traceback.print_exc()
        else:
            print("No test data available for evaluation.")
        print("\nDone!")
        return

    # ---- 正常训练模式 ----
    # 训练开始前持久化 split，保证后续 eval 使用完全相同的 test set
    os.makedirs(config.SAVE_DIR, exist_ok=True)
    _save_split(config.SAVE_DIR, train_pairs, val_pairs, test_pairs)

    train_dataset = CombinedDataset(train_pairs)
    val_dataset = CombinedDataset(val_pairs) if val_pairs else None

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=0
    )

    val_loader = None
    if val_dataset and len(val_dataset) > 0:
        val_loader = DataLoader(
            val_dataset,
            batch_size=config.BATCH_SIZE,
            shuffle=False,
            collate_fn=collate_fn,
            num_workers=0
        )

    # 训练
    print("\nStarting training...")
    trainer = Trainer(model, train_loader, val_loader)

    try:
        trainer.train()
    except KeyboardInterrupt:
        print("\nTraining interrupted by user")
    except Exception as e:
        print(f"Training error: {e}")
        import traceback
        traceback.print_exc()

    # 评估
    if test_loader:
        print("\nEvaluating on test set...")
        try:
            evaluate_model(trainer.model, test_loader, num_tracks=config.NUM_TRACKS)
        except Exception as e:
            print(f"Evaluation error: {e}")
            import traceback
            traceback.print_exc()

    print("\nDone!")

# ==================== 泛化测试 ====================
def main_generalize(model_path, max_eval_samples=None):
    """加载预训练模型，在新数据集上进行泛化测试（不训练）"""
    set_seed(config.SEED)
    print("="*60)
    print("Generalization Test (no training)")
    print(f"Model : {model_path}")
    print(f"Data  : {config.DATA_DIR}")
    print(f"Tracks: {config.NUM_TRACKS}")
    print("="*60)

    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(config.GPU_ID)}")
    else:
        print("No GPU, using CPU")

    # 加载目录下全部文件对作为测试集
    data_dirs = glob.glob(config.DATA_DIR)
    if not data_dirs:
        raise ValueError(f"No directories match: {config.DATA_DIR}")

    file_pairs = []
    for d in data_dirs:
        d = Path(d)
        for qf in d.glob("*_Q_Seq.txt"):
            af = d / qf.name.replace("_Q_Seq.txt", "_A_Seq.txt")
            file_pairs.append((qf.resolve(), af.resolve() if af.exists() else None))

    print(f"Found {len(file_pairs)} file pairs.")
    if not file_pairs:
        print("No data found!")
        return

    if max_eval_samples is not None:
        file_pairs = file_pairs[:max_eval_samples]
        print(f"Limited to {len(file_pairs)} samples (--max-eval {max_eval_samples})")

    test_dataset = CombinedDataset(file_pairs)
    if len(test_dataset) == 0:
        print("No valid samples loaded!")
        return

    test_loader = DataLoader(
        test_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=0,
        pin_memory=True
    )

    # 创建并加载模型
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

    # 评估
    os.makedirs(config.SAVE_DIR, exist_ok=True)
    print(f"\nEvaluating {len(test_dataset)} samples...")
    try:
        evaluate_model(model, test_loader, num_tracks=config.NUM_TRACKS)
    except Exception as e:
        print(f"Evaluation error: {e}")
        import traceback
        traceback.print_exc()

    print("\nDone!")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", action="store_true", help="测试模式：单文件夹数据 + 独立存档目录")
    parser.add_argument("--epochs", type=int, default=None, help="覆盖训练轮数")
    parser.add_argument("--eval", action="store_true", help="eval-only 模式：加载已训练模型进行评估，跳过训练")
    parser.add_argument("--checkpoint", type=str, default="best_model",
                        help="--eval 模式下加载的模型文件名（不含.pt，默认 best_model；也可用 final_model 或 checkpoint_epochN）")
    parser.add_argument("--max-eval", type=int, default=None,
                        help="限制评估样本数量（用于速度测试，如 --max-eval 100）")
    parser.add_argument("--gpu", type=int, default=None,
                        help="指定使用的 GPU 编号（默认使用 Config.GPU_ID=2）")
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
                        help="每事件轨道数（泛化测试时使用，默认2）")
    args = parser.parse_args()

    if args.test:
        config.DATA_DIR = "./batch_scanformat_lowpt/single_sim_030_0/"
        config.SAVE_DIR = "./track_sorting_model_test"
        if args.epochs is None:
            config.EPOCHS = 2
    if args.epochs is not None:
        config.EPOCHS = args.epochs

    if args.gpu is not None:
        config.GPU_ID = args.gpu

    if args.generalize:
        config.DATA_DIR = args.gen_data
        config.NUM_TRACKS = args.num_tracks if args.num_tracks is not None else 2
        config.SAVE_DIR = "./generalize_results"
        main_generalize(args.model_path, max_eval_samples=args.max_eval)
    else:
        main(eval_only=args.eval, checkpoint_name=args.checkpoint, max_eval_samples=args.max_eval)
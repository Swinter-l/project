"""
Transformer 架构的 PyTorch 实现（带详细注释）
参考论文: "Attention Is All You Need" (Vaswani et al., 2017)

张量约定: 全部采用 [batch, seq_len, d_model] 的 batch_first 格式
mask 约定: bool 张量，True = 有效位置，False = 需要屏蔽的位置
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# =====================================================================
# 1. 位置编码 (Positional Encoding)
#    Transformer 没有循环/卷积结构，本身不含顺序信息，
#    因此需要手动注入位置编码。这里使用论文中的正弦/余弦编码：
#    PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
#    PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
# =====================================================================
class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1):
        super().__init__()
        assert d_model % 2 == 0, "d_model 需要是偶数，否则正余弦会错位"
        self.dropout = nn.Dropout(dropout)

        # 构造 [max_len, d_model] 的位置编码矩阵
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)  # [max_len, 1]
        # div_term = 1 / 10000^(2i/d_model)，用 exp+log 避免数值下溢
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)   # 偶数维度用 sin
        pe[:, 1::2] = torch.cos(position * div_term)   # 奇数维度用 cos
        pe = pe.unsqueeze(0)                            # [1, max_len, d_model]，方便广播

        # 用 register_buffer 注册：会随模型移动到 GPU，但不会被优化器更新
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, L, d_model]
        x = x + self.pe[:, : x.size(1), :]   # 逐位置相加
        return self.dropout(x)


# =====================================================================
# 2. 多头缩放点积注意力 (Multi-Head Scaled Dot-Product Attention)
#    把 d_model 拆成 num_heads 个子空间，每个头独立算注意力，
#    最后拼接起来再做一次线性变换。
#    核心公式: Attention(Q,K,V) = softmax(QK^T / sqrt(d_k)) * V
# =====================================================================
class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % num_heads == 0, "d_model 必须能被 num_heads 整除"
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads   # 每个头的维度

        # Q、K、V 各自的线性投影，以及输出投影 W_o
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, query, key, value, mask=None):
        """
        query: [B, Lq, D]
        key/value: [B, Lk, D]   (自注意力时 Q=K=V=x)
        mask: 可广播到 [B, num_heads, Lq, Lk] 的 bool 张量，False 表示屏蔽
        返回: (输出 [B, Lq, D], 注意力权重 [B, num_heads, Lq, Lk])
        """
        B, Lq, _ = query.size()
        Lk = key.size(1)

        # --- (1) 线性投影 + 拆分成多头 ---
        # [B, L, D] -> [B, L, h, d_k] -> [B, h, L, d_k]
        Q = self.w_q(query).view(B, Lq, self.num_heads, self.d_k).transpose(1, 2)
        K = self.w_k(key).view(B, Lk, self.num_heads, self.d_k).transpose(1, 2)
        V = self.w_v(value).view(B, Lk, self.num_heads, self.d_k).transpose(1, 2)

        # --- (2) 缩放点积注意力 ---
        # Q @ K^T -> [B, h, Lq, Lk]，除以 sqrt(d_k) 防止点积过大导致 softmax 饱和
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)

        # 掩码：pad 位置和未来位置填 -1e9，softmax 后权重≈0
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)

        attn = F.softmax(scores, dim=-1)     # 沿 key 维度归一化
        attn = self.dropout(attn)

        # 加权求和 V -> [B, h, Lq, d_k]
        context = torch.matmul(attn, V)

        # --- (3) 多头拼接 + 输出投影 ---
        # [B, h, Lq, d_k] -> [B, Lq, h, d_k] -> [B, Lq, D]
        context = context.transpose(1, 2).contiguous().view(B, Lq, self.d_model)
        out = self.w_o(context)

        return out, attn


# =====================================================================
# 3. 逐位置前馈网络 (Position-wise Feed-Forward Network)
#    对每个位置独立地做: Linear -> ReLU -> Linear
#    原论文中间层维度 d_ff = 2048（d_model = 512 的 4 倍）
# =====================================================================
class PositionwiseFeedForward(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # x: [B, L, d_model]
        return self.fc2(self.dropout(F.relu(self.fc1(x))))


# =====================================================================
# 4. 编码器层 (Encoder Layer)
#    结构: 多头自注意力 -> 残差连接 + LayerNorm -> FFN -> 残差连接 + LayerNorm
# =====================================================================
class EncoderLayer(nn.Module):
    def __init__(self, d_model: int, num_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.ffn = PositionwiseFeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x, src_mask=None):
        # ① 自注意力：Q=K=V=x，屏蔽源序列的 padding
        attn_out, _ = self.self_attn(x, x, x, mask=src_mask)
        x = self.norm1(x + self.dropout1(attn_out))   # 残差 + LayerNorm（Post-LN）

        # ② 前馈网络
        ffn_out = self.ffn(x)
        x = self.norm2(x + self.dropout2(ffn_out))
        return x


# =====================================================================
# 5. 解码器层 (Decoder Layer)
#    结构: 掩码自注意力 -> 交叉注意力(Encoder-Decoder) -> FFN
#    每个子层都带残差连接和 LayerNorm
# =====================================================================
class DecoderLayer(nn.Module):
    def __init__(self, d_model: int, num_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, num_heads, dropout)    # 掩码自注意力
        self.cross_attn = MultiHeadAttention(d_model, num_heads, dropout)   # 交叉注意力
        self.ffn = PositionwiseFeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)

    def forward(self, x, memory, tgt_mask=None, memory_mask=None):
        """
        x:       解码器输入 [B, Lt, D]
        memory:  编码器输出 [B, Ls, D]
        tgt_mask: 解码器自注意力掩码（含因果掩码 + padding 掩码）
        memory_mask: 交叉注意力掩码，屏蔽编码器输出的 padding
        """
        # ① 掩码自注意力：防止看到未来 token
        attn_out, _ = self.self_attn(x, x, x, mask=tgt_mask)
        x = self.norm1(x + self.dropout1(attn_out))

        # ② 交叉注意力：Q 来自解码器，K/V 来自编码器输出
        attn_out, attn = self.cross_attn(x, memory, memory, mask=memory_mask)
        x = self.norm2(x + self.dropout2(attn_out))

        # ③ 前馈网络
        ffn_out = self.ffn(x)
        x = self.norm3(x + self.dropout3(ffn_out))
        return x, attn


# =====================================================================
# 6. 编码器 / 解码器：把 N 层堆叠起来
# =====================================================================
class Encoder(nn.Module):
    def __init__(self, layer: nn.Module, num_layers: int):
        super().__init__()
        # deepcopy 出 num_layers 份相同结构的层
        import copy
        self.layers = nn.ModuleList([copy.deepcopy(layer) for _ in range(num_layers)])
        self.norm = nn.LayerNorm(layer.self_attn.d_model)  # 可选的最终 LayerNorm

    def forward(self, x, mask=None):
        for layer in self.layers:
            x = layer(x, mask)
        return self.norm(x)


class Decoder(nn.Module):
    def __init__(self, layer: nn.Module, num_layers: int):
        super().__init__()
        import copy
        self.layers = nn.ModuleList([copy.deepcopy(layer) for _ in range(num_layers)])
        self.norm = nn.LayerNorm(layer.self_attn.d_model)

    def forward(self, x, memory, tgt_mask=None, memory_mask=None):
        for layer in self.layers:
            x, _ = layer(x, memory, tgt_mask, memory_mask)
        return self.norm(x)


# =====================================================================
# 7. 完整 Transformer
#    流程: 源/目标 Embedding × sqrt(d_model) -> 位置编码
#          -> Encoder -> Decoder -> 线性层 -> 词表 logits
# =====================================================================
class Transformer(nn.Module):
    def __init__(
        self,
        src_vocab_size: int,
        tgt_vocab_size: int,
        d_model: int = 512,
        num_heads: int = 8,
        num_layers: int = 6,
        d_ff: int = 2048,
        dropout: float = 0.1,
        max_len: int = 5000,
    ):
        super().__init__()
        self.d_model = d_model

        # 词嵌入层
        self.src_embed = nn.Embedding(src_vocab_size, d_model)
        self.tgt_embed = nn.Embedding(tgt_vocab_size, d_model)

        # 位置编码（源和目标共享同一个模块）
        self.pos_enc = PositionalEncoding(d_model, max_len, dropout)

        # 编码器 / 解码器
        self.encoder = Encoder(
            EncoderLayer(d_model, num_heads, d_ff, dropout), num_layers
        )
        self.decoder = Decoder(
            DecoderLayer(d_model, num_heads, d_ff, dropout), num_layers
        )

        # 输出层：把 d_model 映射回目标词表大小
        self.fc_out = nn.Linear(d_model, tgt_vocab_size)

    def encode(self, src, src_mask):
        # 词嵌入后乘以 sqrt(d_model)，与位置编码的量级保持平衡（论文做法）
        x = self.src_embed(src) * math.sqrt(self.d_model)
        x = self.pos_enc(x)
        return self.encoder(x, src_mask)

    def decode(self, tgt, memory, tgt_mask, memory_mask):
        x = self.tgt_embed(tgt) * math.sqrt(self.d_model)
        x = self.pos_enc(x)
        return self.decoder(x, memory, tgt_mask, memory_mask)

    def forward(self, src, tgt, src_mask=None, tgt_mask=None, memory_mask=None):
        """
        src: 源序列 token id [B, Ls]
        tgt: 目标序列 token id [B, Lt]（训练时应为右移后的输入，即 <bos> + 前文）
        返回: [B, Lt, tgt_vocab_size] 的未归一化 logits
        """
        memory = self.encode(src, src_mask)                              # 编码器输出
        out = self.decode(tgt, memory, tgt_mask, memory_mask)            # 解码器输出
        return self.fc_out(out)                                          # 映射到词表


# =====================================================================
# 8. 掩码工具函数
# =====================================================================
def make_pad_mask(seq: torch.Tensor, pad_idx: int) -> torch.Tensor:
    """
    padding 掩码：非 pad 位置为 True，pad 位置为 False
    输出形状 [B, 1, 1, L]，可广播到注意力分数的 [B, h, Lq, Lk]
    """
    return (seq != pad_idx).unsqueeze(1).unsqueeze(2)


def make_causal_mask(seq_len: int, device) -> torch.Tensor:
    """
    因果掩码（下三角）：位置 i 只能看到 <= i 的位置，防止解码时偷看未来
    输出形状 [1, 1, L, L]
    """
    return torch.tril(torch.ones(seq_len, seq_len, device=device)).bool().unsqueeze(0).unsqueeze(0)


# =====================================================================
# 9. 使用示例
# =====================================================================
if __name__ == "__main__":
    torch.manual_seed(42)

    B, src_len, tgt_len = 2, 12, 8
    src_vocab, tgt_vocab = 1000, 1000
    pad_idx = 0

    model = Transformer(
        src_vocab_size=src_vocab,
        tgt_vocab_size=tgt_vocab,
        d_model=512,
        num_heads=8,
        num_layers=6,
        d_ff=2048,
        dropout=0.1,
    )
    print(f"模型参数量: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")

    # 随机生成输入（id 从 1 开始，0 留给 padding）
    src = torch.randint(1, src_vocab, (B, src_len))
    tgt = torch.randint(1, tgt_vocab, (B, tgt_len))
    src[0, -1] = pad_idx                      # 人为造一个 pad，验证掩码生效

    # 源序列 padding 掩码
    src_mask = make_pad_mask(src, pad_idx)                                   # [B,1,1,Ls]
    # 目标序列掩码 = padding 掩码 & 因果掩码（两者广播后取与）
    tgt_mask = make_pad_mask(tgt, pad_idx) & make_causal_mask(tgt_len, src.device)
    # 交叉注意力掩码：屏蔽编码器输出中的 pad
    memory_mask = src_mask

    logits = model(src, tgt, src_mask, tgt_mask, memory_mask)
    print("输出 logits 形状:", logits.shape)      # [B, tgt_len, tgt_vocab]

    # 训练时通常这样用：loss = CrossEntropyLoss()(logits.reshape(-1, V), tgt_labels.reshape(-1))
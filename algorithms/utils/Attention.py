import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

# 使用nn.MultiheadAttention代替自定义实现的SelfAttention
class SelfAttention(nn.Module):
    def __init__(self, embed_size, heads):
        super(SelfAttention, self).__init__()
        self.embed_size = embed_size
        self.heads = heads

        # 使用 PyTorch 自带的 MultiheadAttention 模块
        self.multihead_attn = nn.MultiheadAttention(embed_dim=embed_size, num_heads=heads)

    def forward(self, values, keys, query, mask):
        # MultiheadAttention 的输入是 (seq_length, batch_size, embed_dim)
        # 这里的 values, keys, query 应该是形状为 (batch_size, seq_length, embed_dim)

        # 转换为 (seq_length, batch_size, embed_dim)
        values = values.permute(1, 0, 2)
        keys = keys.permute(1, 0, 2)
        query = query.permute(1, 0, 2)

        # 如果提供了 mask，PyTorch 的 MultiheadAttention 需要它的形状为 (batch_size, seq_length)
        # 将 mask 转换为适合 MultiheadAttention 的格式
        if mask is not None:
            mask = mask.permute(1, 0)

        # 使用 MultiheadAttention 计算输出
        attn_output, attn_weights = self.multihead_attn(query, keys, values, key_padding_mask=mask)

        # 将输出转回 (batch_size, seq_length, embed_dim)
        attn_output = attn_output.permute(1, 0, 2)

        return attn_output  # 返回注意力输出

# Attention 网络部分
class Attention(nn.Module):
    def __init__(self, args, obs_shape, device):
        super(Attention, self).__init__()

        self._use_feature_normalization = args.use_feature_normalization
        self._recurrent_N = args.recurrent_N

        self.obs_dim = obs_shape[0]
        # self.heads = 8  # 假设使用8个注意力头
        self.heads = 2  # 自定义注意力头的数量

        if self._use_feature_normalization:
            self.feature_norm = nn.LayerNorm(self.obs_dim)

        # 初始化自注意力层，使用 nn.MultiheadAttention 实现
        self.self_attention = SelfAttention(self.obs_dim, self.heads).to(device)
        self.to(device)
        self.device = device

    def forward(self, obs, mask=None):
        obs = obs.to(self.device)
        if self._use_feature_normalization:
            obs = self.feature_norm(obs)

        # 处理输入：扩展 obs 为 (batch_size, seq_length=1, embed_dim)
        obs = obs.unsqueeze(1)  # 扩展为 (batch_size, 1, obs_dim)，即 seq_length=1

        # 如果 mask 没有传入，生成一个简单的掩码
        if mask is None:
            lengths = torch.ones(obs.shape[0], dtype=torch.long)  # 序列长度为 1
            mask = torch.arange(obs.size(1))[None, :] < lengths[:, None]
            mask = mask.to(self.device)
        # 通过自注意力层，MultiheadAttention 期望的输入为 (batch_size, seq_length, embed_dim)
        # 这里 obs 的形状已经是 (batch_size, 1, embed_dim)
        out = self.self_attention(obs, obs, obs, mask)

        # 选择最后一个时间步的输出 (在这里 seq_length=1, 所以选择索引 0 即可)
        out = out[:, 0, :]  # (batch_size, embed_dim)

        return out



# class SelfAttention(nn.Module):
#     def __init__(self, embed_size, heads):
#         super(SelfAttention, self).__init__()
#         self.embed_size = embed_size
#         self.heads = heads
#         self.head_dim = embed_size // heads
#
#         assert (
#                 self.head_dim * heads == embed_size
#         ), "Embedding size needs to be divisible by heads"
#
#         self.values = nn.Linear(self.head_dim, self.head_dim, bias=False)
#         self.keys = nn.Linear(self.head_dim, self.head_dim, bias=False)
#         self.queries = nn.Linear(self.head_dim, self.head_dim, bias=False)
#         self.fc_out = nn.Linear(heads * self.head_dim, embed_size)
#
#     def forward(self, values, keys, query, mask):
#         N = query.shape[0]
#         value_len, key_len, query_len = values.shape[1], keys.shape[1], query.shape[1]
#
#         # Split the embedding into self.heads different pieces
#         values = values.reshape(N, value_len, self.heads, self.head_dim)
#         keys = keys.reshape(N, key_len, self.heads, self.head_dim)
#         queries = query.reshape(N, query_len, self.heads, self.head_dim)
#
#         values = self.values(values)
#         keys = self.keys(keys)
#         queries = self.queries(queries)
#
#         # Einsum does matrix multiplication for query*keys for each training example
#         # with every other key
#         attention = torch.einsum("nqhd,nkhd->nhqk", [queries, keys])
#
#         if mask is not None:
#             attention = attention.masked_fill(mask == 0, float("-1e20"))
#
#         attention = torch.softmax(attention / (self.embed_size ** (1 / 2)), dim=3)
#
#         out = torch.einsum("nhql,nlhd->nqhd", [attention, values]).reshape(
#             N, query_len, self.heads * self.head_dim
#         )
#
#         out = self.fc_out(out)
#         return out
#
#
# class Attention(nn.Module):
#     def __init__(self, args, obs_shape, cat_self=True, attn_internal=False):
#         super(Attention, self).__init__()
#
#         self._use_feature_normalization = args.use_feature_normalization
#         self._recurrent_N = args.recurrent_N
#
#         self.obs_dim = obs_shape[0]
#         # self.heads = 8  # 假设使用8个注意力头
#         self.heads = 2
#
#         if self._use_feature_normalization:
#             self.feature_norm = nn.LayerNorm(self.obs_dim)
#
#         # 初始化自注意力层
#         self.self_attention = SelfAttention(self.obs_dim, self.heads)
#
#     def forward(self, obs, mask=None):
#
#         if self._use_feature_normalization:
#             obs = self.feature_norm(obs)
#
#         if mask == None:
#             lengths = []
#             for item in obs:
#                 lengths.append(len(item))
#             lengths = torch.tensor(lengths)
#             mask = torch.arange(obs.size(1))[None, :] < lengths[:, None]
#
#         obs = obs.unsqueeze(-1)
#
#         obs = obs.permute(1, 0, 2)  # 转换为(seq_len, batch, embed_dim)
#
#         # 通过自注意力层
#         out = self.self_attention(obs, obs, obs, mask)
#
#         # 选择最后一个时间步的输出
#         out = out[-1, :, :]  # 选择最后一个时间步的输出
#
#         return out

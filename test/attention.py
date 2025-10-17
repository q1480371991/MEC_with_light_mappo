import torch
import torch.nn as nn

class AttentionLayer(nn.Module):
    def __init__(self, embedding_dim, num_heads):
        super(AttentionLayer, self).__init__()
        # 初始化 MultiheadAttention 层
        self.multihead_attn = nn.MultiheadAttention(embed_dim=embedding_dim, num_heads=num_heads)
        # 为了增加灵活性，添加一个简单的全连接层 (可选)
        self.fc = nn.Linear(embedding_dim, embedding_dim)

    def forward(self, x):
        # MultiheadAttention 需要输入为 (seq_length, batch_size, embedding_dim)
        # x 是 (batch_size, seq_length, embedding_dim)，因此需要转换为 (seq_length, batch_size, embedding_dim)
        x = x.permute(1, 0, 2)  # 调整维度为 (seq_length, batch_size, embedding_dim)

        # 进行自注意力计算 (注意：这里的 q, k, v 都是输入 x)
        attn_output, attn_weights = self.multihead_attn(x, x, x)

        # 将输出形状还原为 (batch_size, seq_length, embedding_dim)
        attn_output = attn_output.permute(1, 0, 2)

        # 通过全连接层 (可选)
        out = self.fc(attn_output)

        return out, attn_weights

# 参数设定
batch_size = 1
seq_length = 62
embedding_dim = 64
num_heads = 8

# 创建 AttentionLayer 模块
attention_layer = AttentionLayer(embedding_dim=embedding_dim, num_heads=num_heads)

# 生成测试输入张量，形状为 (batch_size, seq_length, embedding_dim)
x = torch.rand(batch_size, seq_length, embedding_dim)

# 前向传播，输出包括自注意力的结果和注意力权重
output, attn_weights = attention_layer(x)

# 打印输入、输出、注意力权重的形状
print("输入形状:", x.shape)  # (batch_size, seq_length, embedding_dim)
print("输出形状:", output.shape)  # (batch_size, seq_length, embedding_dim)
print("注意力权重形状:", attn_weights.shape)  # (num_heads, seq_length, seq_length)

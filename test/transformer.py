import time

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical

# 定义注意力层
class AttentionLayer(nn.Module):
    def __init__(self, d_model):
        super(AttentionLayer, self).__init__()
        self.query_linear = nn.Linear(d_model, d_model)
        self.key_linear = nn.Linear(d_model, d_model)
        self.value_linear = nn.Linear(d_model, d_model)
        self.score_linear = nn.Linear(d_model, 1)

    def forward(self, inputs):
        # inputs: [batch_size, input_size, d_model]
        query = self.query_linear(inputs)
        key = self.key_linear(inputs)
        value = self.value_linear(inputs)

        # 计算注意力得分
        score = torch.tanh(query + key)
        score = self.score_linear(score)
        attention_weights = torch.softmax(score, dim=1)

        # 输出特征
        output = attention_weights * value
        return torch.sum(output, dim=1), attention_weights

# 定义强化学习模型
class VariableInputRLModel(nn.Module):
    def __init__(self, d_model, action_size):
        super(VariableInputRLModel, self).__init__()
        self.attention_layer = AttentionLayer(d_model)
        self.policy_network = nn.Linear(d_model, action_size)

    def forward(self, inputs):
        # inputs: [batch_size, input_size]
        batch_size = inputs.size(0)
        input_size = inputs.size(1)
        d_model = self.attention_layer.query_linear.in_features

        # 扩展维度以适应注意力层
        inputs = inputs.unsqueeze(-1).expand(-1, -1, d_model)

        # 应用注意力层
        features, attention_weights = self.attention_layer(inputs)

        # 应用策略网络
        actions = self.policy_network(features)

        return actions, attention_weights

# 生成随机输入和真实动作标签的函数
def generate_random_input(batch_size, input_size_range):
    input_size = np.random.randint(input_size_range[0], input_size_range[1] + 1)
    inputs = torch.randn(batch_size, input_size)
    return inputs, input_size

def get_true_actions(batch_size, action_size):
    return torch.randint(0, action_size, (batch_size,))

# 训练循环
input_size_range = [32, 62]
d_model = 64
action_size = 10
batch_size = 1
epochs = 50
learning_rate = 1e-3

model = VariableInputRLModel(d_model, action_size)
optimizer = optim.Adam(model.parameters(), lr=learning_rate)
criterion = nn.CrossEntropyLoss()

for epoch in range(epochs):
    model.train()
    inputs, current_input_size = generate_random_input(batch_size, input_size_range)
    true_actions = get_true_actions(batch_size, action_size)

    # 前向传播
    actions, _ = model(inputs)
    loss = criterion(actions, true_actions)

    # 反向传播
    now = time.time()

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    print(f"Epoch {epoch+1}, Loss: {loss.item()}, Input Size: {current_input_size}, time consumption: {time.time() - now}")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import math

from const import ES_NUM

DEVICE = device = torch.device("cuda:{}".format() if torch.cuda.is_available() else "cpu")


def hidden_init(layer):
    fan_in = layer.weight.data.size()[0]
    lim = 1 / math.sqrt(fan_in)
    return (-lim, lim)


class Actor(nn.Module):

    def __init__(self, state_size, action_size, batch_norm, initialize, hidden=[256, 256]):
        super(Actor, self).__init__()
        self.fc1 = nn.Linear(state_size, hidden[0])
        self.fc2 = nn.Linear(hidden[0], hidden[1])
        self.fc3 = nn.Linear(hidden[1], action_size)
        self.bn1 = nn.BatchNorm1d(hidden[0])
        self.bn2 = nn.BatchNorm1d(hidden[1])
        self.batch_norm = batch_norm
        if initialize:
            self.initialize()


    def forward(self, x):
        if self.batch_norm:
            x = F.relu(self.bn1(self.fc1(x)))
            x = F.relu(self.bn2(self.fc2(x)))
        else:
            x = F.relu(self.fc1(x))
            x = F.relu(self.fc2(x))

        x = F.tanh(self.fc3(x))
        return x

    # def forward(self, x):
    #     if self.batch_norm:
    #         x = F.relu(self.bn1(self.fc1(x)))
    #         x = F.relu(self.bn2(self.fc2(x)))
    #     else:
    #         x = F.relu(self.fc1(x))
    #         x = F.relu(self.fc2(x))
    #
    #     x = F.tanh(self.fc3(x))
    #     # 假设 x 的 size 是 (batch_size, 9)
    #     x1, x2, x3 = torch.split(x, x.size(1) // 3, dim=1)
    #     x1 = F.relu(self.fc4_1(x1))
    #     x2 = F.relu(self.fc4_2(x2))
    #     x3 = F.relu(self.fc4_3(x3))
    #
    #     x = torch.cat((x1, x2, x3), dim=1)
    #
    #     x = F.sigmoid(x)
    #     return x

    # def forward(self, x):
    #     if self.batch_norm:
    #         x = F.relu(self.bn1(self.fc1(x)))
    #         x = F.sigmoid(x)
    #         x = F.relu(self.bn2(self.fc2(x)))
    #         x = F.sigmoid(x)
    #
    #     else:
    #         x = F.relu(self.fc1(x))
    #         x = F.sigmoid(x)
    #         x = F.relu(self.fc2(x))
    #         x = F.sigmoid(x)
    #
    #     x = self.fc3(x)
    #     x = F.sigmoid(x)
    #     return x

    def initialize(self):
        self.fc1.weight.data.uniform_(-3e-1, 3e-1)
        self.fc1.bias.data.uniform_(-3e-1, 3e-1)
        self.fc2.weight.data.uniform_(-3e-1, 3e-1)
        self.fc2.bias.data.uniform_(-3e-1, 3e-1)
        self.fc3.weight.data.uniform_(-3e-1, 3e-1)
        self.fc3.bias.data.uniform_(-3e-1, 3e-1)


class Critic(nn.Module):

    def __init__(self, state_size, action_size, batchnorm, initialize, hidden=[256, 256]):
        super(Critic, self).__init__()
        self.fc1 = nn.Linear(state_size, hidden[0])
        self.fc2 = nn.Linear(hidden[0] + action_size, hidden[1])
        self.fc3 = nn.Linear(hidden[1], 1)
        self.bn1 = nn.BatchNorm1d(hidden[0])
        self.batchnorm = batchnorm
        # if initialize:
        #     self.initialize()

    def forward(self, state, action):
        if self.batchnorm:
            x = F.relu(self.bn1(self.fc1(state)))
        else:
            x = F.relu(self.fc1(state))
        x = torch.cat([x, action], dim=1)
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x

    def initialize(self):
        self.fc1.weight.data.uniform_(*hidden_init(self.fc1))
        self.fc1.bias.data.uniform_(*hidden_init(self.fc1))
        self.fc2.weight.data.uniform_(*hidden_init(self.fc2))
        self.fc2.bias.data.uniform_(*hidden_init(self.fc2))
        self.fc3.weight.data.uniform_(-3e-4, 3e-4)
        self.fc3.bias.data.uniform_(-3e-4, 3e-4)

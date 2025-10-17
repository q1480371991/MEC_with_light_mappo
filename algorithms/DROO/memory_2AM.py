#  #################################################################
#  This file contains the main DROO operations, including building DNN, 
#  Storing data sample, Training DNN, and generating quantized binary offloading decisions.

#  version 1.0 -- February 2020. Written based on Tensorflow 2 by Weijian Pan and 
#  Liang Huang (lianghuang AT zjut.edu.cn)
#  ###################################################################

from __future__ import print_function
import torch
import torch.optim as optim
import torch.nn as nn
import numpy as np


# DNN network for memory
class MemoryDNN2AM:
    def __init__(
            self,
            net,
            learning_rate=0.01,
            training_interval=10,
            batch_size=100,
            memory_size=1000,
            model_num=2,
            output_graph=False,
    ):

        self.net = net
        self.training_interval = training_interval  # learn every #training_interval
        self.lr = learning_rate
        self.batch_size = batch_size
        self.memory_size = memory_size
        self.model_num = model_num  # actor个数
        self.model_set = []

        # store all binary actions
        self.enumerate_actions = []

        # stored # memory entry
        self.memory_counter = 1

        # store training cost
        self.cost_his = []

        # initialize zero memory [h, m]
        self.memory = np.zeros((self.memory_size, self.net[0] + self.net[-1]))

        # construct memory network
        self._build_net()

    def _build_net(self):
        for i in range(self.model_num):
            model = Model(self.net)
            self.model_set.append(model)

    def remember(self, h, m):
        # replace the old memory with new memory
        idx = self.memory_counter % self.memory_size
        self.memory[idx, :] = np.hstack((h, m))

        self.memory_counter += 1

    def encode(self, h, m):
        # encoding the entry
        self.remember(h, m)
        # train the DNN every multiple steps

        if self.memory_counter % self.training_interval == 0:
            self.learn()

    # 2AM
    def learn(self):
        loss_item = []
        for model in self.model_set:
            # sample batch memory from all memory
            if self.memory_counter > self.memory_size:
                sample_index = np.random.choice(self.memory_size, size=self.batch_size)
            else:
                sample_index = np.random.choice(self.memory_counter, size=self.batch_size)
            batch_memory = self.memory[sample_index, :]

            h_train = torch.Tensor(batch_memory[:, 0: self.net[0]])
            m_train = torch.Tensor(batch_memory[:, self.net[0]:])

            # train the DNN

            optimizer = optim.Adam(model.parameters(), lr=self.lr, betas=(0.09, 0.999), weight_decay=0.0001)
            criterion = nn.BCELoss()  # 二元交叉熵
            model.train()
            optimizer.zero_grad()
            predict = model(h_train)
            loss = criterion(predict, m_train)
            loss.backward()
            optimizer.step()
            cost = loss.item()
            assert (cost > 0)
            loss_item.append(cost)
        avg_cost = sum(loss_item) / self.model_num
        self.cost_his.append(avg_cost)

    # 2AM
    def decode(self, h, k=1, mode='OP'):
        # to have batch dimension when feed into Tensor
        h = torch.Tensor(h[np.newaxis, :])
        result = []

        for model in self.model_set:
            model.eval()
            m_pred = model(h)
            m_pred = m_pred.detach().numpy()
            if mode == 'OP':
                result.extend(self.knm(m_pred[0], k))
            elif mode == 'KNN':
                result.extend(self.knn(m_pred[0], k))
            elif mode == 'OPN':
                result.extend(self.opn(m_pred[0], k))
            else:
                print("The action selection must be 'OP' or 'KNN' or 'OPN'")
        return result


    def knm(self, m, k=1):
        # return k order-preserving binary actions
        m_list = []
        # generate the ﬁrst binary ofﬂoading decision with respect to equation (8)
        m_list.append(1 * (m > 0.5))

        if k > 1:
            # generate the remaining K-1 binary ofﬂoading decisions with respect to equation (9)
            m_abs = abs(m - 0.5)
            idx_list = np.argsort(m_abs)[:k - 1]
            for i in range(k - 1):
                if m[idx_list[i]] > 0.5:
                    # set the \hat{x}_{t,(k-1)} to 0
                    m_list.append(1 * (m - m[idx_list[i]] > 0))
                else:
                    # set the \hat{x}_{t,(k-1)} to 1
                    m_list.append(1 * (m - m[idx_list[i]] >= 0))

        return m_list

    def opn(self, m, k=1):
        return self.knm(m, k) + self.knm(m + np.random.normal(0, 1, len(m)), k)

    def knn(self, m, k=1):
        # list all 2^N binary offloading actions
        if len(self.enumerate_actions) == 0:
            import itertools
            self.enumerate_actions = np.array(list(map(list, itertools.product([0, 1], repeat=self.net[0]))))

        # the 2-norm
        sqd = ((self.enumerate_actions - m) ** 2).sum(1)
        idx = np.argsort(sqd)
        return self.enumerate_actions[idx[:k]]

    def plot_cost(self):
        import matplotlib.pyplot as plt
        np.savetxt('csv/LossFunction-2AM.csv', self.cost_his, delimiter=',')
        plt.plot(np.arange(len(self.cost_his)) * self.training_interval, self.cost_his)
        plt.ylabel('Training Loss')
        plt.xlabel('Time Frames')
        plt.show()

class Model(nn.Module):

    def __init__(self, net):
        super(Model, self).__init__()
        self.net = net
        self.fc1 = nn.Linear(self.net[0], self.net[1])
        self.rl = nn.ReLU()
        self.fc2 = nn.Linear(self.net[1], self.net[2])
        self.fc3 = nn.Linear(self.net[2], self.net[3])

        self.sigmoid = nn.Sigmoid()

    def forward(self, state):
        x = self.rl(self.fc1(state))
        x = self.rl(self.fc2(x))
        x = self.fc3(x)
        x = self.sigmoid(x)
        return x



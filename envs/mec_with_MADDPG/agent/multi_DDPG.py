import random

import torch
import torch.optim as optim
import copy
import numpy as np
from collections import deque

# from torch.utils.tensorboard import SummaryWriter

from agent.agent import Agent
from agent.neural_network import Actor, Critic
from const import DEVICE_PER_ES, BUFFER_SIZE, LEARNING_RATE_ACTOR, LEARNING_RATE_CRITIC, GAMMA, BATCH_SIZE

DEVICE = device = torch.device("cuda:{}".format() if torch.cuda.is_available() else "cpu")


class MultiAgentDDPG(Agent):
    # 静态Critic 由所有实例化对象共享
    public_critic_local = None
    public_critic_target = None
    public_critic_batch_norm = True
    public_critic_initialize = True
    public_critic_hidden = [128, 64]

    def __init__(self, state_size, action_size, lr1=0.1, lr2=0.005, tau=0.01,
                 speed1=1, speed2=1, step=1, learning_time=1, batch_size=8,
                 prioritized=False, OUN_noise=True, batch_norm=True, clip=False, initialize=True, hidden=[255, 255]):
        super().__init__()
        # Initialize environment
        # state_size, action_size = env.observation_space.shape[0], env.action_space.shape[0]

        # Initialize some hyper parameters of agent
        self.lr1 = lr1
        self.lr2 = lr2
        self.tau = tau
        self.speed1 = speed1
        self.speed2 = speed2
        self.learning_time = learning_time
        self.state_size = state_size
        # print(self.state_size)
        self.action_size = action_size
        self.batch_size = batch_size
        self.prioritized = prioritized
        self.gamma = GAMMA
        self.step = step
        self.OUN_noise = OUN_noise
        self.batch_norm = batch_norm
        self.clip = clip
        self.initialize = initialize
        self.hidden = hidden

        # Initialize agent (networks, replyabuffer and noise)
        self.actor_local = Actor(self.state_size, self.action_size, self.batch_norm, initialize, hidden).to(device)
        self.actor_target = Actor(self.state_size, self.action_size, self.batch_norm, initialize, hidden).to(device)
        # self.critic_local = Critic(self.state_size, self.action_size, self.batchnorm, initialize, hidden).to(device)
        # self.critic_target = Critic(self.state_size, self.action_size, self.batchnorm, initialize, hidden).to(device)

        if MultiAgentDDPG.public_critic_local is None or MultiAgentDDPG.public_critic_target is None:
            raise Exception('发生一个错误 试图在实例化公共Critic之前实例化 Multi_DDPG\n'
                            '可能是因为你没有用 MultiAgentDDPG.create_instance() 进行实例化导致的\n')

        self.critic_local = MultiAgentDDPG.public_critic_local.to(device)
        self.critic_target = MultiAgentDDPG.public_critic_target.to(device)
        # self.Load_model_train()
        # self.actor_local.eval()
        # self.actor_target.eval()
        # self.critic_local.eval()
        # self.critic_target.eval()

        self.soft_update(self.actor_local, self.actor_target, 1)
        self.soft_update(self.critic_local, self.critic_target, 1)
        self.actor_optimizer = optim.Adam(self.actor_local.parameters(), lr=self.lr1)
        self.critic_optimizer = optim.Adam(self.critic_local.parameters(), lr=self.lr2)
        # if not self.prioritized:
        #     self.memory = ReplayBuffer(30)
        # else:
        #     self.memory = Proportion_Replay_Buffer(int(30), self.batch_size)
        self.memory = ReplayBuffer(BUFFER_SIZE)
        self.noise = OUNoise(action_size=self.action_size)




    @staticmethod
    def create_instance():
        # # [任务大小、密度、wd信号强度、wd负载] = DEVICE_PER_ES * 4
        # # 本地es负载 = 1
        # # 邻居es负载 = 2  ps.这里考虑的邻居ES 二选一 所以是 + 2
        # state_size = DEVICE_PER_ES * 4 + 1 + 2

        # 单es情况
        state_size = DEVICE_PER_ES * 4 + 1

        # 功率、cpu频率、转发概率
        action_size = DEVICE_PER_ES * 3
        if MultiAgentDDPG.public_critic_local is None:
            MultiAgentDDPG.public_critic_local = Critic(state_size,
                                                        action_size,
                                                        MultiAgentDDPG.public_critic_batch_norm,
                                                        MultiAgentDDPG.public_critic_initialize,
                                                        MultiAgentDDPG.public_critic_hidden).to(device)

        if MultiAgentDDPG.public_critic_target is None:
            MultiAgentDDPG.public_critic_target = Critic(state_size,
                                                         action_size,
                                                         MultiAgentDDPG.public_critic_batch_norm,
                                                         MultiAgentDDPG.public_critic_initialize,
                                                         MultiAgentDDPG.public_critic_hidden).to(device)

        instance = MultiAgentDDPG(state_size, action_size, lr1=LEARNING_RATE_ACTOR,
                                  lr2=LEARNING_RATE_CRITIC, batch_size=BATCH_SIZE)

        return instance

    def act(self, state, Noise=True):
        state = torch.tensor(state, dtype=torch.float).to(device).view(1, -1)
        self.actor_local.eval()
        with torch.no_grad():
            action = self.actor_local(state).detach().view(-1).cpu().numpy()
        # print(action)
        self.actor_local.train()
        if self.OUN_noise:
            noise = self.noise.sample()
        else:
            # noise = self.noise.sigma * np.random.random_sample(self.action_size)
            noise = 0.5 * np.random.standard_normal(self.action_size)
            noise = np.clip(noise, 0.1, 1)
        for i in range(len(action)):
            action[i] = action[i] * 0.5 + 0.5
        if Noise:
            action += noise
        action = np.clip(action, 0, 1)
        # print("action",action)
        return action


    def learn(self):

        # if not self.prioritized:
        #     experiences = self.memory.sample(self.batch_size)
        #     states, actions, rewards, next_states, dones = experiences
        #     w = torch.ones(actions.size())
        #     w = w.to(device)
        # else:
        #     index_set, states, actions, rewards, next_states, dones, probs = self.memory.sample(self.batch_size)
        #     w = 1 / float(len(self.memory)) / probs
        #     w = w / torch.max(w)
        #     w = w.to(device)
        experiences = self.memory.sample(self.batch_size)
        states, actions, rewards, next_states, dones = experiences
        w = torch.ones(actions.size())
        w = w.to(device)

        with torch.no_grad():
            expected_rewards = rewards + (1 - dones) * self.gamma * self.critic_target(next_states,
                                                                                       self.actor_target(next_states))

        for _ in range(self.speed1):
            observed_rewards = self.critic_local(states, actions)
            deltas = expected_rewards - observed_rewards
            L = (deltas.pow(2)).mean()
            self.critic_optimizer.zero_grad()

            L.backward()
            if self.clip:
                torch.nn.utils.clip_grad_norm_(self.critic_local.parameters(), 1)
            self.critic_optimizer.step()

        for _ in range(self.speed2):
            L = - (w * self.critic_local(states, self.actor_local(states))).mean()
            self.actor_optimizer.zero_grad()
            L.backward()

            self.loss_list.append(L.item())

            if self.clip:
                torch.nn.utils.clip_grad_norm_(self.actor_local.parameters(), 1)
            self.actor_optimizer.step()

        # if self.prioritized:
        #     deltas = np.abs(self.critic_local(states, self.actor_local(states)).detach().cpu().numpy().reshape(-1))
        #     # deltas = np.abs(deltas.detach().cpu().numpy().reshape(-1))
        #     for i in range(self.batch_size):
        #         self.memory.insert(deltas[i], index_set[i])

        self.soft_update(self.actor_local, self.actor_target, self.tau)
        self.soft_update(self.critic_local, self.critic_target, self.tau)

    def Save_model(self):
        torch.save(self.actor_local.state_dict(), 'network/actor.pkl')
        torch.save(self.actor_target.state_dict(), 'network/actor_target.pkl')
        torch.save(self.critic_local.state_dict(), 'network/critic_local.pkl')
        torch.save(self.critic_target.state_dict(), 'network/critic_target.pkl')

        print("save")

    def Load_model(self):
        self.actor_local.load_state_dict(torch.load('network/actor.pkl'))
        self.actor_target.load_state_dict(torch.load('network/actor_target.pkl'))
        self.critic_local.load_state_dict(torch.load('network/critic_local.pkl'))
        self.critic_target.load_state_dict(torch.load('network/critic_target.pkl'))

        print("load")

    def Load_model_train(self):
        self.actor_local.load_state_dict(torch.load('network_1/actor.pkl'))
        self.actor_target.load_state_dict(torch.load('network_1/actor_target.pkl'))
        self.critic_local.load_state_dict(torch.load('network_1/critic_local.pkl'))
        self.critic_target.load_state_dict(torch.load('network_1/critic_target.pkl'))

        print("load")


    def soft_update(self, local_model, target_model, tau):
        for local_layer, target_layer in zip(local_model.modules(), target_model.modules()):
            for local_parameter, target_parameter in zip(local_layer.parameters(), target_layer.parameters()):
                target_parameter.data.copy_(tau * local_parameter.data + (1 - tau) * target_parameter.data)
            try:
                target_layer.running_mean = tau * local_layer.running_mean + (1 - tau) * target_layer.running_mean
                target_layer.running_var = tau * local_layer.running_var + (1 - tau) * target_layer.running_var

            except:
                None

    def remember(self, state, action, reward, next_state, done):
        self.memory.remember(state, action, reward, next_state, done)



class OUNoise:

    def __init__(self, action_size, mu=0, theta=0.15, sigma=0.3):
        self.action_size = action_size
        self.mu = mu * np.ones(action_size)
        self.theta = theta
        self.sigma = sigma
        self.reset()

    def reset(self):
        self.state = copy.copy(self.mu)

    def sample(self):
        x = self.state
        dx = self.theta * (self.mu - x) + self.sigma * np.random.uniform(size=self.action_size)
        self.state = x + dx
        return self.state


class ReplayBuffer:

    def __init__(self, maxlen):
        self.maxlen = maxlen
        self.memory = deque(maxlen=maxlen)

    def remember(self, state, action, reward, next_state, done):
        self.memory.append((state, action, reward, next_state, done))

    def sample(self, batchsize):
        experiences = random.sample(self.memory, k=batchsize)

        states = torch.from_numpy(np.vstack([e[0] for e in experiences])).float().to(device)
        actions = torch.from_numpy(np.vstack([e[1] for e in experiences])).float().to(device)
        rewards = torch.from_numpy(np.vstack([e[2] for e in experiences])).float().to(device)
        next_states = torch.from_numpy(np.vstack([e[3] for e in experiences])).float().to(device)
        dones = torch.from_numpy(np.vstack([e[4] for e in experiences]).astype(np.uint8)).float().to(device)
        return states, actions, rewards, next_states, dones

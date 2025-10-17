import time

import numpy as np

from agent.agent import env_log
from agent.multi_agent_mgr.pre_cache import PreCache
from const import *
from env.task import Task
from env.transmit_env_tmp import get_global_rayleigh, updata_off_datarate
from utils import compute_energy


class MultiAgentMgrES:
    def __init__(self):
        self.multi_agent = []
        self.wd_list = []
        self.es_list = []
        self.multi_agent_loss = []
        self.precache_list: list[PreCache] = []
        self.training_interval = TRAIN_INTERVAL

    def multi_agent_act(self, t_step, states):
        '''

        :param idx:
        :param states:
        :return:  pre_action_np_list:agent的原始输出 用于训练阶段的输入
                  result决策 包含功率 cpu 是否本地计算 转发决策
                                                    其中 转发决策-forwarding_target:
                                                            包含None的数组 描述ES转发位置 None为不转发
        '''
        N = DEVICE_PER_ES
        power_list = []
        cpu_list = []
        binary_list = []
        forwarding_list = []
        pre_action_np_list = []
        idx = 0
        for (agent, state) in zip(self.multi_agent, states):
            # [功率、cpu、ES转发概率] 的原始动作
            pre_action_np = agent.act(state)
            pre_action_np_list.append(pre_action_np)

            # partial_observ_wd: 当前智能体所能观测的WD list
            partial_observ_wd = self.wd_list[idx * DEVICE_PER_ES: (idx + 1) * DEVICE_PER_ES]

            power_r_np = pre_action_np[:N]  # 功率
            cpu_r_np = pre_action_np[N:2 * N]  # cpu
            forwarding_p_np = pre_action_np[2 * N:]  # ES转发概率

            if np.isnan(power_r_np).any():
                raise Exception

            # 根据资源分配 进行二次转换 得到二进制卸载决策 即是否本地计算
            binary_decision = self._binary_decision(power_r_np, cpu_r_np, partial_observ_wd, idx)

            # 根据ES转发概率 是否转发
            forward_decision = self.generate_forwarding_binary(forwarding_p_np)
            # 转发至负载小的ES
            chose_es_idx_list = self.chose_ES(t_step)

            # 转发目的地
            forwarding_target = []
            # 有了是否本地计算、是否转发 以及如果转发 转发至哪个ES
            # 根据上述内容 得到一个决策 用于表示 [功率、cpu、 是否卸载、转发目的地] 的策略动作 然后输出
            #                                                       |- 如果不转发 转发目的地为None

            for i in range(len(binary_decision)):

                decision = binary_decision[i]
                forwarding = forward_decision[i]
                # 卸载 且转发
                if decision == 0 and forwarding == 1:
                    # wd = self.wd_list[i]
                    wd = partial_observ_wd[i]
                    target = chose_es_idx_list[wd.es_idx - 1]
                    forwarding_target.append(target)

                else:
                    forwarding_target.append(None)
            #                功率            cpu      二进制决策是否本地计算     转发与否 以及目的地 不转发则为None
            power_list.extend(power_r_np)
            cpu_list.extend(cpu_r_np)
            binary_list.extend(binary_decision)
            forwarding_list.extend(forwarding_target)

            idx += 1

        result = np.concatenate(
            [np.array(power_list), np.array(cpu_list), np.array(binary_list), np.array(forwarding_list)])


        return pre_action_np_list, result

    def remember(self, states, actions, rewards, next_states, done=0):
        '''
        :param states: 1 x ES_NUM
        :param actions: 1 x ES_NUM
        :param rewards:  1 x ES_NUM
        :param next_states: 1 x ES_NUM
        :return:
        '''
        for (agent, state, action, reward, next_state) \
                in zip(self.multi_agent, states, actions, rewards, next_states):
            # 记录
            agent.remember(state, action, reward, next_state, done)
            # agent.remember(state, action, avg_reward, next_state, done)


    def learn(self):
        agent = self.multi_agent[0]

        if agent.batch_size >= len(agent.memory.memory):
            return

        loss_list = []
        for agent in self.multi_agent:
            agent.learn()
            loss_list.append(agent.loss_list[-1])

        avg_loss = sum(loss_list) / len(loss_list)

        self.multi_agent_loss.append(avg_loss)

    def chose_ES(self, idx):
        '''
        根据当前时刻 idx 每个ES如果要转发的话 各自往负载最低的邻居节点转发
        :param idx: 第几个loop 同时也是第几个t
        :return: 各个ES转发的目的ES的idx
        '''


        if ES_NUM == 1:
            return [None]

        chose_es_idx_list = []
        for i in range(len(self.es_list)):
            # local_ES = self.es_list[i]

            best_neighbor_ES = None

            # 观测邻居ES负载 选择小的
            for j in range(len(self.es_list)):
                forwarding_ES = self.es_list[j]
                # 不能转发至自身
                if i == j:
                    continue

                # 选择最好的ES
                if ES_LINK_METRIX[i][j] == 1:
                    if best_neighbor_ES is None:
                        best_neighbor_ES = forwarding_ES

                    if best_neighbor_ES.load_status(idx) > forwarding_ES.load_status(idx):
                        best_neighbor_ES = forwarding_ES

            chose_es_idx_list.append(best_neighbor_ES.idx)

        return chose_es_idx_list

    def _binary_decision(self, power_rate_np, cpu_rate_np, partial_observ_wd, idx):
        # 最小执行延迟
        # 即: 选rate较大的一侧

        # # 随机卸载
        #     # binary_decisions = np.random.randint(2, size=len(cpu_rate_np))
        #     # return binary_decisions
        #     # 完全卸载
        #     binary_decisions = np.random.randint(1, size=len(cpu_rate_np))
        #     return binary_decisions

        # 部分观测到的WD 和瑞丽
        rayleigh = get_global_rayleigh()
        # partial_observ_wd = self.wd_list[idx * DEVICE_PER_ES: (idx + 1) * DEVICE_PER_ES]

        partial_observ_rayleigh = rayleigh[0][idx * DEVICE_PER_ES: (idx + 1) * DEVICE_PER_ES]
        partial_observ_rayleigh = np.array([partial_observ_rayleigh])

        power_np = power_rate_np * MAX_POWER
        cpu_np = cpu_rate_np * WD_MAX_CPU_F
        decisions = []

        # 计算传输速率
        ts_rate_np = updata_off_datarate(partial_observ_wd,
                                         rayleigh=partial_observ_rayleigh,
                                         transmit_power=power_np)[0]
        # for (ts_rate, cpu) in zip(ts_rate_np, cpu_np):
        for i in range(len(cpu_np)):
            ts_rate = ts_rate_np[i]
            cpu = cpu_np[i]
            # 单位时间能计算的bit数
            cpu_rate = cpu / TASK_DENSE
            # cpu_rate = cpu

            ts_rate = ts_rate
            cpu_rate = cpu_rate
            # 是否本地计算 1 是 0 否

            # print(f'cpu_rate - ts_rate : {cpu_rate - ts_rate}\n'
            #       f'cpu_rate : {cpu_rate},   ts_rate: {ts_rate}')
            if cpu_rate >= ts_rate:
                decisions.append(1)
                # raise Exception
            else:
                # '''decisions.append(0)'''
                # decisions.append(1)
                decisions.append(0)
        binary_decisions = np.array(decisions)
        return binary_decisions

    def generate_forwarding_binary(self, probabilities):
        '''
        根据概率决定ES是否转发至其他ES
        :param probabilities:
        :return: 二进制决策 是否转发 1 是 0 否
        '''
        # 生成随机数数组，根据概率数组
        random_numbers = np.random.rand(len(probabilities))
        # 根据概率数组生成二进制数组
        binary_array = (random_numbers < probabilities).astype(int)
        return binary_array

    def plot_cost(self):
        loss_item = self.multi_agent_loss
        training_interval = self.training_interval
        import matplotlib.pyplot as plt
        np.savetxt(f'csv_log/loss_{time.time()}.csv', loss_item, delimiter=',')
        plt.plot(np.arange(len(loss_item)) * training_interval, loss_item)
        plt.ylabel('Training Loss')
        plt.xlabel('Time Frames')
        plt.savefig(f'csv_log/loss_{time.time()}.png')
        plt.show()

    def pre_cache(self, states, actions, tasks, next_states):
        '''
        预缓存  策略对应的任务不是立刻有结果的 等到有结果后在进行reward的计算

        然后对满足的进行reward计算并调用remember
        rewards: 1 x ES_NUM
        :param states: 1 x ES_NUM
        :param actions: 1 x ES_NUM
        :param tasks:  ES_NUM x DEVICE_PER_ES_NUM
        :param next_states: 1 x ES_NUM

        :return:
        '''
        self.precache_list.append(PreCache(states, actions, tasks, next_states))
        self._pre_cache_reward()

    def _pre_cache_reward(self):
        print('================reward相关======================')
        while True:
            if self._turn_cache2reward():
                continue
            else:
                print('===============================================')
                return

    def _turn_cache2reward(self):
        '''
        如果最老的一个reward计算出来了 则return true
        :return:
        '''
        pre_cache = self.precache_list[0]

        is_pre_cache_task_finished = True

        # 所有task是否完成或丢弃
        for task in pre_cache.tasks:
            if task.status == 2:
                is_pre_cache_task_finished = False

        if is_pre_cache_task_finished:
            self.precache_list.remove(pre_cache)
            rewards = []

            _avg_sum_delay = 0
            _avg_sum_energy = 0
            _sum_size = sum(task.size for task in pre_cache.tasks)
            for i in range(ES_NUM):
                reward, avg_delay, avg_energy = self._get_reward(
                    pre_cache.tasks[i * DEVICE_PER_ES: (i + 1) * DEVICE_PER_ES])
                _avg_sum_delay += avg_delay
                _avg_sum_energy += avg_energy

                rewards.append(reward)

            env_log.add_event(step=pre_cache.tasks[-2].idx // (ES_NUM * DEVICE_PER_ES),
                              rewards=rewards,
                              avg_energy=_avg_sum_delay / ES_NUM,
                              avg_delay=_avg_sum_energy / ES_NUM,
                              )


            self.remember(pre_cache.states, pre_cache.actions, rewards, pre_cache.next_states)


        else:
            return False
        return True

    # def _pre_cache_reward(self):
    #
    #     for pre_cache in self.precache_list:
    #         is_pre_cache_task_finished = True
    #
    #         # 所有task是否完成或丢弃
    #         for task in pre_cache.tasks:
    #             if task.status == 2:
    #                 is_pre_cache_task_finished = False
    #
    #         if is_pre_cache_task_finished:
    #             self.precache_list.remove(pre_cache)
    #             rewards = []
    #             print('================reward相关======================')
    #
    #             _avg_sum_delay = 0
    #             _avg_sum_energy = 0
    #             _sum_size = sum(task.size for task in pre_cache.tasks)
    #             for i in range(ES_NUM):
    #
    #
    #                 reward, avg_delay, avg_energy = self._get_reward(
    #                     pre_cache.tasks[i * DEVICE_PER_ES : (i + 1) * DEVICE_PER_ES])
    #                 _avg_sum_delay += avg_delay
    #                 _avg_sum_energy += avg_energy
    #
    #                 rewards.append(reward)
    #
    #             env_log.add_event(step= pre_cache.tasks[-2].idx // (ES_NUM *DEVICE_PER_ES ) ,
    #                               rewards = rewards,
    #                               avg_energy = _avg_sum_delay / ES_NUM,
    #                               avg_delay = _avg_sum_energy / ES_NUM,
    #                               )
    #             print('===============================================')
    #             self.remember(pre_cache.states, pre_cache.actions, rewards, pre_cache.next_states)

    def _get_reward(self, tasks: list[Task]):
        np.set_printoptions(suppress=True)

        delay_sum = 0
        energy_sum = 0
        task_num = 0
        drop_num = 0
        for task in tasks:
            if task.status == 0:
                task_num += 1
                delay_sum += task.total_delay
                energy = compute_energy(task)
                energy_sum += energy
            if task.status == 1:
                drop_num += 1

        avg_delay = delay_sum / task_num
        avg_energy = energy_sum / task_num
        drop_rate = drop_num / len(tasks)

        # reward = - avg_delay * REWARD_WEIGHT_SCALE - avg_energy * (1 - REWARD_WEIGHT_SCALE)
        # reward = - avg_energy
        reward = MAX_POWER - avg_energy
        # print(f' avg_delay:{avg_delay} , avg_energy: {avg_energy}, drop_rate: {drop_rate}')
        # print(f'    reward: {reward}    ')

        return reward, avg_delay, avg_energy



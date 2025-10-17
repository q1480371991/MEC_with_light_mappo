import numpy as np

from envs.mec_with_MADDPG.const import DEVICE_PER_ES, ES_NUM, edge_off_band_width, noise_dBm, ES_CPU_F, WD_MAX_CPU_F, \
    MAX_POWER, kappa, LAMDA
from envs.mec_with_MADDPG.env.env import Env


class EnvCore(object):
    """
    # 环境中的智能体
    """

    def __init__(self):
        self.device_per_es = DEVICE_PER_ES
        self.agent_num = self.device_per_es[
                             0] * ES_NUM  # 设置智能体(小飞机)的个数，这里设置为两个 # set the number of agents(aircrafts), here set to two
        #               last_time_(dense/size/wd_load) + gain + es_loaded
        self.obs_dim = 3 * self.device_per_es[0] * ES_NUM + 2  # 设置智能体的观测维度 # set the observation dimension of agents
        # self.obs_dim = 5
        self.action_dim = ES_NUM + 1  # 设置智能体的动作维度，这里假定为一个五个维度的 # set the action dimension of agents, here set to a five-dimensional
        self.init_obs_dim = self.device_per_es[0]
        self.env = Env(lamda=LAMDA, wd_number=self.device_per_es[0] * ES_NUM)

        self.last_time_t_size = np.zeros(DEVICE_PER_ES[0])
        self.last_time_t_dense = np.zeros(DEVICE_PER_ES[0])
        self.last_time_wd_loaded = np.zeros(DEVICE_PER_ES[0])

    def reset(self):
        """
        # self.agent_num设定为2个智能体时，返回值为一个list，每个list里面为一个shape = (self.obs_dim, )的观测数据
        # When self.agent_num is set to 2 agents, the return value is a list, each list contains a shape = (self.obs_dim, ) observation data
        ps. 这里决定了 首个 episode 的环境状态 sub_agent_obs
        """
        # states = self.env.get_state()
        # sub_agent_obs = self.splitting_state(states)

        # if self.env is None:
        #     self.env = Env(lamda=LAMDA, wd_number=DEVICE_PER_ES * ES_NUM)
        # else:
        #     # self.env.time_step += 5000
        #     # self.env.set_action()
        #     for i in range(5000):
        #         self.env._update_queue_env(self.env.time_step + i)

        size, dense, gain, wd_loaded, es_loaded = self.get_sub_state()

        sub_agent_obs = []
        for i in range(self.agent_num):
            obs = self.concatenate_state(i, (size, dense, gain, wd_loaded, es_loaded))
            sub_agent_obs.append(obs)
        return sub_agent_obs

    def step(self, ppo_actions):
        """
        # self.agent_num设定为2个智能体时，actions的输入为一个2纬的list，每个list里面为一个shape = (self.action_dim, )的动作数据
        # 默认参数情况下，输入为一个list，里面含有两个元素，因为动作维度为5，所里每个元素shape = (5, )
        # When self.agent_num is set to 2 agents, the input of actions is a 2-dimensional list, each list contains a shape = (self.action_dim, ) action data
        # The default parameter situation is to input a list with two elements, because the action dimension is 5, so each element shape = (5, )
        """
        size, dense, gain, wd_loaded, es_loaded = self.get_sub_state()

        sub_agent_obs = []
        sub_agent_reward = []
        sub_agent_done = []
        sub_agent_info = []


        binary_actions = self.binary_action(ppo_actions)

        # 完全卸载
        # binary_actions = np.zeros(DEVICE_PER_ES[0])
        # 完全本地计算
        # binary_actions = np.ones(DEVICE_PER_ES[0])
        # 随机卸载
        # binary_actions = np.random.randint(2, size=DEVICE_PER_ES[0])

        # actions = self.solve_convex_func_cvxpy(binary_actions, size, dense, gain)
        actions = self.result_allocation(binary_actions, size, dense, gain)

        # print('队列长度情况如下')
        # for es in self.env.es_list:
        #     print(f'ES {es.idx} len: {len(es.p_queue)}')
        # for wd in self.env.wd_list:
        #     print(f'wd {wd.idx} , len : {len(wd.p_queue)}')
        # print()

        tasks = self.env.set_action(actions)

        for i in range(self.agent_num):
            # obs = np.concatenate(
            #     size[i],
            #     dense[i],
            #     gain[i],
            #     wd_loaded[i],
            #     es_loaded
            # )
            # 每个agent观察到的部分状态 : agent的任务大小、密度、信道增益、所有WD的负载情况、ES的负载情况
            obs = self.concatenate_state(i, (size, dense, gain, wd_loaded, es_loaded))
            # obs = np.concatenate(
            #     [size,
            #      dense,
            #      gain[i: i + 1],
            #      wd_loaded,
            #      np.array([es_loaded])],
            #     axis=0
            # )
            task = tasks[i]

            sub_agent_obs.append(obs)
            sub_agent_reward.append([task])
            sub_agent_done.append(False)
            sub_agent_info.append({})
        # '''
        #             ============================================
        #             ===============用户增加=================
        #             ============================================
        # '''
        # # if self.env.time_step == 100:
        # #     self.env.wd_coming(3)
        # #     self.agent_num += 3
        # '''
        #             ============================================
        #             ===============用户增加=================
        #             ============================================
        # '''

        return [sub_agent_obs, sub_agent_reward, sub_agent_done, sub_agent_info]

    def concatenate_state(self, i, data):

        size, dense, gain, wd_loaded, es_loaded = data

        # 每个agent观察到的部分状态 : agent的任务大小、密度、信道增益、所有WD的负载情况、ES的负载情况
        # obs = np.concatenate(
        #     [size,
        #      dense,
        #      gain[i: i + 1],
        #      wd_loaded,
        #      np.array([es_loaded])],
        #     axis=0
        # )
        if len(size) < self.init_obs_dim:
            pass

        _size = self.last_time_t_size.copy()
        _dense = self.last_time_t_dense.copy()
        _wd_loaded = self.last_time_wd_loaded.copy()

        _wd_loaded[i:i + 1] = wd_loaded[i:i + 1]
        _size[i:i + 1] = size[i: i + 1]
        _dense[i:i + 1] = dense[i: i + 1]
        # obs = np.concatenate(
        #     [
        #         self.last_time_t_size,
        #         self.last_time_t_dense,
        #         gain[i: i + 1],
        #         self.last_time_wd_loaded,
        #         np.array([es_loaded])
        #     ],
        #     axis=0
        # )
        obs = np.concatenate(
            [
                _size,
                _dense,
                gain[i: i + 1],
                _wd_loaded,
                np.array([es_loaded])
            ],
            axis=0
        )

        # 每个agent观察到的部分状态 : agent的任务大小、密度、信道增益、本地WD的负载情况、ES的负载情况
        # obs = np.concatenate(
        #         [size[i: i + 1],
        #          dense[i: i + 1],
        #          gain[i: i + 1],
        #          wd_loaded[i: i + 1],
        #          np.array([es_loaded])],
        #         axis=0
        #     )

        self.last_time_t_size = size
        self.last_time_t_dense = dense
        self.last_time_wd_loaded = wd_loaded
        return obs

    def get_sub_state(self):
        global_obs = self.env.get_state()[0]
        # 任务大小
        size = global_obs[0:self.device_per_es[0]]
        # 密度
        dense = global_obs[self.device_per_es[0]: self.device_per_es[0] * 2]
        # wd信道增益
        gain = global_obs[self.device_per_es[0] * 2: self.device_per_es[0] * 3]
        # wd负载
        wd_loaded = global_obs[self.device_per_es[0] * 3: self.device_per_es[0] * 4]
        # ES负载
        es_loaded = global_obs[-1]

        return size, dense, gain, wd_loaded, es_loaded

    def binary_action(self, ppo_actions):
        action = []
        for ppo_a in ppo_actions:
            idx = np.where(ppo_a == 1)[0].item()
            action.append(idx)
        action = np.array(action)
        return action

    def result_allocation(self, action, size, dense, gain):

        # Define the number of nodes
        agent_num = len(size)
        # offloading decision

        local_compute_idx = np.array([i for i, x in enumerate(action) if x == 1])
        edge_compute_idx = np.array([i for i, x in enumerate(action) if x == 0])
        result = np.zeros(2 * agent_num)
        # 本地计算
        frequent_local = np.ones(len(local_compute_idx))
        for i in range(len(local_compute_idx)):
            idx = local_compute_idx[i]
            f0 = min(size[idx] * dense[idx], WD_MAX_CPU_F)
            frequent_local[i] = f0
            # frequent_local[i] = WD_MAX_CPU_F

            if f0 == 0 and size[idx] != 0:
                raise Exception

        power = self.game(edge_compute_idx, size, dense, gain)

        # 资源分配的百分比
        if len(frequent_local) != 0:
            result[local_compute_idx + len(action)] = frequent_local / WD_MAX_CPU_F
        if len(power) != 0:
            result[edge_compute_idx] = power

        redirect = [None] * agent_num
        redirect = np.array(redirect)
        result = np.concatenate((result, action, redirect))

        # [[P] , [fi], [offloading], [None](ps. 转发)]

        return result

    # 轮流迭代直到稳定为止
    # 并没有达到预期效果 迭代情况取决于功率P初始值
    # 当P = np.ones(_len) * MAX_POWER 时，迭代结果为 P == MAX_POWER
    def game(self, edge_compute, size, dense, gain):
        # _len = len(edge_compute)
        # if _len == 0:
        #     return []
        # size = size[edge_compute]
        # dense = dense[edge_compute]
        # gain = gain[edge_compute]
        #
        # W = edge_off_band_width  # 带宽
        # N0 = 10 ** ((noise_dBm - 30) / 10) * edge_off_band_width  # 噪音
        # f_edge = ES_CPU_F  # Server computing capacity
        #
        # P = np.ones(_len) * MAX_POWER
        #
        # size_p_dense = size * dense
        # trans_rate = np.zeros(_len)
        #
        # for idx in range(_len):
        #     trans_rate[idx] = W * np.log2(1 + P[idx] * gain[idx] / (N0 + np.sum(gain * P) - gain[idx] * P[idx]))
        #
        # tmp_trans_rate = trans_rate
        # pre_time_consumption = size_p_dense / f_edge + size / trans_rate
        # pre_energy_consumption = P * (size / trans_rate)
        # #  能耗 x 时间
        # pre_optim_func = np.mean(pre_time_consumption * pre_energy_consumption)
        #
        # while True:
        #     stable = True
        #     # 固定其他WD参数，依次更改功率增加或减少 直到稳定
        #     for idx in range(_len):
        #         # 减少功率
        #         tmp_trans_rate[idx] = W * np.log2(
        #             1 + max(P[idx] - 0.001, 0.00000000000001) * gain[idx] / (N0 + np.sum(gain * P) - gain[idx] * P[idx]))
        #
        #         # 全局函数
        #         time_consumption = size_p_dense / f_edge + size / tmp_trans_rate
        #         energy_consumption = P * (size / tmp_trans_rate)
        #
        #         optim_func = np.mean(time_consumption * energy_consumption)
        #
        #         # 当前的策略和先前的策略比较 当前策略时间x能耗更小 则更新 并且还不稳定(stable) 继续迭代
        #         if optim_func < pre_optim_func:
        #             pre_optim_func = optim_func
        #             stable = False
        #             P[idx] = max(P[idx] - 0.001, 0)
        #             continue
        #
        #         # 增加功率
        #         tmp_trans_rate[idx] = W * np.log2(
        #             1 + min(P[idx] + 0.001, MAX_POWER) * gain[idx] / (N0 + np.sum(gain * P) - gain[idx] * P[idx]))
        #
        #         # 全局函数
        #         time_consumption = size_p_dense / f_edge + size / tmp_trans_rate
        #         energy_consumption = P * (size / tmp_trans_rate)
        #
        #         optim_func = np.mean(time_consumption * energy_consumption)
        #
        #         # 当前的策略和先前的策略比较 当前策略时间x能耗更小 则更新 并且还不稳定(stable) 继续迭代
        #         if optim_func < pre_optim_func:
        #             pre_optim_func = optim_func
        #             stable = False
        #             P[idx] = min(P[idx] + 0.001, MAX_POWER)
        #
        #     if stable:
        #         break
        # result = P / MAX_POWER
        # if (result > 1).any():
        #     raise Exception
        # if np.sum(result) == 0:
        #     raise Exception

        result = edge_compute.copy()
        result[:] = 1
        return result

# if __name__ == '__main__':
#     env = EnvCore()
#     for i in range(10000):
#         env.step(None)

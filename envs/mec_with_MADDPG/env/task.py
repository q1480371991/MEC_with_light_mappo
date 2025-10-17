import math

import numpy as np

from envs.mec_with_MADDPG.const import LIFE_TIME, DEVICE_PER_ES, SHARE_WEIGHT, TASK_SIZE_RANGE, TASK_DENSE_RANGE
from envs.mec_with_MADDPG.utils import compute_energy


class Task:
    def __init__(self, idx, wd_idx, task_size, task_dense, gen_time_step):
        '''
        self.idx                    任务索引
        self.wd_idx                 哪个设备生成的
        self.es_idx                 如果是ES2ES转发 则有ES id 表明是哪个ES处理 不转发则为None
        self.size                   任务大小 单位 ：bit
        self.dense                  任务密度
        self.general_time_step      在第几个时间帧生成的
        self.entry_queue_time       在具体第x.xx秒 进入的等待处理队列
        self.queue_wait             队列等待时间
        self.compute_delay          处理时间 包括本地计算或ES计算            可以用于计算本地能耗
        self.trans_delay            传输时间                            用于计算传输能耗
        self.total_delay            总计完成时间 = 等待时间 + 处理时间 [+ 传输时间]
        self.status                 任务状态 完成/丢弃/其他 0:complete 1:drop 2:other
        self.rate                   任务计算速率 size/compute_delay
        self.trans_power            传输功率
        self._allocated_cpu_f       如果是本地计算 则需要
        self.task_list              同一个时间的所有任务 包含self
        '''
        self.idx: int = idx
        self.wd_idx: int = wd_idx
        self.es_idx = None
        self.size: int = task_size * (10 ** 6) #self.size 单位 ：bit
        self.dense: int = task_dense
        self.general_time_step: int = int(gen_time_step)
        self.entry_queue_time: float = None
        self.queue_wait: float = None
        self.compute_delay: float = None
        self.trans_delay: float = None
        self.total_delay: float = None
        self.status: int = 2  # 0:complete 1:drop 2:other
        self.life_time = LIFE_TIME
        self.rate = None
        self.mec2mec_delay = 0
        self.trans_power = None  # 边缘计算需要
        self._allocated_cpu_f = None  # 本地计算时需要
        self.task_list = []

    def __str__(self):
        return (f"Task(idx={self.idx}, wd_idx={self.wd_idx}, size={self.size}, dense={self.dense}, \n"
                f"general_time_step={self.general_time_step}, entry_queue_time={self.entry_queue_time}, \n"
                f"queue_wait={self.queue_wait}, compute_delay={self.compute_delay}, trans_delay={self.trans_delay}, \n"
                f"total_delay={self.total_delay}, status={self.status}, rate={self.rate}, life_time={self.life_time})\n")

    def set_trans_delay(self, delay):
        self.trans_delay = delay

    def set_allocated_cpu(self, cpu_f):
        if cpu_f > 4 * 10 ** 9:
            raise Exception
        self._allocated_cpu_f = cpu_f
        if self.dense * self.size == 0:
            self.compute_delay = 0
        else:
            self.compute_delay = self.dense * self.size / float(cpu_f)
        if self.compute_delay < 0:
            raise Exception

    # def computing_time_cost(self, cpu_f):
    #     delay = self.dense * self.size / float(cpu_f)
    #     return delay

    def get_cpu_f(self):
        return self._allocated_cpu_f

    # 完成时间 = 等待时间 + 处理时间 [+ 传输时间]
    # 等待时间 = 上一次任务在队列中占用的总时间 - 两次任务到达队列时间帧的差值
    def complete_time_cost(self, last_tsk_q_delay=None,
                           lst_tsk_cmp_entry_que_step=None):
        '''
        计算预期的完成时间 顺便更新所需的队列时间
        :param last_tsk_q_delay: 上一个任务队列占用时间
        :param lst_tsk_cmp_entry_que_step: 上一个任务进入队列时间
        :return:
        '''
        # 计算队列等待时间
        if last_tsk_q_delay is None:
            self.queue_wait = 0
        else:
            _ = self.entry_queue_time - lst_tsk_cmp_entry_que_step
            if _ < 0:
                print()
                print(f'task gen in wd : {self.wd_idx}')
                print(f'entry_time : {self.entry_queue_time}, lst_tsk_entry_time: {lst_tsk_cmp_entry_que_step}')
                print()
                raise Exception
            self.queue_wait = max(last_tsk_q_delay - _, 0)

        # 计算完成所需的时间
        time_cost = self.queue_wait + self.compute_delay
        if self.trans_delay:
            time_cost = self.trans_delay + time_cost

        self.total_delay = time_cost
        if self.size != 0 and self.total_delay == 0:
            raise Exception
        if math.isnan(self.total_delay):
            raise Exception
        return time_cost

    # # 第i帧到达 耗时为t的任务 在 i + t - 1时刻完成
    # # i + t时刻 下一个任务开始执行/到达
    # def finished_time_step(self):
    #     finished_step = self.general_time_step + self.total_delay - 1
    #     return finished_step

    def compute_rate(self):
        return self.size / self.total_delay

    def is_finished(self, now):
        if self.total_delay is None:
            print('total_delay is none')
            return

        # 在第几个时间帧结束
        # 向上取整 例如0.371s 在0~1秒中 也就是1秒内 在第1个时间帧中
        # 在第i秒内进入队列 处理n秒 第i + n -1 秒完成
        end_time_step = self.general_time_step + self.total_delay
        end_time_step = math.ceil(end_time_step)

        # 到达该任务结束时间
        if now == end_time_step:
            self.status = 0
            return True
        # print(f'任务:{self.idx},还未结束 预计将在:{end_time_step} 时刻结束 现在是 :{now}')
        # 任务还未结束或抛弃
        return False

    def is_drop(self):
        if self.total_delay > self.life_time:
            self.status = 1
            return True

        return False

    def get_energy(self):
        energy = compute_energy(self)
        return energy

    def get_reward(self):
        # 传输能耗大于本地计算能耗
        # energy = compute_energy(self)

        if self.status == 1:
            delay = self.life_time
        else:
            if self.total_delay is None:
                raise Exception
            delay = self.total_delay
        reward = - delay
        return reward, delay

    '''
        1. 很有效果的共享方案 对于其他智能体，在线卸载往其他所有task进行奖励的share
    '''
    def get_share_reward(self):
        reward = 0
        if self.status == 1:
            delay = self.life_time
        else:
            if self.total_delay is None:
                raise Exception
            delay = self.total_delay

        i = 0
        for t in self.task_list:
            if t is not self:
                # if t.status ==
                if self.trans_power is not None:
                    reward += t.get_reward()[0] * SHARE_WEIGHT
                # reward += t.get_reward()[0] * SHARE_WEIGHT
                i += 1

        reward += self.get_reward()[0] * (1 - SHARE_WEIGHT)

        return reward, delay

    '''
        2. 比较有效果的共享方案 所有在线卸载互相share奖励 本地计算不share奖励
    '''
    # def get_share_reward(self):
    #     reward = 0
    #     if self.status == 1:
    #         delay = self.life_time
    #     else:
    #         if self.total_delay is None:
    #             raise Exception
    #         delay = self.total_delay
    #
    #     if self.trans_power is not None:
    #         for t in self.task_list:
    #             if t is not self:
    #                 if t.trans_power is not None:
    #                     reward += t.get_reward()[0] * SHARE_WEIGHT
    #
    #         reward += self.get_reward()[0] * (1 - SHARE_WEIGHT)
    #     else:
    #         reward = self.get_reward()[0]
    #     return reward, delay

    '''
        3. 所有task都参与互相share奖励 表现不行
    '''
    # def get_share_reward(self):
    #     reward = 0
    #     if self.status == 1:
    #         delay = self.life_time
    #     else:
    #         if self.total_delay is None:
    #             raise Exception
    #         delay = self.total_delay
    #
    #     for t in self.task_list:
    #         if t is not self:
    #             if t.trans_power is not None:
    #                 reward += t.get_reward()[0] * SHARE_WEIGHT
    #
    #     reward += self.get_reward()[0] * (1 - SHARE_WEIGHT)
    #
    #     return reward, delay

class TaskGenerator:
    def __init__(self):
        self.task_number = 0
        self.device_per_es = DEVICE_PER_ES

    def generator_task(self, task_num, lamda, time_step):
        # # 泊松分布任务大小
        # result = np.random.poisson(lamda, task_num)
        #
        # task_list = []
        #
        # # 任务所属设备id 从1开始计数
        # wd_idx = 1
        # for t_size in result:
        #     t = Task(self.task_number, wd_idx, t_size, TASK_DENSE, time_step)
        #     self.task_number += 1
        #     wd_idx += 1
        #     task_list.append(t)
        #
        # return task_list

        # arrival_lambda = 2 * np.ones(self.device_per_es[0])
        # task_sizes = np.random.exponential(arrival_lambda).astype(np.float)
        # task_sizes = np.random.randint(TASK_SIZE_RANGE[0], TASK_SIZE_RANGE[1] + 1, size=self.device_per_es[0]).astype(np.int64)
        # task_denses = np.random.randint(900, 901, size=DEVICE_PER_ES).astype(np.int64)
        # task_denses = np.random.randint(300, 301, size=self.device_per_es[0]).astype(np.int64)
        task_sizes = np.random.randint(TASK_SIZE_RANGE[0], TASK_SIZE_RANGE[1] + 1, size=self.device_per_es[0]).astype(np.int64)
        task_denses = np.random.randint(TASK_DENSE_RANGE[0], TASK_DENSE_RANGE[1] + 1, size=DEVICE_PER_ES[0]).astype(np.int64)


        task_list = []
        # 任务所属设备id 从1开始计数
        wd_idx = 1
        for (size, dense) in zip(task_sizes, task_denses):
            # t = Task(self.task_number, wd_idx, size, dense, time_step)
            t = Task(self.task_number, wd_idx, size, dense, time_step - 1)
            self.task_number += 1
            wd_idx += 1
            task_list.append(t)

        for t in task_list:
            t.task_list = task_list

        return task_list

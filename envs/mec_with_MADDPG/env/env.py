import copy
import math
from envs.mec_with_MADDPG.const import *
import numpy as np

from envs.mec_with_MADDPG.env.object import WD, ES
from envs.mec_with_MADDPG.env.task import TaskGenerator
from envs.mec_with_MADDPG.env.transmit_env_tmp import get_global_rayleigh, get_rayleigh, transmit_delay, \
    get_global_racian, get_racian, get_global_gain
from envs.mec_with_MADDPG.utils import Strategy


class Env:
    # 为了方便 es_idx从1开始计数
    def __init__(self, lamda=3, wd_number=10):

        # self.es_idx = es_idx
        # self.es = ES(es_idx)
        self.es_list = []
        self.device_per_es = DEVICE_PER_ES[0]
        self._init_es()

        self.wd_list = []
        self._init_wd_list()

        self.task_generator = TaskGenerator()

        # 任务生成的泊松分布的lamda
        self.lamda = lamda
        self.wd_number = wd_number

        # 第x秒内
        self.time_step = 1

        self.wd_list_log = copy.deepcopy(self.wd_list)


    def _init_es(self):
        # idx从1 开始 对应ip地址xx.xx.xx.1
        for i in range(ES_NUM):
            self.es_list.append(ES(i + 1))

    # 将当前es相连的wd放入list中
    # 主要是ip
    def _init_wd_list(self):
        es_num = len(self.es_list)
        device_num = self.device_per_es
        wd_sum = 0
        for es_idx in range(1, es_num + 1):
            # start_ip = DEVICE_PER_ES * (self.es_idx - 1)
            # end_ip = DEVICE_PER_ES * self.es_idx

            # for i in range(start_ip, end_ip):
            for i in range(device_num):
                wd_idx = wd_sum + 1
                wd = WD(wd_idx, es_idx, dst=DIST_LIST[wd_sum])
                wd_sum += 1
                self.wd_list.append(wd)

        # wd离开mec

    def wd_leaving(self, leaving_num):
        '''
                leaving_num: 离开环境的WD的个数
        '''

        global DEVICE_PER_ES
        DEVICE_PER_ES[0] -= leaving_num
        _len = len(self.wd_list)
        # leaving_num -= 1
        for i in reversed(range(_len)):
            wd = self.wd_list[i]
            self.wd_list.remove(wd)
            if i == _len - leaving_num:
                break
        return

    def wd_coming(self, coming_num):
        '''
                coming_num: 进入环境的WD的个数
            '''

        global DEVICE_PER_ES
        DEVICE_PER_ES[0] += coming_num
        _len = len(self.wd_list)
        # leaving_num -= 1
        for i in range(coming_num):
            wd_idx = _len + i + 1
            wd = WD(wd_idx, 1)
            self.wd_list.append(wd)
            self.wd_list_log.append(wd)
        return

    def generate_task(self):
        tasks = self.task_generator.generator_task(self.wd_number, self.lamda, self.time_step)

        # 任务在wd中生成
        for (wd, task) in zip(self.wd_list, tasks):
            wd.set_arrive_task(task)

        return tasks

    # 返回所有agent的state的list
    def get_state(self):
        states = []
        # task的state

        # 生成任务
        tasks = self.generate_task()

        i = 0
        for es in self.es_list:
            state = self._get_via_es_state(es, tasks[i * self.device_per_es:(i + 1) * self.device_per_es])
            states.append(state)

            i += 1
        return states

    def _get_via_es_state(self, es, tasks):
        '''
        :return:
        包含任务大小、密度、wd信号强度、wd负载、es负载 [、邻居es负载] 的状态state
        '''

        denses = np.array([task.dense for task in tasks])
        sizes = np.array([task.size for task in tasks])
        task_state = np.concatenate((sizes, denses))

        # wd的信号强度
        # signals: dict = get_signal_strengths(es.wlan)
        # signals_state = np.array(list(signals.values()))
        rayleigh = get_global_rayleigh()
        gain = get_global_gain()
        # racian = get_global_racian()
        if rayleigh is None:
            rayleigh, gain = get_rayleigh(self.device_per_es * ES_NUM)
        # if racian is None:
        #     racian = get_racian(self.device_per_es * ES_NUM)

        signals_state = np.array_split(gain[0], ES_NUM)[es.idx - 1]
        # signals_state = np.array_split(rayleigh[0], ES_NUM)[es.idx - 1]
        # signals_state = np.array_split(racian[0], ES_NUM)[es.idx - 1]

        # wd的负载情况
        wd_list = self.wd_list
        wd_load_list = []
        for wd in wd_list:
            load = wd.load_status(self.time_step)
            wd_load_list.append(load)
        wd_load_state = np.array_split(wd_load_list, ES_NUM)[es.idx - 1]

        # es的负载情况
        es_load_state = np.array([es.load_status(self.time_step)])

        # # 其他ES负载情况
        # neighbor_es_load_stats = []
        # for i in range(len(self.es_list)):
        #     if i + 1 == es.idx:
        #         continue
        #
        #     if ES_LINK_METRIX[es.idx - 1][i] == 1:
        #         neighbor_es = self.es_list[i]
        #         neighbor_es_load_stats.append(neighbor_es.load_status(self.time_step))

        # neighbor_es_load_stats = np.array(self.get_neighbor_load_status())

        state = np.concatenate((
            task_state,
            signals_state,
            wd_load_state,
            es_load_state,
            # np.array(neighbor_es_load_stats) * STATE_SCALE_F_2
        ))
        return state

    def set_action(self, action):
        '''

        :param action:
        :return: 下一个状态, [奖励？],
        '''

        strategy = Strategy()
        strategy.action_mapping(action)

        # 用于agent 经验样本的预缓存
        _tasks = self._get_tasks()

        # 更新功率
        self.update_tx_power(strategy)
        # 更新任务前往哪个ES的策略
        self.update_offloading_decision(strategy)

        # # # 用http作为中介的方式，用mn仿真无线传输过程
        # mn_result = self._network_state_http(strategy)
        # 计算传输延迟
        wireless_delay, wired_delay = transmit_delay(self.wd_list)

        # 传输延迟应该在1s内 吧
        for key in wireless_delay.keys():
            delay = wireless_delay[key]
            # if delay > 1:
            #     raise Exception

        # # 打印好看的传输结果
        # pretty_dict = json.dumps(wireless_delay, indent=4)
        # print(f'\n网络传输结果:')
        # print('\n' + pretty_dict + '\n')

        # 下发决策 计算本地的进入WD等待队列 ES计算的进入ES等待队列
        self._strategy_issuance(wireless_delay, wired_delay, strategy)

        # 更新队列状态
        self._update_queue_env(self.time_step)

        # 时间进入下一秒
        self.time_step += 1
        # next_state = self._get_state(self.es)

        # # reward = self.get_reward()
        # rewards = self.get_rewards()
        #
        # # # 队列长度
        # # print()
        # # print('队列长度情况如下')
        # # # print(f'es len: {len(self.es.p_queue)}')
        # # for es in self.es_list:
        # #     print(f'ES {es.idx} len: {len(es.p_queue)}')
        # # for wd in self.wd_list:
        # #     print(f'wd {wd.idx} , len : {len(wd.p_queue)}')
        # # print()
        #
        # return rewards

        return _tasks

    def _get_tasks(self):
        task_list = []
        for wd in self.wd_list:
            task = wd.arrive_task_cache
            task_list.append(task)

        return task_list

    def _strategy_issuance(self, wireless_delay, wired_delay, strategy):
        # 根据策略将任务放入队列
        # 根据mn_result更新对应任务进入处理队列的时间
        for (wd, binary_offloading, cpu_f_rate, tx_power_rate) in zip(self.wd_list,
                                                                      strategy.binary_offloading,
                                                                      strategy.cpu_f_rate,
                                                                      strategy.tx_power
                                                                      ):

            task = wd.arrive_task_cache
            # 边缘 为任务更新传输时延和入队时间
            if binary_offloading == 0:
                task.set_allocated_cpu(ES_CPU_F)

                # 传输功率
                task.trans_power = tx_power_rate * MAX_POWER

                # 任务进入ES队列
                for es in self.es_list:

                    # task.es_idx 是指转发
                    if task.es_idx is None:
                        handle_es_id = wd.es_idx

                    else:
                        handle_es_id = task.es_idx

                    if handle_es_id == es.idx:
                        es.add_p_queue(task)
                        break

                # 总传输延迟
                for (wd_ip, delay) in wireless_delay.items():
                    if wd.ip_addr == wd_ip:
                        task.set_trans_delay(delay)
                        task.entry_queue_time = self.time_step + delay - 1
                        continue

                # mec2mec 传输延迟
                for (wd_ip, delay) in wired_delay.items():
                    if wd.ip_addr == wd_ip:
                        task.mec2mec_delay = delay
                        continue


            # 本地
            elif binary_offloading == 1:
                # 根据策略修改task的cpu频率
                task.set_allocated_cpu(cpu_f_rate * WD_MAX_CPU_F)

                # 在第x秒开始进入 例如在第1秒内进入 第1秒是 0-1秒区间 即0秒时
                task.entry_queue_time = self.time_step - 1

                if not wd.p_queue:
                    task.complete_time_cost()

                wd.add_p_queue(task)

            if math.isnan(task.entry_queue_time):
                raise Exception

            # 清除任务缓存
            wd.clean_cache()

        # 根据任务传输到达先后 对队列进行排序
        # self.es.sort_queue()
        for es in self.es_list:
            es.sort_queue()

    def update_tx_power(self, strategy: Strategy):
        # for (wd, tx_power) in zip(self.wd_list, strategy.tx_power):
        #     mn_wd = wd.mn_mapping
        #     tx_power = np.round(tx_power, 2)
        #     mn_wd.setTxPower(tx_power)
        for (wd, power) in zip(self.wd_list, strategy.tx_power):
            wd.power_percentage = power

    def update_offloading_decision(self, strategy):
        '''
        更新任务前往哪个ES的策略 strategy.es_id == None 说明任务在本地计算 否则是转发目的ES的idx ps. idx从1开始计数
        :param strategy:
        :return:
        '''
        for (wd, binary_offloading, es_id) in zip(self.wd_list, strategy.binary_offloading, strategy.es_id):
            wd.strategy = binary_offloading
            # 卸载至ES的任务 更新ES转发策略
            if binary_offloading == 0:
                task = wd.arrive_task_cache
                task.es_idx = es_id

    def _update_queue_env(self, time_step):
        # 根据当前时间帧 更新等待队列状态

        for wd in self.wd_list:
            # 一个时间帧中可能有多个任务同时完成
            while wd.update_queue_via_time_step(time_step):
                continue
            # wd.abandon_overtime_task_in_queue(time_step)

        # 一个时间帧中可能有多个任务同时完成
        for es in self.es_list:
            while es.update_queue_via_time_step(time_step):
                continue
        # self.es.abandon_overtime_task_in_queue(time_step)

    def _print_status(self, total_task_cmp):
        if total_task_cmp:
            # 找到 total_delay 最大的 task
            max_task = max(total_task_cmp,
                           key=lambda task: task.total_delay if task.total_delay is not None else float('-inf'))

            # 计算 total_delay 的平均值
            average_total_delay = sum(task.total_delay for task in total_task_cmp) / len(total_task_cmp)

            print(f'avg delay : {average_total_delay}')
            print(f'max delay task detail : \n'
                  f'\t\t {max_task} ')

    # def _network_state_http(self, strategy):
    #
    #     try:
    #         mn_result = asyncio.run(
    #             asyncio.wait_for(
    #                 self.send_strategy_via_http(self.es,
    #                                             self.wd_list,
    #                                             strategy.binary_offloading,
    #                                             strategy.tx_power),
    #                 timeout=10
    #             )
    #         )
    #
    #         if not mn_result:
    #             raise ValueError
    #         return mn_result[0]
    #
    #     except Exception as e:
    #         print(f'timeout at {real_time()}')
    #         raise e

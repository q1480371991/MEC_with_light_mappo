import asyncio
import json
import random

import numpy as np

# from agent.agent import Agent
from http_tools.http_sender import send2strategy


class RandomAgent():
    def __init__(self, station_ip_list):
        super().__init__()

        self.station_ip_list = station_ip_list

    def act(self, state):
        print(f'agent.act get state : {state}')

        length = len(self.station_ip_list)
        # strategy = [random.choice([0, 1]) for _ in range(length)]
        offloading_strategy = [random.choice([0]) for _ in range(length)]

        tx_power = [1 for _ in range(length)]
        cpu_f_rate = [1 for _ in range(length)]


        offloading_strategy = np.array(offloading_strategy)
        tx_power = np.array(tx_power)
        cpu_f_rate = np.array(cpu_f_rate)

        result = np.concatenate([offloading_strategy, tx_power, cpu_f_rate])

        # print(f'\n卸载策略: {offloading_strategy}\n')
        return result

    # async def send_strategy_via_http(self, task_np, strategy_list):
    #     # result = []
    #     # _dic = {}
    #     # for sta_ip, strategy, task_size in zip(self.station_ip_list, strategy_list, task_np):
    #     #     text = send2strategy(sta_ip, strategy=str(strategy), txPower='test', size=str(task_size), local_addr='10.0.0.50')
    #     #     if text:
    #     #         print(f'strategy-{strategy} from ip {sta_ip} : {text}')
    #     #         _dic[sta_ip] = text
    #     #
    #     # result.append(_dic)
    #     # return result
    #     result = []
    #     _dic = {}
    #
    #     tasks = [
    #         send2strategy(sta_ip, strategy=str(strategy), txPower='test', size=str(task_size), local_addr='10.0.0.50')
    #         for sta_ip, strategy, task_size in zip(self.station_ip_list, strategy_list, task_np)
    #     ]
    #
    #     for (task, strategy) in zip(asyncio.as_completed(tasks), strategy_list):
    #         sta_ip, text = await task
    #         if text:
    #             _dic[sta_ip] = text
    #
    #     result.append(_dic)
    #     return result

    def get_device_state_via_http(self):
        pass

    def _generate_task_size(self, lambda_value=2):
        length = len(self.station_ip_list)
        # result = np.random.poisson(lambda_value, length)
        result = [3,3,3,3,3,3,3,3,3,3]
        return result

    # def run(self, loop_time=3):
    #     for i in range(loop_time):
    #         task_np = self._generate_task_size()
    #         strategy_list = self.act()
    #
    #         results = asyncio.run(self.send_strategy_via_http(task_np, strategy_list))
    #
    #         # print(f'ALL result: {results}')
    #         pretty_dict = json.dumps(results, indent=4)
    #         print('\n' + pretty_dict + '\n')

    # def press_offloading(self):
        

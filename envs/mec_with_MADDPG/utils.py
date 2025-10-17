import math
import os
import random
import re

# 生成start - end 个mac地址
import time

import numpy as np

from envs.mec_with_MADDPG.const import kappa


# def generate_mac_addresses(start, end):
#     mac_addresses = []
#     for i in range(start, end + 1):
#         # Convert the number to a hexadecimal string
#         hex_str = f'{i:012X}'
#         # Format it as a MAC address
#         mac_address = ':'.join(hex_str[i:i + 2] for i in range(0, 12, 2))
#         mac_addresses.append(mac_address)
#     return mac_addresses


# def real_time():
#     # 将时间戳转换为本地时间元组
#     local_time = time.localtime(time.time())
#
#     # 将时间元组转换为可读格式
#     readable_time = time.strftime('%Y-%m-%d %H:%M:%S', local_time)
#     return readable_time

#
# # 通过iw dev <interface> station dump 获得所有接入ap点的station的信号强度
# def get_signal_strengths(wlan_interface) -> dict:
#     """Get signal strengths of stations connected to the given interface.
#
#     Args:
#         wlan_interface (str): The name of the wireless interface.
#
#     Returns:
#         dict: A dictionary with MAC addresses (in decimal) as keys and signal strengths (in dBm) as values.
#     """
#
#     def mac_to_decimal(mac):
#         """
#         Mac地址转station idx
#         Convert MAC address to decimal.
#         """
#         idx = int(mac.replace(':', ''), 16)
#         return idx
#
#     def get_station_data(wlan_interface):
#         """Get station data by executing the iw command."""
#         command = f"iw dev {wlan_interface} station dump"
#         result = os.popen(command).read()
#         return result
#
#     def parse_station_data(data):
#         """Parse station data to extract signal strength and store in a dictionary."""
#         station_data = {}
#         current_mac = None
#
#         for line in data.split('\n'):
#             mac_match = re.match(r'^Station ([0-9a-f:]+) ', line)
#             if mac_match:
#                 current_mac = mac_match.group(1)
#                 continue
#
#             if current_mac:
#                 signal_match = re.match(r'\s*signal:\s*(-?\d+) dBm', line)
#                 if signal_match:
#                     signal_strength = int(signal_match.group(1))
#                     mac_decimal = mac_to_decimal(current_mac)
#                     station_data[mac_decimal] = signal_strength
#                     current_mac = None  # reset for the next station
#
#         return station_data
#
#     # Get the station data
#     station_dump = get_station_data(wlan_interface)
#
#     # Parse the data
#     signals = parse_station_data(station_dump)
#
#     return signals


class Strategy:
    def __init__(self):
        self.binary_offloading = None
        self.cpu_f_rate = None
        self.tx_power = None

        # 二次转发的话 给一个es_id
        self.es_id = None

    # [ 功率， cpu转速, 卸载决策, ES转发决策]
    def action_mapping(self, action):
        self.tx_power, self.cpu_f_rate, self.binary_offloading, self.es_id = np.split(action, 4)
        # print(f'策略如下:\n'
        #       f'            卸载策略: {self.binary_offloading}\n'
        #       # f'            转发策略: {self.es_id}\n'
        #       f'')


def generate_coordinates(location_x_y, dis, n):
    def parse_position(position_str):
        parts = position_str.split(',')
        return [float(parts[0]), float(parts[1]), float(parts[2])]

    coordinates = []
    x, y, z = parse_position(location_x_y)
    for _ in range(n):
        theta = random.uniform(0, 2 * math.pi)
        x_new = x + dis * math.cos(theta)
        y_new = y + dis * math.sin(theta)
        coordinates.append([x_new, y_new, z])
    return coordinates


def delay_regular(result):
    '''
    :param target_ip: 目的 edge server ip
    :param data_size: 数据大小/MBytes
    :return: 传输时间/s
    '''
    print(f'result : {result}')
    match = re.search(r'\d+\.\d+ sec', result)
    # print()
    # print(f'result : {result.stdout}')
    print(f'match : {match}')
    if match:
        delay = match.group(0)
        delay = delay.split(' ')[0]
        # print()
        # print(f'interval : {delay}')
        # print()
        return delay


def compute_energy(task):
    power = task.trans_power
    task_size = task.size
    if power is not None:
        # 传输能耗
        wireless_delay = task.trans_delay - task.mec2mec_delay
        energy = power * wireless_delay
        if energy == 0:
            if task_size != 0:
                raise Exception
    else:
        # 本地计算能耗
        cpu_f = task.get_cpu_f()

        # # ===========================================================================================
        # # 公式来源: Multi-objective Deep Reinforcement Learning for Mobile Edge Computing
        # # 能耗 = 频率^2 * 电容系数 * 任务大小Lm * 任务密度
        # # ===========================================================================================

        # energy = (cpu_f ** 2) * kappa * task_size * TASK_DENSE

        # ===========================================================================================
        # 公式来源: LyDROO
        # 能耗 = 电容系数 * cpu^3 * 处理时间
        # ===========================================================================================
        energy = energy_caculated(task.compute_delay, cpu_f)
        if energy == 0:
            if task_size != 0:
                raise Exception
    return energy


def energy_caculated(delay, cpu_f):
    energy = kappa * (cpu_f ** 3) * delay
    return energy

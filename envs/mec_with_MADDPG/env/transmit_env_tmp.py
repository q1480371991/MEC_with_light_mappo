import math
import numpy as np

from envs.mec_with_MADDPG.const import *
from envs.mec_with_MADDPG.env.object import WD

# ===========================================================================================
# 以下公式来源: Multi-objective Deep Reinforcement Learning for Mobile Edge Computing
# ===========================================================================================


# 根据功率计算传输速率DEVICE 2 MEC
# max_power = 0.01
# def updata_off_datarate(user_num, transmit_power, user_dist):

Rayleigh = None
GAIN = None


def get_rayleigh(user_num, edge_num=1):
    user_dist = np.array(DIST_LIST)
    global Rayleigh, GAIN
    Rayleigh = RAYLEIGH_VAR / 2 * (
            np.random.randn(edge_num, user_num) ** 2 + np.random.randn(edge_num, user_num) ** 2)

    path_loss_dB = RAYLEIGH_PATH_LOSS_A * np.log10(user_dist / 1000) + RAYLEIGH_PATH_LOSS_B
    total_path_loss_IndB = RAYLEIGH_ANTENNA_GAIN - RAYLEIGH_SHADOW_FADING - path_loss_dB
    path_loss = 10 ** (total_path_loss_IndB / 10)
    # rayleigh_noise_cloud = 10 ** ((RAYLEIGH_NOISE_dBm - 30) / 10) * self.cloud_off_band_width
    rayleigh_noise_edge = 10 ** ((RAYLEIGH_NOISE_dBm - 30) / 10) * edge_off_band_width
    gain_ = (path_loss * Rayleigh)
    edge_gain = gain_[0:, :] / rayleigh_noise_edge

    GAIN = edge_gain
    return Rayleigh, edge_gain


def get_global_rayleigh():
    global Rayleigh
    return Rayleigh

def get_global_gain():
    global GAIN
    return GAIN


def offloading_data_rate(wd_list: list[WD], rayleigh=None, transmit_power=None):
    '''
    :param edge_num: edge 服务器数量
    :param user_num: 用户 设备 数量
    :param edge_off_power:  传输功率
    :param user_dist:  用户到edge服务器的距离
    :return: 无线传输速率 type: np  单位bps
    '''
    user_dist = np.array([wd.dst for wd in wd_list])
    if transmit_power is None:
        transmit_power = np.array([wd.power_percentage * MAX_POWER for wd in wd_list])
        if (transmit_power > np.ones(len(transmit_power)) * MAX_POWER).any():
            raise Exception

    if rayleigh is None:
        rayleigh = Rayleigh

    if Rayleigh is None:
        raise Exception('瑞利信道衰落为空 请至少调用一次 函数 get_rayleigh(edge_num, user_num)')

    # 瑞利信道衰弱  + 1是考虑云服务器
    # rayleigh = RAYLEIGH_VAR / 2 * (
    #         np.random.randn(edge_num + 1, user_num) ** 2 + np.random.randn(edge_num + 1,user_num) ** 2)
    path_loss_dB = RAYLEIGH_PATH_LOSS_A * np.log10(user_dist / 1000) + RAYLEIGH_PATH_LOSS_B
    total_path_loss_IndB = RAYLEIGH_ANTENNA_GAIN - RAYLEIGH_SHADOW_FADING - path_loss_dB
    path_loss = 10 ** (total_path_loss_IndB / 10)
    # rayleigh_noise_cloud = 10 ** ((RAYLEIGH_NOISE_dBm - 30) / 10) * self.cloud_off_band_width
    rayleigh_noise_edge = 10 ** ((RAYLEIGH_NOISE_dBm - 30) / 10) * edge_off_band_width
    gain_ = (path_loss * rayleigh)
    edge_gain = gain_[0:, :] / rayleigh_noise_edge

    edge_noise = 10 ** ((noise_dBm - 30) / 10) * edge_off_band_width

    # edge_noise = edge_noise + np.sum(gain_ * transmit_power) - gain_ * transmit_power

    edge_off_data_rate_np = edge_off_band_width * np.log2(1 + (transmit_power * (edge_gain ** 2)) / edge_noise)
    # return cloud_off_datarate, edge_off_datarate
    if np.isnan(edge_off_data_rate_np).any():
        raise Exception

    return edge_off_data_rate_np


# ===========================================================================================
# 以上公式来源: Multi-objective Deep Reinforcement Learning for Mobile Edge Computing 计算瑞丽信道
# ===========================================================================================

# ===========================================================================================
# 一下部分是计算莱斯信道
# ===========================================================================================
Rician = None


def get_racian(user_num, edge_num=1, K_factor=0.3):
    global Rician
    LOS_component = np.sqrt(K_factor / (K_factor + 1)) * np.ones((edge_num, user_num))
    NLOS_component = np.sqrt(1 / (2 * (K_factor + 1))) * (
            np.random.randn(edge_num, user_num) + 1j * np.random.randn(edge_num, user_num))
    Rician = np.abs(LOS_component + NLOS_component) ** 2
    return Rician


def get_global_racian():
    global Rician
    return Rician

#
# def offloading_datarate_racian(wd_list: list[WD], rician=None):
#     '''
#     :param edge_num: edge 服务器数量
#     :param user_num: 用户 设备 数量
#     :param edge_off_power:  传输功率
#     :param user_dist:  用户到edge服务器的距离
#     :return: 无线传输速率 type: np  单位bps
#     '''
#     user_dist = np.array([wd.dst for wd in wd_list])
#
#     # if transmit_power is None:
#     #     transmit_power = np.array([wd.power_percentage * MAX_POWER for wd in wd_list])
#     #     if (transmit_power > np.ones(len(transmit_power)) * MAX_POWER).any():
#     #         raise Exception
#     transmit_power = np.array([wd.power_percentage * MAX_POWER for wd in wd_list])
#     if (transmit_power > np.ones(len(transmit_power)) * MAX_POWER).any():
#         raise Exception
#
#     if rician is None:
#         rician = Rician
#
#     if Rician is None:
#         raise Exception('瑞丽信道衰落为空 请至少调用一次 函数 get_rician(edge_num, user_num)')
#
#     path_loss_dB = RAYLEIGH_PATH_LOSS_A * np.log10(user_dist / 1000) + RAYLEIGH_PATH_LOSS_B
#     total_path_loss_IndB = RAYLEIGH_ANTENNA_GAIN - RAYLEIGH_SHADOW_FADING - path_loss_dB
#     path_loss = 10 ** (total_path_loss_IndB / 10)
#     rician_noise_edge = 10 ** ((RAYLEIGH_NOISE_dBm - 30) / 10) * edge_off_band_width
#     gain_ = (path_loss * rician)
#     edge_gain = gain_[0:, :] / rician_noise_edge
#     edge_noise = 10 ** ((noise_dBm - 30) / 10) * edge_off_band_width
#     edge_off_data_rate_np = edge_off_band_width * np.log2(1 + (transmit_power * (edge_gain ** 2)) / edge_noise)
#
#     if np.isnan(edge_off_data_rate_np).any():
#         raise Exception
#
#     return edge_off_data_rate_np


# ===========================================================================================
# 以上部分是计算莱斯信道下 无线传输速率
# ===========================================================================================


def transmit_delay(wd_list):
    get_rayleigh(len(wd_list))
    get_racian(len(wd_list))
    edge_off_data_rate = offloading_data_rate(wd_list)
    # edge_off_data_rate = offloading_datarate_racian(wd_list)
    delay_list = {}
    ES2ES_delay_list = {}
    # average_mec2mec_rate = mec2mec_rate(wd_list)
    for (wd, rate) in zip(wd_list, edge_off_data_rate[0]):
        task = wd.arrive_task_cache
        data_size_bits = task.size

        if wd.strategy == 1:
            # 本地计算没有传输延迟
            delay = 0
        else:
            # wd2mec 延迟
            delay = data_size_bits / rate

        delay_list[wd.ip_addr] = delay
        if math.isnan(delay):
            raise Exception

        # # mec2mec 转发传输延迟 单跳
        # if task.es_idx is not None:
        #     mec2mec_delay = data_size_bits / average_mec2mec_rate
        #     delay_list[wd.ip_addr] += mec2mec_delay
        #     if math.isnan(delay_list[wd.ip_addr]):
        #         raise Exception

    '''
    ====================
    =   多ES有线转发延迟 =
    ====================
    
    # mec2mec 转发传输延迟 单跳
    for i in range(ES_NUM):
        wds = wd_list[i * DEVICE_PER_ES: (i + 1) * DEVICE_PER_ES]
        average_mec2mec_rate = mec2mec_rate(wds)

        for wd in wds:
            task = wd.arrive_task_cache
            data_size_bits = (task.size * (10 ** 6))
            if task.es_idx is not None:
                mec2mec_delay = data_size_bits / average_mec2mec_rate

                # 转发延迟
                delay_list[wd.ip_addr] += mec2mec_delay
                ES2ES_delay_list[wd.ip_addr] = mec2mec_delay
                if math.isnan(ES2ES_delay_list[wd.ip_addr]):
                    raise Exception

                # if mec2mec_delay > 1:
                #     raise Exception
            else:
                ES2ES_delay_list[wd.ip_addr] = 0'''

    return delay_list, ES2ES_delay_list


def mec2mec_rate(wd_list):
    task_num = 0
    for wd in wd_list:
        task = wd.arrive_task_cache
        if task.es_idx is not None:
            task_num += 1
    if task_num == 0:
        return
    rate = MEC2MEC_BANDWIDTH / task_num

    return rate

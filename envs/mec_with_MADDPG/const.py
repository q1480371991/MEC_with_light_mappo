import numpy as np

CONTROLLER_IP_ADDR = '192.168.174.1'  # ryu控制器所在的ip地址
IS_REMOTE_CONTROLLER = False

NOISE_TH = -81  # noise_th: noise threshold
FADING_COF = 3  # fading_cof: 信号衰减系数 让远处的sta可能无法连上ap

SOCKET_PORT = 5556

AP_POSITION = '50,50,0'

# MAX_TX_POWER = 20

# 拉姆达 (垃圾代码 懒得删了)
LAMDA = 3

HTTP_HANDLER_PATH = 'http_tools/http_handler.py'

# TASK_DENSE = 100  # 90 x 10^6 , 100 x 10^6 个cpu周期
# ES_CPU_F = 9 * 10 ** 9          # 9 GHz/s
# WD_MAX_CPU_F = 120 * 10 ** 6    # 120 MHz/s

IP_ADDR = '10.0.0.'

AP_SIGNAL_RANGE = 100

# 表示ES关联状态
ES_LINK_METRIX = np.array([
    [0, 1, 1],
    [1, 0, 1],
    [1, 1, 0]
])

# DEVICE_PER_ES = 10
# DEVICE_PER_ES = 20
DEVICE_PER_ES = [20]
# ES_NUM = 3
ES_NUM = 1

DIST_LIST = [(i * 10) + 10 for i in range(DEVICE_PER_ES[0])]

# 存活时间
LIFE_TIME = 3

TASK_SIZE_RANGE = [1, 5]
# TASK_DENSE_RANGE = [100, 500]
TASK_DENSE_RANGE = [100, 300]

# TASK_DENSE_RANGE = [200, 600]
# TASK_DENSE_RANGE = [300, 700]


# 智能体之间共享奖励
# SHARE_REWARD = False
SHARE_REWARD = True
SHARE_WEIGHT = 0.04
SHARE_NUMBER = DEVICE_PER_ES[0]
LSTM_ENABLE = False
# ===========================================================================================
# 以下参数来源: Multi-objective Deep Reinforcement Learning for Mobile Edge Computing
# ===========================================================================================
RAYLEIGH_VAR = 1
RAYLEIGH_PATH_LOSS_A = 35
RAYLEIGH_PATH_LOSS_B = 133.6
RAYLEIGH_ANTENNA_GAIN = 0
RAYLEIGH_SHADOW_FADING = 8
noise_dBm = -174
RAYLEIGH_NOISE_dBm = noise_dBm

edge_off_band_width = 16.6e6      # 16.6 MHz
# edge_off_band_width = 16e6  # <- 这个除外 这个拉小了 免得选择卸载策略的时候 本地计算打不过传输 2MHz

MEC2MEC_BANDWIDTH = 16.6e6
MAX_POWER = 0.01            # 10 mW 0.01 W
# MAX_POWER = 0.1            # 10 mW 0.01 W
WD_MAX_CPU_F = 0.5 * 10 ** 9  # N * 10 ** 9 : N GHZ
ES_CPU_F = 4 * 10 ** 9      # 4GHZ

kappa = 5e-31               # 电容系数 5 x (10 ^ -31)
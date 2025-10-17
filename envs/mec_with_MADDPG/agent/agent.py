import time
from abc import ABC, abstractmethod

import numpy as np

from const import *
from env.task import Task
from env.transmit_env_tmp import updata_off_datarate, get_global_rayleigh
from utils import compute_energy

from env_log import EnvLog

env_log = EnvLog()


class Agent(ABC):
    def __init__(self):
        super().__init__()
        self.loss_list = []

    @abstractmethod
    def learn(self):
        pass

    @abstractmethod
    def act(self, state):
        pass

    def remember(self, state, action, reward, next_state, done):
        pass

    @abstractmethod
    def Save_model(self):
        pass

    @abstractmethod
    def Load_model(self):
        pass


# 管理多智能体

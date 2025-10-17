import time

import numpy as np

class EnvLog:
    class Event:
        def __init__(self, step, reward , avg_energy , avg_delay):
            self.step = step
            self.rewards = reward
            self.avg_energy = avg_energy
            self.avg_delay = avg_delay

    def __init__(self):
        self.event_list = []


    def add_event(self, step, rewards , avg_energy , avg_delay):
        event = self.Event(step, rewards , avg_energy , avg_delay)
        self.event_list.append(event)

    def sort_event_list(self):
        self.event_list.sort(key=lambda event: event.step)
        return self.event_list

    def _get_attributes_as_arrays(self):
        '''


        :return:
                    rewards: ES_NUM x step
                    energy、delay ： 1 x step
        '''
        rewards = []
        energy = []
        delay = []

        for event in self.event_list:
            rewards.append(event.rewards)
            energy.append(event.avg_energy)
            delay.append(event.avg_delay)

        return rewards, energy, delay

    def plot(self):
        rewards, energy, delay = self._get_attributes_as_arrays()
        _time = time.time()
        self._plot(energy, 100 , f'avg energy {_time}')
        self._plot(delay, 100 , f'avg delay {_time}')

        i = 0
        rewards = np.transpose(rewards)
        for reward in rewards:
            i += 1
            self._plot(reward, 100, f'rewards in ES {i} {_time}')
        avg_reward = np.sum(rewards , axis=0) / 3
        self._plot(avg_reward, 100, f'avg rewards  {_time}')

    def _plot(self, rate_his, rolling_intv=50, ylabel='Normalized Computation Rate'):
        import matplotlib.pyplot as plt
        import pandas as pd

        rate_array = np.asarray(rate_his)
        df = pd.DataFrame(rate_his)
        df.to_csv("csv_log/{}.csv".format(ylabel), index=False, sep=',')

        # mpl.style.use('seaborn')
        fig, ax = plt.subplots(figsize=(15, 8))

        plt.plot(np.arange(len(rate_array)) + 1, np.hstack(df.rolling(rolling_intv, min_periods=1).mean().values), 'b')
        plt.fill_between(np.arange(len(rate_array)) + 1,
                         np.hstack(df.rolling(rolling_intv, min_periods=1).min()[0].values),
                         np.hstack(df.rolling(rolling_intv, min_periods=1).max()[0].values), color='b', alpha=0.2)
        plt.ylabel(ylabel)
        plt.xlabel('Time Frames')
        plt.savefig("csv_log/{}.png".format(ylabel))
        plt.show()

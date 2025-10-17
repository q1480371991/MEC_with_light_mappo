from agent.multi_agent_mgr.multi_agent_mgr_es import MultiAgentMgrES
# from agent.random_offloading import RandomAgent
from const import *
from env.env import Env

# from sigal_ap_10_station import SigalApTenStation

ip_list = ['10.0.0.' + str(idx + 1) for idx in range(DEVICE_PER_ES)]
rewards = []
import agent
env_log = agent.agent.env_log


def agent_in_the_loop():
    env = Env(lamda=3, wd_number=DEVICE_PER_ES * ES_NUM)

    # agent_mgr = MultiAgentMgr()
    agent_mgr = MultiAgentMgrES()
    agent_mgr.wd_list = env.wd_list
    agent_mgr.es_list = env.es_list

    loop_time = 50
    episode = 3000
    for _ in range(loop_time):
        env = Env(lamda=3, wd_number=DEVICE_PER_ES * ES_NUM)
        states = env.get_state()
        next_states = None
        print(f'==============================================\n'
              f'    训练中 第 i : {_} 个循环\n'
              f'==============================================\n')
        for i in range(1, episode + 1):

            if next_states is not None:
                states = next_states

            # action = get_mutil_agent_act(states, multi_agent)
            cnn_output, action = agent_mgr.multi_agent_act(i, states)

            # rewards = env.set_action(action)
            # 受到本次决策影响的任务
            # print(f'action : {action}')

            tasks = env.set_action(action)

            next_states = env.get_state()

            # 预缓存 将决策、以及决策影响的任务预先存放起来 当tasks完成后 先根据完成的tasks更新reward再执行learn
            # agent_mgr.remember(states, cnn_output, rewards, next_states)
            agent_mgr.pre_cache(states, cnn_output, tasks, next_states)

            # rewards.append(reward)
            # agent.remember(state, action, next_state, reward)

            if i % agent_mgr.training_interval == 0:
                agent_mgr.learn()

        print(f'cnn_output : {cnn_output}')

    # print(f'total reward : {sum(rewards)}')
    agent_mgr.plot_cost()

    global env_log
    env_log.plot()





# def mn_wifi_env():
#     setLogLevel('info')
#     network = SigalApTenStation()
#     network.networkEnv()
#
#     # 阻塞mn
#     # CLI(network.net)
#     return network
#     # try:
#     #     network.myNetwork()
#     #
#     # finally:
#     #     network.stop()


if __name__ == '__main__':

    # 不让np打印科学记数法
    np.set_printoptions(suppress=True)
    agent_in_the_loop()

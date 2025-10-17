import math
import random
import time
import os
import numpy as np
from itertools import chain
import torch
from tensorboardX import SummaryWriter

from envs.mec_with_MADDPG.const import SHARE_NUMBER
from utils.separated_buffer import SeparatedReplayBuffer


def _t2n(x):
    return x.detach().cpu().numpy()


class Runner(object):
    def __init__(self, config):
        self.all_args = config["all_args"]
        self.envs = config["envs"]
        self.eval_envs = config["eval_envs"]
        self.device = config["device"]
        self.num_agents = config["num_agents"]

        # parameters
        self.env_name = self.all_args.env_name
        self.algorithm_name = self.all_args.algorithm_name
        self.experiment_name = self.all_args.experiment_name
        self.use_centralized_V = self.all_args.use_centralized_V
        self.use_obs_instead_of_state = self.all_args.use_obs_instead_of_state
        self.num_env_steps = self.all_args.num_env_steps
        self.episode_length = self.all_args.episode_length
        self.n_rollout_threads = self.all_args.n_rollout_threads
        self.n_eval_rollout_threads = self.all_args.n_eval_rollout_threads
        self.use_linear_lr_decay = self.all_args.use_linear_lr_decay
        self.hidden_size = self.all_args.hidden_size
        self.use_render = self.all_args.use_render
        self.recurrent_N = self.all_args.recurrent_N

        # interval
        self.save_interval = self.all_args.save_interval
        self.use_eval = self.all_args.use_eval
        self.eval_interval = self.all_args.eval_interval
        self.log_interval = self.all_args.log_interval

        # dir
        self.model_dir = self.all_args.model_dir

        if self.use_render:
            import imageio

            self.run_dir = config["run_dir"]
            self.gif_dir = str(self.run_dir / "gifs")
            if not os.path.exists(self.gif_dir):
                os.makedirs(self.gif_dir)
        else:
            # if self.use_wandb:
            #     self.save_dir = str(wandb.run.dir)
            # else:
            self.run_dir = config["run_dir"]
            self.log_dir = str(self.run_dir / "logs")
            if not os.path.exists(self.log_dir):
                os.makedirs(self.log_dir)
            self.writter = SummaryWriter(self.log_dir)
            self.save_dir = str(self.run_dir / "models")
            if not os.path.exists(self.save_dir):
                os.makedirs(self.save_dir)

        from algorithms.algorithm.r_mappo import RMAPPO as TrainAlgo
        # from algorithms.algorithm.r_mappo_trpporb import RMAPPO_TRPPORB as TrainAlgo
        from algorithms.algorithm.rMAPPOPolicy import RMAPPOPolicy as Policy

        self.policy = []
        self.global_policy = None
        for agent_id in range(self.num_agents):
            share_observation_space = (
                self.envs.share_observation_space[agent_id]
                if self.use_centralized_V
                else self.envs.observation_space[agent_id]
            )
            # 一个global policy
            if agent_id == 0:
                self.global_policy = Policy(
                    self.all_args,
                    self.envs.observation_space[agent_id],
                    share_observation_space,
                    self.envs.action_space[agent_id],
                    device=self.device,
                )

            # policy network
            po = Policy(
                self.all_args,
                self.envs.observation_space[agent_id],
                share_observation_space,
                self.envs.action_space[agent_id],
                device=self.device,
            )
            # # 同步参数
            # po.actor.load_state_dict(self.global_policy.actor.state_dict())
            self.policy.append(po)

        if self.model_dir is not None:
            self.restore()

        self.trainer = []
        self.buffer = []
        for agent_id in range(self.num_agents):
            # algorithm
            tr = TrainAlgo(self.all_args, self.policy[agent_id], device=self.device)
            # buffer
            share_observation_space = (
                self.envs.share_observation_space[agent_id]
                if self.use_centralized_V
                else self.envs.observation_space[agent_id]
            )
            bu = SeparatedReplayBuffer(
                self.all_args,
                self.envs.observation_space[agent_id],
                share_observation_space,
                self.envs.action_space[agent_id],
            )
            self.buffer.append(bu)
            self.trainer.append(tr)
        self.train_time = 0

    def run(self):
        raise NotImplementedError

    def warmup(self):
        raise NotImplementedError

    def collect(self, step):
        raise NotImplementedError

    def insert(self, data):
        raise NotImplementedError

    @torch.no_grad()
    def compute(self):
        for agent_id in range(self.num_agents):
            self.trainer[agent_id].prep_rollout()
            next_value = self.trainer[agent_id].policy.get_values(
                self.buffer[agent_id].share_obs[-1],
                self.buffer[agent_id].rnn_states_critic[-1],
                self.buffer[agent_id].masks[-1],
            )
            next_value = _t2n(next_value)
            self.buffer[agent_id].compute_returns(next_value, self.trainer[agent_id].value_normalizer)

    def train(self):
        train_infos = []
        for agent_id in range(self.num_agents):
            self.trainer[agent_id].prep_training()

        rewards = []
        for agent_id in range(self.num_agents):
            rewards.append(self.buffer[agent_id].rewards.mean())

        avg_rewards = sum(rewards) / self.num_agents

        for agent_id in range(self.num_agents):
            train_info = self.trainer[agent_id].train(self.buffer[agent_id])
            train_infos.append(train_info)

            j = 0

            if self.train_time > 5:
                continue

            r_index = random.sample(range(self.num_agents), SHARE_NUMBER)

            for i in range(SHARE_NUMBER):
                index = (i + agent_id) % self.num_agents
                if r_index[i] == agent_id:
                    r_index[i] += 1
                    continue
                # index = (index + j) % self.num_agents
                # self.trainer[index].prep_training()
                # if self.buffer[agent_id].rewards.mean() < self.buffer[index].rewards.mean():
                if self.buffer[agent_id].rewards.mean() < self.buffer[r_index[i]].rewards.mean():
                    _ = self.trainer[agent_id].train(self.buffer[r_index[i]])

        for agent_id in range(self.num_agents):
            self.buffer[agent_id].after_update()
        self.train_time += 1
        return train_infos

    # def train(self):
    #     '''
    #     将共享buffer间隔 或者 开始阶段共享 后续过程减少共享
    #     '''
    #
    #
    #     train_infos = []
    #     for agent_id in range(self.num_agents):
    #         self.trainer[agent_id].prep_training()
    #
    #     for agent_id in range(self.num_agents):
    #         train_info = self.trainer[agent_id].train(self.buffer[agent_id])
    #         train_infos.append(train_info)
    #
    #         if self.train_time >= 5:
    #         # if self.train_time % 20 != 1 and self.train_time > 5:
    #             continue
    #
    #         # j = 0
    #         # for i in range(SHARE_NUMBER):
    #         # # for i in range(10):
    #         # # for i in range(6):
    #         #     index = (i + agent_id) % self.num_agents
    #         #     if index == agent_id:
    #         #         j += 1
    #         #         continue
    #         #     index = (index + j) % self.num_agents
    #         #     # self.trainer[index].prep_training()
    #         #     _ = self.trainer[agent_id].train(self.buffer[index])
    #
    #         # if self.train_time == 20:
    #         #     _ = self.trainer[agent_id].train(self.buffer[(agent_id * 2) % self.num_agents])
    #         #     _ = self.trainer[agent_id].train(self.buffer[(agent_id // 2) % self.num_agents])
    #         if self.buffer[
    #                agent_id].returns[:-1].mean() < self.buffer[
    #                                                                   (agent_id * 2) % self.num_agents].returns[:-1].mean():
    #             _ = self.trainer[agent_id].train(self.buffer[(agent_id * 2) % self.num_agents])
    #
    #         if self.buffer[
    #                agent_id].returns[:-1].mean() < self.buffer[
    #                                                            (agent_id // 2) % self.num_agents].returns[:-1].mean():
    #             _ = self.trainer[agent_id].train(self.buffer[(agent_id // 2) % self.num_agents])
    #
    #     for agent_id in range(self.num_agents):
    #         self.buffer[agent_id].after_update()
    #
    #     self.train_time += 1
    #     return train_infos

    def save(self):
        for agent_id in range(self.num_agents):
            policy_actor = self.trainer[agent_id].policy.actor
            torch.save(
                policy_actor.state_dict(),
                str(self.save_dir) + "/actor_agent" + str(agent_id) + ".pt",
            )
            policy_critic = self.trainer[agent_id].policy.critic
            torch.save(
                policy_critic.state_dict(),
                str(self.save_dir) + "/critic_agent" + str(agent_id) + ".pt",
            )

    def restore(self):
        for agent_id in range(self.num_agents):
            policy_actor_state_dict = torch.load(str(self.model_dir) + "/actor_agent" + str(agent_id) + ".pt")
            self.policy[agent_id].actor.load_state_dict(policy_actor_state_dict)
            policy_critic_state_dict = torch.load(
                str(self.model_dir) + "/critic_agent" + str(agent_id) + ".pt"
            )
            self.policy[agent_id].critic.load_state_dict(policy_critic_state_dict)

    def log_train(self, train_infos, total_num_steps):
        for agent_id in range(self.num_agents):
            for k, v in train_infos[agent_id].items():
                agent_k = "agent%i/" % agent_id + k
                # if self.use_wandb:
                #     pass
                # wandb.log({agent_k: v}, step=total_num_steps)
                # else:
                self.writter.add_scalars(agent_k, {agent_k: v}, total_num_steps)

    def log_env(self, env_infos, total_num_steps):
        for k, v in env_infos.items():
            if len(v) > 0:
                # if self.use_wandb:
                #     wandb.log({k: np.mean(v)}, step=total_num_steps)
                # else:
                self.writter.add_scalars(k, {k: np.mean(v)}, total_num_steps)

    def soft_update(self, local_model, target_model, tau):
        for local_layer, target_layer in zip(local_model.modules(), target_model.modules()):
            for local_parameter, target_parameter in zip(local_layer.parameters(), target_layer.parameters()):
                target_parameter.data.copy_(tau * local_parameter.data + (1 - tau) * target_parameter.data)
            try:
                target_layer.running_mean = tau * local_layer.running_mean + (1 - tau) * target_layer.running_mean
                target_layer.running_var = tau * local_layer.running_var + (1 - tau) * target_layer.running_var

            except:
                None

    def neighborhood_param_share(self, actor_params, critic_params, interval=1, tau=0.01):
        for agent_id in range(self.num_agents):
            agent_policy = self.policy[agent_id]

            # actor 软更新
            agent_actor_policy = agent_policy.actor

            neibor1_par = actor_params[(agent_id + interval) % self.num_agents]
            self.soft_update_via_state_dic(agent_actor_policy, neibor1_par, tau)

            # critic 软更新
            agent_critic_policy = agent_policy.critic

            neibor1_par = critic_params[(agent_id + interval) % self.num_agents]
            self.soft_update_via_state_dic(agent_critic_policy, neibor1_par, tau)

    def soft_update_via_state_dic(self, target_model, local_state_dict, tau=0.01):

        """
        Soft update the target model parameters with the local model parameters.

        θ_target = τ * θ_local + (1 - τ) * θ_target

        :param target_model: Target model to update
        :param local_state_dict: Local model's state dict
        :param tau: Interpolation parameter
        """
        for target_param_name, local_param_value in local_state_dict.items():
            target_param = target_model.state_dict()[target_param_name]
            target_param.data.copy_(tau * local_param_value + (1 - tau) * target_param.data)

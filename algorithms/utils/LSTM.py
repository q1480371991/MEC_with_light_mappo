import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

class LSTM(nn.Module):
    def __init__(self, args, obs_shape, cat_self=True, attn_internal=False):
        super(LSTM, self).__init__()

        self._use_feature_normalization = args.use_feature_normalization
        self._recurrent_N = args.recurrent_N
        self.obs_dim = obs_shape[0]

        if self._use_feature_normalization:
            self.feature_norm = nn.LayerNorm(self.obs_dim)

        self.LSTM = nn.LSTM(input_size=1, hidden_size=self.obs_dim, num_layers=self._recurrent_N,
                batch_first=True)

    def forward(self, obs):

        if self._use_feature_normalization:
            obs = self.feature_norm(obs)

        # lengths = torch.tensor([len(obs[0])])
        lengths = []
        for item in obs:
            lengths.append(len(item))
        lengths = torch.tensor(lengths)

        obs = obs.unsqueeze(-1)

        # 初始化LSTM的隐藏状态
        h0 = torch.zeros(1, obs.size(0), self.obs_dim).to(obs.device)
        c0 = torch.zeros(1, obs.size(0), self.obs_dim).to(obs.device)

        # 打包输入
        x_packed = pack_padded_sequence(obs, lengths, batch_first=True, enforce_sorted=False)

        # 通过LSTM层
        out_packed, _ = self.LSTM(x_packed, (h0, c0))

        # 解包输出
        out, _ = pad_packed_sequence(out_packed, batch_first=True)

        # 获取LSTM的最后一个时间步输出
        out = out[range(len(out)), lengths - 1, :]

        return out
"""策略-价值网络：输入局面平面，输出 8100 维走法 logits 与局面价值。

PPO 模式用 16 个平面（每个网络只执一方）；MCTS 模式多一个“轮到谁走”平面，
因为搜索树里要替对手的走法打分。
"""
import numpy as np
import torch
import torch.nn as nn

from xiangqi import N_ACTIONS

IN_PLANES = 16


def encode(game, side_plane=False):
    """红方 7 个平面 + 黑方 7 个平面 + 步数进度 + 无吃子进度 (+ 轮到红走)。"""
    n = IN_PLANES + (1 if side_plane else 0)
    x = np.zeros((n, 90), np.float32)
    for sq, p in enumerate(game.board):
        if p:
            x[p - 1 if p > 0 else 6 - p, sq] = 1.0
    x[14, :] = game.ply / game.max_plies
    x[15, :] = game.no_capture / game.no_capture_limit
    if side_plane and game.side > 0:
        x[16, :] = 1.0
    return x.reshape(n, 10, 9)


PIECE_CODES = np.array([1, 2, 3, 4, 5, 6, 7, -1, -2, -3, -4, -5, -6, -7], np.int8)


def encode_batch(boards, sides, plies, nocaps, max_plies, nc_limit):
    """训练用的向量化编码。boards: (B,90) int8。返回 (B,17,10,9) float32。"""
    b = len(boards)
    x = np.zeros((b, IN_PLANES + 1, 90), np.float32)
    x[:, :14] = boards[:, None, :] == PIECE_CODES[None, :, None]
    x[:, 14] = (plies / max_plies)[:, None]
    x[:, 15] = (nocaps / nc_limit)[:, None]
    x[:, 16] = (sides > 0)[:, None]
    return x.reshape(b, IN_PLANES + 1, 10, 9)


class ResBlock(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.c1 = nn.Conv2d(ch, ch, 3, padding=1, bias=False)
        self.b1 = nn.GroupNorm(8, ch)
        self.c2 = nn.Conv2d(ch, ch, 3, padding=1, bias=False)
        self.b2 = nn.GroupNorm(8, ch)

    def forward(self, x):
        y = torch.relu(self.b1(self.c1(x)))
        y = self.b2(self.c2(y))
        return torch.relu(x + y)


class Net(nn.Module):
    def __init__(self, channels=64, blocks=4, in_planes=IN_PLANES, value_tanh=False):
        super().__init__()
        self.value_tanh = value_tanh
        self.stem = nn.Sequential(nn.Conv2d(in_planes, channels, 3, padding=1, bias=False),
                                  nn.GroupNorm(8, channels), nn.ReLU())
        self.body = nn.Sequential(*[ResBlock(channels) for _ in range(blocks)])
        self.p_head = nn.Sequential(nn.Conv2d(channels, 4, 1, bias=False), nn.GroupNorm(1, 4), nn.ReLU(),
                                    nn.Flatten(), nn.Linear(4 * 90, N_ACTIONS))
        self.v_head = nn.Sequential(nn.Conv2d(channels, 2, 1, bias=False), nn.GroupNorm(1, 2), nn.ReLU(),
                                    nn.Flatten(), nn.Linear(2 * 90, 128), nn.ReLU(), nn.Linear(128, 1))

    def forward(self, x):
        h = self.body(self.stem(x))
        v = self.v_head(h).squeeze(-1)
        if self.value_tanh:
            v = torch.tanh(v)
        return self.p_head(h), v

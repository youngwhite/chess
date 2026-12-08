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


# ---------------------------------------------------------------------- 渐进式扩网络
# 两种扩法都严格保持网络函数不变（同一局面输出相同的走法概率和价值），
# 扩完接着训练，旧网络学到的东西一点不丢，新增的容量在后续训练中慢慢用起来。

def arch_of(state_dict):
    """从权重推断网络结构：返回 (通道数, 残差块数, 输入平面数)。"""
    w = state_dict["stem.0.weight"]
    blocks = len({k.split(".")[1] for k in state_dict if k.startswith("body.")})
    return int(w.shape[0]), blocks, int(w.shape[1])


def net_from_state(state_dict, value_tanh=True):
    """按权重的结构建网络并加载（用于读取不同阶段、不同大小的快照）。"""
    ch, bl, inp = arch_of(state_dict)
    net = Net(ch, bl, in_planes=inp, value_tanh=value_tanh)
    net.load_state_dict({k: v.float() for k, v in state_dict.items()})
    return net


def deepen(net, blocks):
    """在主干末尾追加残差块。新块第二个归一化层的缩放和偏置都置 0：
    块的输出 relu(x + 0) = x（x 来自上一层 ReLU，本身非负），所以新块一开始是恒等映射。"""
    ch = net.stem[0].out_channels
    old = len(net.body)
    if blocks <= old:
        return net
    new = Net(ch, blocks, in_planes=net.stem[0].in_channels, value_tanh=net.value_tanh)
    sd = net.state_dict()
    new_sd = new.state_dict()
    for k, v in sd.items():
        new_sd[k] = v.clone()
    for i in range(old, blocks):
        new_sd[f"body.{i}.b2.weight"].zero_()
        new_sd[f"body.{i}.b2.bias"].zero_()
    new.load_state_dict(new_sd)
    return new


def widen(net, channels, noise=1e-3, generator=None):
    """把主干通道数扩成整数倍（Net2WiderNet）：每个旧通道复制成 r 份。

    - 产生这些通道的卷积：输出维度按复制关系照抄；
    - 读取这些通道的卷积：输入维度复制后除以 r，r 份加起来等于原来的权重；
      再加一点和为 0 的扰动打破对称（否则复制出的通道永远学得一模一样），函数仍然不变；
    - GroupNorm：新的第 k 组恰好是旧第 k 组每个通道各 r 份，组内均值、方差不变。
    """
    ch = net.stem[0].out_channels
    if channels == ch:
        return net
    if channels % ch:
        raise ValueError(f"加宽只支持整数倍：{ch} → {channels}")
    r = channels // ch
    idx = torch.arange(channels) // r          # 新通道 j 来自旧通道 j // r（保证分组对应）
    sd = net.state_dict()
    new = Net(channels, len(net.body), in_planes=net.stem[0].in_channels, value_tanh=net.value_tanh)
    out = {}

    def split_in(w):
        """输入维度复制 r 份并分摊；加和为 0 的扰动。w: [out, ch, ...]"""
        w = w[:, idx] / r
        eps = torch.randn(w.shape, generator=generator) * noise * (w.std() + 1e-8)
        eps = eps.view(w.shape[0], ch, r, *w.shape[2:])
        eps = eps - eps.mean(dim=2, keepdim=True)
        return w + eps.view(w.shape)

    for k, v in sd.items():
        v = v.clone()
        if k == "stem.0.weight":                                   # [C, in, 3, 3]：只扩输出
            v = v[idx]
        elif k.startswith("body.") and k.endswith(("c1.weight", "c2.weight")):   # [C, C, 3, 3]
            v = split_in(v[idx])
        elif k in ("p_head.0.weight", "v_head.0.weight"):          # [4 或 2, C, 1, 1]：只扩输入
            v = split_in(v)
        elif (k.startswith("stem.1.") or (k.startswith("body.") and (".b1." in k or ".b2." in k))):
            v = v[idx]                                             # 主干 GroupNorm 的逐通道参数
        out[k] = v
    new.load_state_dict(out)
    return new


def grow(net, channels, blocks, generator=None):
    """先加宽再加深，得到 channels × blocks 的网络，函数与原网络相同。"""
    return deepen(widen(net, channels, generator=generator), blocks)

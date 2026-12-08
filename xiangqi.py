"""中国象棋规则引擎。

棋盘为 10 行 x 9 列，sq = r * 9 + c，r=0 为上方（黑方底线），r=9 为下方（红方底线）。
棋子编码：红方正数、黑方负数；1帥 2仕 3相 4傌 5俥 6炮 7兵。
走法编码：move = from_sq * 90 + to_sq（共 8100 种）。
"""

K, A, B, N, R, C, P = 1, 2, 3, 4, 5, 6, 7
RED, BLACK = 1, -1
N_ACTIONS = 90 * 90

INIT_FEN = "rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/9/RNBAKABNR"
FEN_MAP = {"k": K, "a": A, "b": B, "n": N, "r": R, "c": C, "p": P}

NAMES = {1: "帥", 2: "仕", 3: "相", 4: "傌", 5: "俥", 6: "炮", 7: "兵",
         -1: "將", -2: "士", -3: "象", -4: "馬", -5: "車", -6: "砲", -7: "卒"}
CN_NUM = "一二三四五六七八九"
PIECE_VALUE = {K: 0.0, A: 2.0, B: 2.0, N: 4.0, R: 9.0, C: 4.5, P: 1.0}

# 重复局面判定用的 Zobrist 哈希：每个(格子, 棋子)一个随机 64 位数，轮到黑走再异或一个
import random as _random
_zr = _random.Random(20261206)
ZOBRIST = [[_zr.getrandbits(64) for _ in range(15)] for _ in range(90)]   # 下标 piece + 7
Z_SIDE = _zr.getrandbits(64)
REPEAT_LIMIT = 3   # 同一局面（同一方走）不许第 3 次出现：会造成第 3 次重复的着法不合法


def board_hash(board, side):
    h = 0 if side == 1 else Z_SIDE
    for sq, p in enumerate(board):
        if p:
            h ^= ZOBRIST[sq][p + 7]
    return h


ORTH = ((1, 0), (-1, 0), (0, 1), (0, -1))
DIAG = ((1, 1), (1, -1), (-1, 1), (-1, -1))
# 马走日：(位移), (马腿相对马的位置)
HORSE = (((2, 1), (1, 0)), ((2, -1), (1, 0)), ((-2, 1), (-1, 0)), ((-2, -1), (-1, 0)),
         ((1, 2), (0, 1)), ((-1, 2), (0, 1)), ((1, -2), (0, -1)), ((-1, -2), (0, -1)))


def parse_fen(fen):
    board = []
    for row in fen.split("/"):
        for ch in row:
            if ch.isdigit():
                board.extend([0] * int(ch))
            else:
                v = FEN_MAP[ch.lower()]
                board.append(v if ch.isupper() else -v)
    assert len(board) == 90
    return board


def in_board(r, c):
    return 0 <= r < 10 and 0 <= c < 9


def in_palace(r, c, side):
    return 3 <= c <= 5 and ((7 <= r <= 9) if side > 0 else (0 <= r <= 2))


def own_half(r, side):
    return r >= 5 if side > 0 else r <= 4


def gen_pseudo(board, side):
    moves = []
    for sq in range(90):
        p = board[sq]
        if p * side <= 0:
            continue
        t = p if p > 0 else -p
        r, c = divmod(sq, 9)
        base = sq * 90
        if t == R or t == C:
            for dr, dc in ORTH:
                nr, nc = r + dr, c + dc
                jumped = False
                while 0 <= nr < 10 and 0 <= nc < 9:
                    q = board[nr * 9 + nc]
                    if not jumped:
                        if q == 0:
                            moves.append(base + nr * 9 + nc)
                        else:
                            if t == R:
                                if q * side < 0:
                                    moves.append(base + nr * 9 + nc)
                                break
                            jumped = True
                    else:
                        if q != 0:
                            if q * side < 0:
                                moves.append(base + nr * 9 + nc)
                            break
                    nr += dr
                    nc += dc
        elif t == N:
            for (dr, dc), (lr, lc) in HORSE:
                nr, nc = r + dr, c + dc
                if 0 <= nr < 10 and 0 <= nc < 9 and board[(r + lr) * 9 + c + lc] == 0:
                    to = nr * 9 + nc
                    if board[to] * side <= 0:
                        moves.append(base + to)
        elif t == P:
            fwd = -1 if side > 0 else 1
            nr = r + fwd
            if 0 <= nr < 10 and board[nr * 9 + c] * side <= 0:
                moves.append(base + nr * 9 + c)
            if not own_half(r, side):
                for dc in (-1, 1):
                    nc = c + dc
                    if 0 <= nc < 9 and board[r * 9 + nc] * side <= 0:
                        moves.append(base + r * 9 + nc)
        elif t == K:
            for dr, dc in ORTH:
                nr, nc = r + dr, c + dc
                if in_palace(nr, nc, side) and board[nr * 9 + nc] * side <= 0:
                    moves.append(base + nr * 9 + nc)
        elif t == A:
            for dr, dc in DIAG:
                nr, nc = r + dr, c + dc
                if in_palace(nr, nc, side) and board[nr * 9 + nc] * side <= 0:
                    moves.append(base + nr * 9 + nc)
        elif t == B:
            for dr, dc in DIAG:
                nr, nc = r + 2 * dr, c + 2 * dc
                if (0 <= nr < 10 and 0 <= nc < 9 and own_half(nr, side)
                        and board[(r + dr) * 9 + c + dc] == 0 and board[nr * 9 + nc] * side <= 0):
                    moves.append(base + nr * 9 + nc)
    return moves


def is_attacked(board, sq, by):
    """sq 处的棋子是否被 by 方攻击（含将帅照面）。"""
    r, c = divmod(sq, 9)
    # 车、炮、将帅照面
    for dr, dc in ORTH:
        nr, nc = r + dr, c + dc
        screen = False
        while 0 <= nr < 10 and 0 <= nc < 9:
            q = board[nr * 9 + nc]
            if q != 0:
                if not screen:
                    if q == by * R or (q == by * K and dc == 0):
                        return True
                    screen = True
                else:
                    if q == by * C:
                        return True
                    break
            nr += dr
            nc += dc
    # 马
    for (dr, dc), (lr, lc) in HORSE:
        hr, hc = r - dr, c - dc
        if 0 <= hr < 10 and 0 <= hc < 9 and board[hr * 9 + hc] == by * N \
                and board[(hr + lr) * 9 + hc + lc] == 0:
            return True
    # 兵
    fwd = -1 if by > 0 else 1
    pr = r - fwd
    if 0 <= pr < 10 and board[pr * 9 + c] == by * P:
        return True
    if not own_half(r, by):
        for dc in (-1, 1):
            nc = c + dc
            if 0 <= nc < 9 and board[r * 9 + nc] == by * P:
                return True
    return False


class Game:
    def __init__(self, max_plies=300, no_capture_limit=120, fen=INIT_FEN):
        self.board = parse_fen(fen)
        self.side = RED
        self.ply = 0
        self.no_capture = 0
        self.max_plies = max_plies
        self.no_capture_limit = no_capture_limit
        self.kings = {RED: self.board.index(K), BLACK: self.board.index(-K)}
        self.moves = []
        self._legal = None
        # 上次吃子以来每个局面的哈希，和“走到这个局面的那步是否将军”（吃子后之前的局面不可能再出现，清空）
        self.keys = [board_hash(self.board, self.side)]
        self.chk = [self.in_check()]

    def copy(self, keep_moves=False):
        g = Game.__new__(Game)
        g.board = self.board[:]
        g.side = self.side
        g.ply = self.ply
        g.no_capture = self.no_capture
        g.max_plies = self.max_plies
        g.no_capture_limit = self.no_capture_limit
        g.kings = dict(self.kings)
        g.moves = self.moves[:] if keep_moves else []
        g._legal = self._legal
        g.keys = self.keys[:]
        g.chk = self.chk[:]
        return g

    def in_check(self, side=None):
        side = side or self.side
        return is_attacked(self.board, self.kings[side], -side)

    def legal_moves(self):
        if self._legal is not None:
            return self._legal
        board, side = self.board, self.side
        res = []
        for m in gen_pseudo(board, side):
            fr, to = divmod(m, 90)
            p, cap = board[fr], board[to]
            board[to], board[fr] = p, 0
            ksq = to if p == side * K else self.kings[side]
            if not is_attacked(board, ksq, -side):
                res.append(m)
            board[fr], board[to] = p, cap
        res = self._no_third_repeat(res)
        self._legal = res
        return res

    def _no_third_repeat(self, moves):
        """禁止第三次重复：走完会让同一局面（同一方走）第 REPEAT_LIMIT 次出现的着法不合法，必须变着。
        万一所有着法都会造成重复，就不禁（走完由 repetition() 判：长将判负，否则判和）。"""
        keys = self.keys
        if len(keys) < 4:
            return moves
        board, h0, need = self.board, keys[-1] ^ Z_SIDE, REPEAT_LIMIT - 1
        out = []
        for m in moves:
            fr, to = divmod(m, 90)
            if board[to]:                  # 吃子后的局面以前不可能出现过
                out.append(m)
                continue
            p = board[fr]
            if keys.count(h0 ^ ZOBRIST[fr][p + 7] ^ ZOBRIST[to][p + 7]) < need:
                out.append(m)
        return out or moves

    def push(self, m):
        fr, to = divmod(m, 90)
        p, cap = self.board[fr], self.board[to]
        self.board[to], self.board[fr] = p, 0
        if p == self.side * K:
            self.kings[self.side] = to
        h = self.keys[-1] ^ ZOBRIST[fr][p + 7] ^ ZOBRIST[to][p + 7] ^ Z_SIDE
        if cap:
            h ^= ZOBRIST[to][cap + 7]
        self.side = -self.side
        self.ply += 1
        self.no_capture = 0 if cap else self.no_capture + 1
        self.moves.append(m)
        self._legal = None
        chk = is_attacked(self.board, self.kings[self.side], -self.side)
        if cap:
            self.keys, self.chk = [h], [chk]
        else:
            self.keys.append(h)
            self.chk.append(chk)
        return cap

    def repetition(self):
        """同一局面（同一方走）第 REPEAT_LIMIT 次出现时判定，返回 (winner, reason)；否则 None。
        正常情况下第三次重复的着法已经被 legal_moves 禁掉了，只有所有着法都会重复时才会走到这里。
        看最近一次重复的那个循环：一方每步都在将军、另一方不是 → 长将方判负；否则判和。
        （只管长将；长捉等更细的规则没有实现，按和棋处理。）"""
        keys, n = self.keys, len(self.keys)
        if n < 5:
            return None
        h, seen, prev = keys[-1], 1, None
        for j in range(n - 3, -1, -2):   # 同一方走的局面隔两步出现
            if keys[j] == h:
                seen += 1
                prev = j if prev is None else prev
        if seen < REPEAT_LIMIT:
            return None
        allchk = {RED: True, BLACK: True}
        for i in range(prev + 1, n):     # 循环里的每一步：走到局面 i 的是局面 i 走子方的对手
            mover = self.side if (n - 1 - i) % 2 else -self.side
            if not self.chk[i]:
                allchk[mover] = False
        if allchk[RED] != allchk[BLACK]:
            loser = RED if allchk[RED] else BLACK
            return -loser, "长将判负"
        return 0, "重复局面"

    def status(self):
        """返回 (done, winner, reason)。winner: 1 红胜, -1 黑胜, 0 和。"""
        if not self.legal_moves():
            return True, -self.side, ("将死" if self.in_check() else "困毙")
        rep = self.repetition()
        if rep:
            return True, rep[0], rep[1]
        if self.ply >= self.max_plies:
            return True, 0, "超步数"
        if self.no_capture >= self.no_capture_limit:
            return True, 0, "无吃子"
        return False, None, None

    def material(self):
        s = 0.0
        for p in self.board:
            if p:
                s += PIECE_VALUE[abs(p)] * (1 if p > 0 else -1)
        return s


def notation(board, m):
    """走子前的局面 + 走法 -> 中文记谱（如 炮二平五 / 马8进7）。"""
    fr, to = divmod(m, 90)
    p = board[fr]
    side = 1 if p > 0 else -1
    t = abs(p)
    r, c = divmod(fr, 9)
    tr, tc = divmod(to, 9)

    def fileno(col):
        return 9 - col if side > 0 else col + 1

    def num(n):
        return CN_NUM[n - 1] if side > 0 else str(n)

    name = NAMES[p]
    same = [rr for rr in range(10) if board[rr * 9 + c] == p]
    if len(same) >= 2:
        order = sorted(same) if side > 0 else sorted(same, reverse=True)
        idx = order.index(r)
        if len(same) == 2:
            head = ("前", "后")[idx] + name
        elif len(same) == 3:
            head = ("前", "中", "后")[idx] + name
        else:
            head = num(idx + 1) + name
    else:
        head = name + num(fileno(c))
    if tr == r:
        return head + "平" + num(fileno(tc))
    fwd = (tr < r) if side > 0 else (tr > r)
    act = "进" if fwd else "退"
    if t in (N, B, A):
        return head + act + num(fileno(tc))
    return head + act + num(abs(tr - r))


def perft(game, depth):
    if depth == 0:
        return 1
    total = 0
    for m in game.legal_moves():
        g2 = Game.__new__(Game)
        g2.__dict__.update(game.__dict__)
        g2.board = game.board[:]
        g2.kings = dict(game.kings)
        g2.moves = []
        g2._legal = None
        g2.push(m)
        total += perft(g2, depth - 1)
    return total


if __name__ == "__main__":
    import time
    g = Game()
    t = time.time()
    # 标准初始局面 perft: 44, 1920, 79666
    print([perft(g, d) for d in (1, 2, 3)], f"{time.time() - t:.2f}s")

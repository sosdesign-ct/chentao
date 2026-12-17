import numpy as np
import torch
from collections import deque, namedtuple

Experience = namedtuple('Experience',
                        ['state', 'action', 'reward', 'next_state', 'done'])


class UniformReplayBuffer:
    """均匀采样回放（基线 agent 需要）"""
    def __init__(self, capacity, seed=42, device=None):
        self.capacity = int(capacity)
        self.device = device or torch.device("cpu")
        self.buffer = [None] * self.capacity
        self.position = 0
        self.size = 0
        self.rng = np.random.default_rng(seed)

    def push(self, experience):
        self.buffer[self.position] = experience
        self.position = (self.position + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size):
        """与 PER.sample 同构的返回（seq_* 键 + is_weight + 单帧兼容键），
        保证所有 agent 在 uniform / per 两种回放策略下都能直接消费。"""
        if self.size < batch_size:
            return None
        idx = self.rng.choice(self.size, size=batch_size, replace=False)
        batch = [self.buffer[i] for i in idx]
        d = dict(
            seq_obs=[e.state for e in batch],
            seq_next=[e.next_state for e in batch],
            seq_act=torch.as_tensor([float(e.action) for e in batch]).float().to(self.device),
            seq_rew=torch.as_tensor([float(e.reward) for e in batch]).float().to(self.device),
            seq_done=torch.as_tensor([bool(e.done) for e in batch]).to(self.device),
            indices=idx,
            is_weight=torch.ones(batch_size).to(self.device),   # 均匀采样 IS 权重恒为 1
        )
        # 单帧兼容键（同 PER._single_frame_view：仅当 state 为 1D 单帧时构建）
        try:
            s0 = np.asarray(batch[0].state, dtype=np.float32)
            n0 = np.asarray(batch[0].next_state, dtype=np.float32)
            if s0.ndim == 1 and n0.ndim == 1:
                d.update(
                    states=torch.as_tensor(np.stack([np.asarray(e.state, dtype=np.float32) for e in batch])).to(self.device),
                    actions=torch.as_tensor(np.asarray([e.action for e in batch], dtype=np.float32)).to(self.device),
                    rewards=torch.as_tensor(np.asarray([e.reward for e in batch], dtype=np.float32)).to(self.device),
                    next_states=torch.as_tensor(np.stack([np.asarray(e.next_state, dtype=np.float32) for e in batch])).to(self.device),
                    dones=torch.as_tensor(np.asarray([bool(e.done) for e in batch], dtype=bool)).to(self.device),
                )
        except Exception:
            pass
        return d

    def update_priorities(self, indices, priorities):
        pass  # 均匀采样无需更新优先级

    def __len__(self):
        return self.size

    def ready(self, batch_size):
        return self.size >= batch_size


class SumTree:
    """优先级前缀和树（数组实现的完全二叉树）"""
    def __init__(self, capacity):
        self.capacity = capacity
        self.tree = np.zeros(2 * capacity-1)
        self.data = np.zeros(capacity, dtype=object)
        self.n_entries = 0
        self.write = 0

    def _propagate(self, idx: int, change: float):
        """自底向上更新父节点（非递归）"""
        while idx != 0:
            parent = (idx - 1) // 2
            self.tree[parent] += change
            idx = parent

    def update(self, idx: int, priority: float):
        """更新叶子并向上传播（非递归）"""
        change = priority - self.tree[self.capacity-1 + idx]
        self.tree[self.capacity-1 + idx] = priority
        self._propagate(self.capacity-1 + idx, change)

    def add(self, idx: int, priority: float):
        """idx 就是 0-based 叶子序号，不用再偏移"""
        node_idx = (self.capacity - 1) + idx
        change = priority - self.tree[node_idx]   # 先算差值
        self.tree[node_idx] = priority
        self._propagate(node_idx, change)

    def _retrieve(self, idx, s):
        left = 2 * idx + 1
        right = left + 1
        if left >= len(self.tree):
            return idx
        if s <= self.tree[left]:
            return self._retrieve(left, s)
        else:
            return self._retrieve(right, s - self.tree[left])

    def get(self, s):
        idx = self._retrieve(0, s)
        dataIdx = idx - (self.capacity - 1)
        return dataIdx, self.tree[idx]

    def total(self):
        return self.tree[0]

class PrioritizedLatestReplayBuffer:
    """
    PER + LER 混合，支持单步 & 序列采样
    内部按 episode 存；SumTree 只存优先级，样本用环形索引反查
    """
    def __init__(self, capacity, alpha=0.6, beta=0.4, latest=10_000,
                 seq_len=20, device=None, seed=None):
        self.capacity   = int(capacity)
        self.device     = device or torch.device('cpu')
        self.alpha      = alpha
        self.beta       = beta
        self.latest     = int(latest)
        self.seq_len    = seq_len
        self.rng        = np.random.default_rng(seed)

        # -------- 数据区：按 episode 存 --------
        self.episodes   = deque(maxlen=self.capacity)             # deque[Experience]
        self.cur_ep     = 0               # 当前 episode 下标
        self.cur_frame  = 0               # 当前 episode 内帧
        self.size       = 0               # 总样本数

        # -------- 环形索引 --------
        self.head       = 0               # 下一个写入位置（0~capacity-1）
        self.index_map  = {}              # flat_idx -> (ep, frame) 反查表

        # -------- PER 树 --------
        self.tree       = SumTree(self.capacity)
        self.max_prio   = 1.0
        self.min_prio   = 1e-3

        # -------- LER 最新段 --------
        self.newest_idx = deque(maxlen=self.latest)   # (ep,frame) 二元组
        self.push_records = {}
        # 环形淘汰：episode id 单调递增（popleft 后 len(episodes) 会变，不可作 id）
        self.oldest_ep_id = 0
        self._next_ep_id  = 0

        # -------- 演示通道：特权演示帧的环形索引集合 + 初始高优先级 --------
        self.demo_flats = set()
        self.demo_prio  = 100.0     # 原始优先级；^0.6 后为常规样本的 ~16 倍
        # 环段热集：穿环段演示帧（train.py 标记），采样时优先占用演示份额
        self.demo_flats_hot = set()
        # PER 封顶：死亡转移的 TD 误差过大（^0.6 后可为常规样本的百倍）会
        # 垄断采样树；封顶后死亡邻域仍被重采样，但浓度有界
        self.prio_cap = 100.0

    # -------------------- 写入 --------------------
    def push(self, experience, demo=False, hot=False):
        if not self.episodes:                       # 首次
            self.episodes.append(deque(maxlen=None))
            self.cur_ep = self._next_ep_id
            self._next_ep_id += 1
            self.cur_frame = 0

        self.episodes[-1].append(experience)
        flat_idx = self.head
        # 环形 head 复用旧槽位时清掉过期 demo 标记
        self.demo_flats.discard(flat_idx)
        self.demo_flats_hot.discard(flat_idx)
        self.index_map[flat_idx] = (self.cur_ep, self.cur_frame)
        self.newest_idx.append((self.cur_ep, self.cur_frame))
        # 1. 记录「(ep, frame) → 环形索引」
        self.push_records[(self.cur_ep, self.cur_frame)] = flat_idx
        # 优先级写入 SumTree（演示帧初始高优先级，之后随 TD 误差正常竞争）
        prio = (self.demo_prio if demo else self.max_prio) ** self.alpha
        if demo:
            self.demo_flats.add(flat_idx)
            if hot:
                self.demo_flats_hot.add(flat_idx)
        self.tree.add(flat_idx, prio)         # 样本本体不放树
        self.head = (self.head + 1) % self.capacity
        self.cur_frame += 1
        self.size += 1

        # 超容量时丢弃最老 episode（环形，O(回合长度)；size 正确递减）
        while self.size > self.capacity and len(self.episodes) > 1:
            self._drop_oldest_episode()

    def new_episode(self):
        self.episodes.append(deque(maxlen=None))
        self.cur_ep    = self._next_ep_id   # 单调递增 id（len 会因淘汰变化）
        self._next_ep_id += 1
        self.cur_frame = 0


    def _drop_oldest_episode(self):
        """淘汰最老 episode（环形）：O(回合长度)，正确递减 size。"""
        if not self.episodes:
            return
        ep_len = len(self.episodes[0])
        if ep_len == 0:
            self.episodes.popleft()
            self.oldest_ep_id += 1
            return
        ep_id = self.oldest_ep_id
        for frame in range(ep_len):
            flat_idx = self.push_records.pop((ep_id, frame), None)
            if flat_idx is not None:
                self.index_map.pop(flat_idx, None)
                self.demo_flats.discard(flat_idx)      # 演示帧随宿主一起淘汰
                self.demo_flats_hot.discard(flat_idx)  # 热集同步淘汰
                try:
                    self.tree.update(flat_idx, 0.0)
                except Exception:
                    pass
        self.episodes.popleft()
        self.oldest_ep_id += 1
        self.size -= ep_len

    # -------------------- 单步采样 --------------------
    def sample(self, batch_size):
        if self.size < batch_size:
            return None
        
        # 1. 最新样本区（可扩展，目前设为 0）
        latest_size = 0                      # 如需最新样本，改这里
        per_size    = batch_size - latest_size

        idx = []

        # 2. 最新样本（均匀抽）
        if latest_size:
            latest_idx = self.rng.choice(len(self.newest_idx), size=latest_size, replace=False)
            idx.extend([self._flat_index(*self.newest_idx[i]) for i in latest_idx])

        # 3. 优先抽取：在整个 [0, total) 区间随机打点
        total   = self.tree.total()                              # 根节点值
        assert 0 < total < 1e15, f"total={total} out of uniform range"
        s_vals  = self.rng.uniform(0, total, size=per_size)    # 按优先级比例采样
        idx_pri = [self.tree.get(s)[0] for s in s_vals]
        idx.extend(idx_pri)

        # 4. 计算 IS 权重
        leaf_nodes = np.array(idx) + (self.tree.capacity - 1)  # 叶子在树里的位置
        probs = self.tree.tree[leaf_nodes].astype(np.float64)
        np.clip(probs, 1e-8, None, out=probs)
        probs /= self.tree.total()                               # 归一化概率 P(i)

        is_weights = (self.size * probs) ** (-self.beta)       # IS 权重
        is_weights /= is_weights.max()                         # 归一化到 [0,1]

        # 5. 拼 batch
        batch = [self._get_exp(i) for i in idx]
        seq_obs, seq_nxt, seq_a, seq_r, seq_d = [], [], [], [], []
        for exp in batch:
            seq_obs.append(exp.state)
            seq_nxt.append(exp.next_state)
            seq_a.append(exp.action)
            seq_r.append(exp.reward)
            seq_d.append(exp.done)

        return dict(
            seq_obs = seq_obs,                       # List[List[Tensor]] 保持原结构
            seq_next=seq_nxt,
            seq_act = torch.FloatTensor(seq_a).to(self.device),
            seq_rew = torch.FloatTensor(seq_r).to(self.device),
            seq_done= torch.BoolTensor(seq_d).to(self.device),
            indices = idx,                           # 用于后续 update_priorities
            is_weight=torch.FloatTensor(is_weights).to(self.device),
            **self._single_frame_view(batch),        # 单帧 agent（MLP/SAC）兼容键
        )

    # -------------------- 采样层演示混合 --------------------
    def sample_mixed(self, batch_size, demo_frac=0.125):
        """采样层混合：每批强制 demo_frac 比例从演示帧均匀抽取（保底份额，
        不受优先级竞争影响），其余走正常优先级树。返回结构与 sample() 完全
        一致（含单帧视图键），三个 agent 无感替换。
        demo_frac<=0 或缓冲区无演示帧时退化为 sample()。"""
        if self.size < batch_size:
            return None
        if demo_frac <= 0 or not self.demo_flats:
            return self.sample(batch_size)
        n_demo = int(round(batch_size * demo_frac))
        n_demo = max(0, min(n_demo, len(self.demo_flats)))
        picked = []            # 强制演示份额的索引（BC 掩码的依据）
        if n_demo:
            # 热集份额封顶 60%：穿环帧优先但不过量，冷帧至少 40%，
            # 保住"净空选口"监督不被穿越帧挤占
            n_hot = min(int(round(n_demo * 0.6)), len(self.demo_flats_hot))
            if n_hot:
                picked += [int(x) for x in np.atleast_1d(
                    self.rng.choice(list(self.demo_flats_hot), size=n_hot, replace=False))]
            if len(picked) < n_demo:
                # 余量从纯冷帧抽（热帧再抽会突破 60% 上限）；冷帧不足再回退全体
                cool = list(self.demo_flats - self.demo_flats_hot)
                n_rest = n_demo - len(picked)
                pool = cool if len(cool) >= n_rest else list(self.demo_flats.difference(picked))
                n_rest = min(n_rest, len(pool))
                if n_rest:
                    picked += [int(x) for x in np.atleast_1d(
                        self.rng.choice(pool, size=n_rest, replace=False))]
        n_per = batch_size - len(picked)
        total = self.tree.total()
        assert 0 < total < 1e15, f"total={total} out of uniform range"
        s_vals = self.rng.uniform(0, total, size=n_per)
        idx = picked + [self.tree.get(s)[0] for s in s_vals]
        demo_pick = set(picked)

        # IS 权重：演示项按其树内概率统一计算（与 sample() 同式；高优先级
        # → probs 大 → is_w 小，重要性校正方向正确）
        leaf_nodes = np.array(idx) + (self.tree.capacity - 1)
        probs = self.tree.tree[leaf_nodes].astype(np.float64)
        np.clip(probs, 1e-8, None, out=probs)
        probs /= self.tree.total()
        is_weights = (self.size * probs) ** (-self.beta)
        is_weights /= is_weights.max()

        batch = [self._get_exp(i) for i in idx]
        seq_obs, seq_nxt, seq_a, seq_r, seq_d = [], [], [], [], []
        for exp in batch:
            seq_obs.append(exp.state)
            seq_nxt.append(exp.next_state)
            seq_a.append(exp.action)
            seq_r.append(exp.reward)
            seq_d.append(exp.done)
        return dict(
            seq_obs=seq_obs,
            seq_next=seq_nxt,
            seq_act=torch.FloatTensor(seq_a).to(self.device),
            seq_rew=torch.FloatTensor(seq_r).to(self.device),
            seq_done=torch.BoolTensor(seq_d).to(self.device),
            indices=idx,
            is_weight=torch.FloatTensor(is_weights).to(self.device),
            demo_mask=torch.BoolTensor([i in demo_pick for i in idx]).to(self.device),  # BC 掩码
            **self._single_frame_view(batch),
        )

    def _single_frame_view(self, batch):
        """单帧 agent（td3.py / agent_sac.py 读 'states' 等键）兼容层。
        仅当存储的 state 本身是 1D 单帧时构建——序列 agent（TD3-ATT/DDPG 存的是
        32 帧窗口）自动跳过，不产生额外拷贝。"""
        try:
            s0 = np.asarray(batch[0].state, dtype=np.float32)
            n0 = np.asarray(batch[0].next_state, dtype=np.float32)
            if s0.ndim == 1 and n0.ndim == 1:
                return dict(
                    states=torch.as_tensor(
                        np.stack([np.asarray(e.state, dtype=np.float32) for e in batch])).to(self.device),
                    actions=torch.as_tensor(
                        np.asarray([e.action for e in batch], dtype=np.float32)).to(self.device),
                    rewards=torch.as_tensor(
                        np.asarray([e.reward for e in batch], dtype=np.float32)).to(self.device),
                    next_states=torch.as_tensor(
                        np.stack([np.asarray(e.next_state, dtype=np.float32) for e in batch])).to(self.device),
                    dones=torch.as_tensor(
                        np.asarray([bool(e.done) for e in batch], dtype=bool)).to(self.device),
                )
        except Exception:
            pass
        return {}
    # -------------------- 序列采样 --------------------
    def sample_sequence(self, batch_size, seq_len=None):
        seq_len = seq_len or self.seq_len
        if self.size < batch_size * seq_len:
            return None

        idx_ep, idx_frame = [], []
        while len(idx_ep) < batch_size:
            ep_i = self.rng.integers(0, len(self.episodes))
            ep   = self.episodes[ep_i]
            if len(ep) < seq_len:
                continue
            start = self.rng.integers(0, len(ep) - seq_len + 1)
            idx_ep.append(ep_i)
            idx_frame.append(start)

        seq_obs, seq_nxt, seq_a, seq_r, seq_d = [], [], [], [], []
        flat_indices = []                                    # 环形索引
        for ep_i, start in zip(idx_ep, idx_frame):
            seq = [self.episodes[ep_i][start + i] for i in range(seq_len)]
            obs, nxt, a, r, d = zip(*[(s.state, s.next_state, s.action, s.reward, s.done) for s in seq])
            seq_obs.append(list(obs))
            seq_nxt.append(list(nxt))
            seq_a.append(np.array(a))
            seq_r.append(np.array(r))
            seq_d.append(np.array(d))
            # 记录最后一步的环形索引（用于 PER 更新）
            last_flat = self._flat_index(ep_i, start + seq_len - 1)
            flat_indices.append(last_flat)
        return dict(
            seq_obs = seq_obs,
            seq_next=seq_nxt,
            seq_act=torch.FloatTensor(seq_a).to(self.device),
            seq_rew=torch.FloatTensor(seq_r).to(self.device),
            seq_done=torch.BoolTensor(seq_d).to(self.device),
            indices=flat_indices
        )

    # -------------------- 工具 --------------------
    def _flat_index(self, ep, frame):
        """返回写入该样本时的环形索引（采样时反查）"""
        return self.push_records.get((ep, frame), -1)

    def _get_exp(self, flat_idx):
        # 容错：若 flat_idx 在 index_map 中缺失（例如刚被丢弃），退回到一个有效的随机样本
        loc = self.index_map.get(flat_idx, None)
        if loc is None:
            if not self.index_map:
                raise KeyError(flat_idx)
            # 随机选取一个现有的 flat_idx
            valid_flat = self.rng.choice(list(self.index_map.keys()))
            loc = self.index_map[valid_flat]
        ep, frame = loc
        # index_map 存的是绝对 episode id（单调递增）；episodes 是 deque，
        # 淘汰(popleft)后需减去 oldest_ep_id 换算成相对位置
        ep -= self.oldest_ep_id
        if ep < 0 or ep >= len(self.episodes):
            # 已淘汰的过期索引则容错换一个有效样本
            valid_flat = self.rng.choice(list(self.index_map.keys()))
            ep, frame = self.index_map[valid_flat]
            ep -= self.oldest_ep_id
        return self.episodes[ep][frame]

    def _tree_idx(self, flat_idx):
        return flat_idx  # SumTree 内部已处理

    def update_priorities(self, indices, priorities):
        for i, p in zip(indices, priorities):
            prio = (min(np.abs(p), self.prio_cap) + self.min_prio) ** self.alpha   # 封顶
            self.tree.update(i, prio)
            self.max_prio = max(self.max_prio, prio)

    def __len__(self):
        return self.size

# train.py
import sys
import os
if "--mixed_stage" in sys.argv:
    os.environ["MIXED_STAGE"] = "1"   # 必须在 import 环境之前设置
import torch
import numpy as np
from collections import defaultdict, deque
from torch.utils.tensorboard import SummaryWriter
if os.environ.get('MIXED_STAGE', '') == '1':
    from mixed_stage_env import MixedStageEnv as UAVTaskEnv
else:
    from env0312 import UAVTaskEnv
from test_env import TestEnv
from onestage import DispatcherActorCritic, PPO, RolloutBuffer
import os
import glob
import random
import time
import copy
import argparse
import multiprocessing as mp
from torch_geometric.data import Batch
from torch_geometric.data import HeteroData

# 尊重外部设置的 CUDA_VISIBLE_DEVICES（多卡分跑时每卡一个终端各自设置）；
# 未设置时默认 0 号卡，也可用 --gpu N 指定
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")


def numpy_dict_to_heterodata_cpu(obs_dict):
    data = HeteroData()
    data['uav'].x = torch.from_numpy(obs_dict['uav_x'])
    data['task'].x = torch.from_numpy(obs_dict['task_x'])
    data['uav', 'to_task', 'task'].edge_index = torch.from_numpy(obs_dict['u2t_edges']).long()
    data['uav', 'to_task', 'task'].edge_attr = torch.from_numpy(obs_dict['edge_attrs']).float()
    data['task', 'to_uav', 'uav'].edge_index = torch.from_numpy(obs_dict['t2u_edges']).long()
    data['task', 'to_uav', 'uav'].edge_attr = torch.from_numpy(obs_dict['edge_attrs']).float()
    return data


def batch_obs_list_to_device(obs_list, device):
    """
    将多个环境的 obs dict 一次性拼成单个 HeteroData 并整体搬上 GPU。
    等价于 Batch.from_data_list([numpy_dict_to_heterodata_cpu(o) for o in obs_list]).to(device)，
    但只有一次 H2D 传输、无逐样本 HeteroData 构造与合并开销（rollout 热路径提速）。
    """
    uav_lens = [o['uav_x'].shape[0] for o in obs_list]
    task_lens = [o['task_x'].shape[0] for o in obs_list]
    uav_cum = np.concatenate([[0], np.cumsum(uav_lens)])
    task_cum = np.concatenate([[0], np.cumsum(task_lens)])

    u2t_chunks, t2u_chunks, attr_chunks = [], [], []
    for i, o in enumerate(obs_list):
        if o['u2t_edges'].shape[1] == 0:
            continue
        u2t_chunks.append(o['u2t_edges'] + np.array([[uav_cum[i]], [task_cum[i]]]))
        t2u_chunks.append(o['t2u_edges'] + np.array([[task_cum[i]], [uav_cum[i]]]))
        attr_chunks.append(o['edge_attrs'])

    if u2t_chunks:
        u2t = np.concatenate(u2t_chunks, axis=1)
        t2u = np.concatenate(t2u_chunks, axis=1)
        attrs = np.concatenate(attr_chunks, axis=0)
    else:
        u2t = np.zeros((2, 0), dtype=np.int64)
        t2u = np.zeros((2, 0), dtype=np.int64)
        attrs = np.zeros((0, 8), dtype=np.float32)

    data = HeteroData()
    data['uav'].x = torch.from_numpy(np.concatenate([o['uav_x'] for o in obs_list])).to(device)
    data['task'].x = torch.from_numpy(np.concatenate([o['task_x'] for o in obs_list])).to(device)
    data['uav', 'to_task', 'task'].edge_index = torch.from_numpy(
        np.ascontiguousarray(u2t)).long().to(device)
    data['uav', 'to_task', 'task'].edge_attr = torch.from_numpy(
        np.ascontiguousarray(attrs)).to(device)
    data['task', 'to_uav', 'uav'].edge_index = torch.from_numpy(
        np.ascontiguousarray(t2u)).long().to(device)
    data['task', 'to_uav', 'uav'].edge_attr = torch.from_numpy(
        np.ascontiguousarray(attrs)).to(device)

    # 手动补上 Batch.from_data_list 会生成的 ptr / batch，供编码器分段与池化使用
    data['uav'].ptr = torch.from_numpy(uav_cum).long().to(device)
    data['task'].ptr = torch.from_numpy(task_cum).long().to(device)
    data['uav'].batch = torch.from_numpy(
        np.repeat(np.arange(len(obs_list)), uav_lens)).long().to(device)
    data['task'].batch = torch.from_numpy(
        np.repeat(np.arange(len(obs_list)), task_lens)).long().to(device)
    return data


# ---------------- 断点续训：环境种子流 + 主进程 RNG 状态 ----------------
def _collect_resume_state(envs):
    """收集续训状态：各环境 worker 的种子流计数器 + 主进程 RNG。
    保证续训后环境实例序列不回放、不重复，采样/洗牌序列连续。"""
    state = {
        "env_state": envs.get_env_state(),
        "rng": {
            "torch": torch.get_rng_state(),
            "numpy": np.random.get_state(),
            "python": random.getstate(),
        },
    }
    if torch.cuda.is_available():
        state["rng"]["cuda"] = torch.cuda.get_rng_state_all()
    return state


def _restore_resume_rng(rng):
    if not rng:
        return
    if "torch" in rng:
        torch.set_rng_state(rng["torch"].cpu())
    if "numpy" in rng:
        np.random.set_state(rng["numpy"])
    if "python" in rng:
        random.setstate(rng["python"])
    if "cuda" in rng:
        try:
            torch.cuda.set_rng_state_all([s.cpu() for s in rng["cuda"]])
        except Exception:
            print("⚠️ CUDA RNG 状态恢复失败（不影响环境连续性）")


def _find_latest_ckpt(save_dir):
    """找目录下最新断点（ckpt_* 或 emergency_*），按文件名中的 iter 排序。"""
    if not os.path.isdir(save_dir):
        return None
    cands = glob.glob(os.path.join(save_dir, "ckpt_*_iter_*.pth")) + \
            glob.glob(os.path.join(save_dir, "emergency_*_iter_*.pth"))
    if not cands:
        return None

    def iter_of(p):
        return int(p.rsplit("_", 1)[1].split(".")[0])

    return max(cands, key=iter_of)


def get_curriculum_range(stage):
    if stage == 0:
        return (4, 6), (5, 10), 50, 80
    elif stage == 1:
        return (5, 12), (8, 25), 80, 120
    elif stage == 2:
        return (8, 20), (15, 50), 100, 150
    else:
        return (5, 30), (5, 60), 9999, 9999


def should_graduate(ep_rewards, threshold=1.2, window=20):
    if len(ep_rewards) < window:
        return False
    return np.mean(list(ep_rewards)[-window:]) > threshold


class VecEnv:
    def __init__(self, n_uav_range, n_task_range, max_resource,
             world_size=50, max_steps=1000,
             mask_mode="predictive", base_seed=42,
             worker_id=0):
        self.n_uav_range = n_uav_range
        self.n_task_range = n_task_range
        self.max_resource = max_resource
        self.world_size = world_size
        self.max_steps = max_steps
        self.episode_count = 0
        self.worker_id = worker_id
        self.mask_mode = mask_mode                    # ★ 新增
        self.base_seed = base_seed                    # ★ 新增
        self._seed_counter = base_seed * 1000 + worker_id * 100000   # ★ 改这行
        self.env = None
        self.load_buckets = [(1.0, 2.0), (2.0, 3.5), (3.5, 6.0)]

    def update_range(self, n_uav_range, n_task_range):
        self.n_uav_range = n_uav_range
        self.n_task_range = n_task_range

    def get_env_state(self):
        """断点续训用的种子流状态：计数器 + 已完成回合数。"""
        return {"seed_counter": self._seed_counter, "episode_count": self.episode_count}

    def set_env_state(self, state):
        """接续种子流：之后的 reset 从保存的计数器继续，实例不重放。"""
        self._seed_counter = state["seed_counter"]
        self.episode_count = state["episode_count"]

    def _make_env(self, seed=None):
        rng = random.Random()
        if seed is not None:
            rng.seed(seed)

        MAX_TASK_RATIO = 4.0

        if self.n_task_range[1] >= 60:
            weights = [0.3, 0.3, 0.2, 0.2]
            tier = rng.choices(["small", "medium", "large", "xlarge"], weights=weights)[0]
            if tier == "small":
                n_uav = rng.randint(5, 10)
                n_task = rng.randint(5, 20)
            elif tier == "medium":
                n_uav = rng.randint(10, 15)
                n_task = rng.randint(20, 35)
            elif tier == "large":
                n_uav = rng.randint(15, 22)
                n_task = rng.randint(35, 55)
            else:
                n_uav = rng.randint(22, 30)
                n_task = rng.randint(50, 60)
            max_task_allowed = int(n_uav * MAX_TASK_RATIO)
            if n_task > max_task_allowed:
                n_task = max_task_allowed
            n_task = max(self.n_task_range[0], n_task)
        else:
            n_uav = rng.randint(*self.n_uav_range)
            ratio_low, ratio_high = rng.choice(self.load_buckets)
            target_low = max(self.n_task_range[0], int(round(n_uav * ratio_low)))
            target_high = min(self.n_task_range[1], int(round(n_uav * ratio_high)))
            if target_low <= target_high:
                n_task = rng.randint(target_low, target_high)
            else:
                n_task = rng.randint(*self.n_task_range)

        return UAVTaskEnv(
            n_uav=n_uav, n_task=n_task,
            max_resource=self.max_resource,
            world_size=self.world_size,
            max_steps=self.max_steps,
            mask_mode=self.mask_mode,
        )

    def reset(self, seed=None):
        if seed is None:
            self._seed_counter += 1
            seed = self._seed_counter
        self.env = self._make_env(seed)
        obs, _ = self.env.reset(episode_count=self.episode_count, seed=seed)
        return obs

    def step(self, action, current_iter):
        if isinstance(action, torch.Tensor):
            action = action.cpu().numpy()
        obs, reward, done, info = self.env.step(action, current_iter)
        if done:
            info["episode_done"] = True
            info["final_observation"] = obs
            self.episode_count += 1
            self._seed_counter += 1
            obs = self.reset(seed=self._seed_counter)
        else:
            info["episode_done"] = False
        return obs, reward, done, info

    def get_action_mask(self):
        return self.env.get_action_mask()


def worker(remote, parent_remote, init_args, worker_id):
    import os
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    parent_remote.close()
    env = VecEnv(*init_args, worker_id=worker_id)
    while True:
        try:
            cmd, data = remote.recv()
            if cmd == 'step':
                obs, reward, done, info = env.step(data['action'], data['current_iter'])
                mask = env.get_action_mask()
                remote.send((obs, reward, done, info, mask))
            elif cmd == 'reset':
                if data is not None:
                    obs = env.reset(seed=data)
                else:
                    obs = env.reset(seed=env._seed_counter)
                    env._seed_counter += 1
                mask = env.get_action_mask()
                remote.send((obs, mask))
            elif cmd == 'update_range':
                env.update_range(*data)
                remote.send(True)
            elif cmd == 'get_env_state':
                remote.send(env.get_env_state())
            elif cmd == 'set_env_state':
                env.set_env_state(data)
                remote.send(True)
            elif cmd == 'close':
                remote.close()
                break
        except Exception as e:
            print(f"Environment worker {worker_id} exception: {e}")
            import traceback
            traceback.print_exc()
            break


class SubprocVecEnv:
    def __init__(self, num_envs, init_args):
        self.num_envs = num_envs
        self.remotes, self.work_remotes = zip(*[mp.Pipe() for _ in range(num_envs)])
        self.processes = []
        for worker_id, (work_remote, remote) in enumerate(zip(self.work_remotes, self.remotes)):
            p = mp.Process(target=worker, args=(work_remote, remote, init_args, worker_id))
            p.daemon = True
            p.start()
            self.processes.append(p)
            work_remote.close()

    def reset(self, seeds=None):
        if seeds is None:
            seeds = [None] * len(self.remotes)
        for remote, seed in zip(self.remotes, seeds):
            remote.send(('reset', seed))
        results = [remote.recv() for remote in self.remotes]
        obs, masks = zip(*results)
        return list(obs), list(masks)

    def step(self, actions, current_iter):
        for remote, action in zip(self.remotes, actions):
            remote.send(('step', {'action': action, 'current_iter': current_iter}))
        results = [remote.recv() for remote in self.remotes]
        obs, rewards, dones, infos, masks = zip(*results)
        return list(obs), list(rewards), list(dones), list(infos), list(masks)

    def update_range(self, n_uav_range, n_task_range):
        for remote in self.remotes:
            remote.send(('update_range', (n_uav_range, n_task_range)))
        for remote in self.remotes:
            remote.recv()

    def get_env_state(self):
        for remote in self.remotes:
            remote.send(('get_env_state', None))
        return [remote.recv() for remote in self.remotes]

    def set_env_state(self, states):
        for remote, st in zip(self.remotes, states):
            remote.send(('set_env_state', st))
        for remote in self.remotes:
            remote.recv()

    def close(self):
        for remote in self.remotes:
            remote.send(('close', None))
        for p in self.processes:
            p.join()


class TestVecEnv(VecEnv):
    def __init__(self, n_uav_range, n_task_range, max_resource,
                 world_size=50, max_steps=2000, mask_mode="predictive"):
        super().__init__(n_uav_range, n_task_range, max_resource, world_size, max_steps,
                         mask_mode=mask_mode)

    def _make_env(self, seed=None):
        return TestEnv(
            n_uav=self.n_uav_range[0],
            n_task=self.n_task_range[0],
            max_resource=self.max_resource,
            world_size=self.world_size,
            max_steps=self.max_steps,
            mask_mode=self.mask_mode,
        )

    def step(self, action, current_iter=None):
        if isinstance(action, torch.Tensor):
            action = action.cpu().numpy()
        obs, reward, done, info = self.env.step(action, current_iter)
        if done:
            self.episode_count += 1
            info["episode_done"] = True
            info["final_observation"] = obs
            obs = self.reset()
        else:
            info["episode_done"] = False
        return obs, reward, done, info


class MergedBuffer:
    def __init__(self, buffers):
        self.obs = []
        self.masks = []
        self.actions = []
        self.values = []
        logps_list = []
        r_logps_list = []
        returns_list = []
        advs_list = []
        for b in buffers:
            self.obs.extend(b.obs)
            self.masks.extend(b.masks)
            self.actions.extend(b.actions)
            self.values.extend(b.values)
            logps_list.append(b.logps)
            r_logps_list.append(b.r_logps)
            returns_list.append(b.returns)
            advs_list.append(b.advs)
        self.logps = torch.cat(logps_list)
        self.r_logps = torch.cat(r_logps_list)
        self.returns = torch.cat(returns_list)
        raw_advs = torch.cat(advs_list)
        self.advs = (raw_advs - raw_advs.mean()) / (raw_advs.std() + 1e-8)


def _save_train_summary(path, encoder, mask_mode, seed, start_iter, end_iter, total_time_s):
    """训练结束(或中断)时落盘训练时间统计，供论文的效率对照表直接引用。"""
    import json
    n = max(end_iter - start_iter, 1)
    summary = {
        "encoder": encoder,
        "mask_mode": mask_mode,
        "seed": seed,
        "iters_completed": end_iter - start_iter,
        "total_train_time_s": round(total_time_s, 1),
        "avg_iter_time_s": round(total_time_s / n, 2),
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"📊 [Summary] {summary} -> {path}")


def train():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mask_mode", default="predictive",
                        choices=["none", "immediate", "predictive", "predictive_eg",
                                 "random_extra", "random_fixed"],
                        help="predictive_eg=predictive+任务列能量可行性预判(防干完活回不了家); "
                             "random_extra=按状态对齐predictive屏蔽率的随机对照; "
                             "random_fixed=固定总屏蔽率的随机对照(彻底解耦)")
    parser.add_argument("--encoder", default="gcc",
                        choices=["gcc", "gcc_nores", "gcc_abl", "nar",
                                 "gcc_attn", "dhagnn", "am"],
                        help="gcc=主方法; gcc_nores=w/o Res消融; gcc_abl=GCN编码器消融; "
                             "nar=非自回归消融(需NAR batch支持); "
                             "gcc_attn=增强候选; dhagnn=DAHGNN基线; am=Attention-Model基线")
    parser.add_argument("--save_dir", default=None,
                        help="默认 ./runs/model_{encoder}，按编码器自动分目录")
    parser.add_argument("--log_dir", default=None,
                        help="默认 ./runs/logs_{encoder}")
    parser.add_argument("--max_iters", type=int, default=2000)
    parser.add_argument("--start_iter", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)          # ★ 新增
    parser.add_argument("--gpu", type=int, default=None,
                        help="物理 GPU 编号；不传则沿用环境变量 CUDA_VISIBLE_DEVICES")
    parser.add_argument("--resume", action="store_true",
                        help="自动搜索该 run 目录下最新断点续训（也可用 --start_iter N 指定）")
    parser.add_argument("--mixed_stage", action="store_true",
                        help="启用 3+4 阶段混合环境（50%% 任务为 4 阶段，FOUR_STAGE_RATIO 可调）")
    args = parser.parse_args()
    if args.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    if args.save_dir is None:
        args.save_dir = f"./runs/model_{args.encoder}_mask-{args.mask_mode}_seed{args.seed}"
    if args.log_dir is None:
        args.log_dir = f"./runs/logs_{args.encoder}_mask-{args.mask_mode}_seed{args.seed}"
    # ★ 新增：用命令行 seed 覆盖全局随机种子
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    max_resource = 10
    test_ = [(5, 5), (5, 10), (10, 30), (20, 50), (30, 75)]

    num_envs = 16                     # ★ 并行环境数：rollout 总量不变(4096)，摊薄 GPU launch/同步开销
    total_rollout_len = 4096
    rollout_len_per_env = total_rollout_len // num_envs

    init_uav_range, init_task_range, init_iter, init_iter_max = get_curriculum_range(3)

    init_args = (init_uav_range, init_task_range, max_resource, 50, 2000,
             args.mask_mode, args.seed)

    n_eval_episodes = 10
    eval_seeds = [10000 + i for i in range(n_eval_episodes)]
    eval_freq = 100
    best_eval_makespan = float('inf')

    # 每个方法一个文件：主方法 onestage.py，基线各自独立文件。
    # 新增基线 = 新建 XxxEncoder + XxxDispatcher 文件 + 这里加一个分支。
    if args.encoder == "gcc":
        model = DispatcherActorCritic(
            uav_dim=16, task_dim=20,
            hidden_dim=256, num_resource=11
        ).to(device)
    elif args.encoder == "dhagnn":
        from DHAGNN import DHAGNNDispatcher
        model = DHAGNNDispatcher(
            uav_dim=16, task_dim=20,
            hidden_dim=256, num_resource=11
        ).to(device)
    elif args.encoder == "am":
        from AM import AMDispatcher
        model = AMDispatcher(
            uav_dim=16, task_dim=20,
            hidden_dim=256, num_resource=11
        ).to(device)
    elif args.encoder == "gcc_nores":
        from onestage import GCCNoResDispatcher
        model = GCCNoResDispatcher(
            uav_dim=16, task_dim=20,
            hidden_dim=256, num_resource=11
        ).to(device)
    elif args.encoder == "gcc_abl":
        from eval_variants import AblationGCNDispatcher
        model = AblationGCNDispatcher(
            uav_dim=16, task_dim=20,
            hidden_dim=256, num_resource=11
        ).to(device)
    elif args.encoder == "nar":
        from eval_variants import NARDispatcher
        model = NARDispatcher(
            uav_dim=16, task_dim=20,
            hidden_dim=256, num_resource=11
        ).to(device)
    elif args.encoder == "gcc_attn":
        from gcc_attn import GCCAttnDispatcher
        model = GCCAttnDispatcher(
            uav_dim=16, task_dim=20,
            hidden_dim=256, num_resource=11
        ).to(device)
    else:
        raise ValueError(f"Unknown --encoder: {args.encoder}")
    n_enc_params = sum(p.numel() for p in model.encoder.parameters())
    print(f"[Model] encoder={args.encoder} | encoder params={n_enc_params / 1e6:.2f}M "
          f"| total params={sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")

    ppo = PPO(model, lr=3e-4)

    writer = SummaryWriter(args.log_dir)

    max_iters = args.max_iters
    save_dir = args.save_dir
    os.makedirs(save_dir, exist_ok=True)

    ep_makespan = deque(maxlen=20)
    completed_ep_rewards = deque(maxlen=20)

    # ── 断点定位与加载（必须在创建环境之前：先恢复种子流，再 reset 环境）──
    START_ITER = args.start_iter
    global_step = 0
    resume_state = None
    resume_path = None
    if args.resume or START_ITER > 0:
        if START_ITER > 0:
            resume_path = (f"{save_dir}/ckpt_{args.encoder}_seed{args.seed}"
                           f"_iter_{START_ITER}.pth")
            if not os.path.exists(resume_path):
                print(f"⚠️ 指定断点不存在: {resume_path}，改为自动搜索最新断点")
                resume_path = None
        if resume_path is None:
            resume_path = _find_latest_ckpt(save_dir)

    if resume_path is not None:
        loaded_iter, resume_state = ppo.load_checkpoint(
            resume_path, fallback_iter=START_ITER, return_extra=True)
        START_ITER = loaded_iter
        global_step = loaded_iter
        print(f"✅ 断点续训: {os.path.basename(resume_path)} "
              f"(iter {loaded_iter} → 从 {loaded_iter + 1} 继续)")

    # ── 创建并行环境；续训时先接上环境种子流：实例序列不回放、不重复 ──
    envs = SubprocVecEnv(num_envs=num_envs, init_args=init_args)
    if resume_state is not None:
        if "env_state" in resume_state:
            envs.set_env_state(resume_state["env_state"])
            print(f"环境种子流已续接: "
                  f"{[s['seed_counter'] for s in resume_state['env_state']]}")
        else:
            print("⚠️ 旧断点不含环境种子流：环境实例序列将从头重放（分布不变）")
        _restore_resume_rng(resume_state.get("rng", {}))
    obs_list, masks_list = envs.reset()

    buffers = [RolloutBuffer() for _ in range(num_envs)]

    current_stage = 3
    ep_rewards_history = []
    stage_start_it = START_ITER
    grad_threshold = 1.2
    train_time_total = 0.0   # ★ 训练总时长（不含环境创建/模型初始化）

    try:
        for it in range(START_ITER + 1, max_iters):
            uav_range, task_range, min_iter, max_iter = get_curriculum_range(current_stage)

            is_graduated = False
            upgrade_reason = ""
            if current_stage < 3:
                stage_it = it - stage_start_it
                if should_graduate(ep_rewards_history, threshold=grad_threshold, window=20) and stage_it >= min_iter:
                    is_graduated = True
                    upgrade_reason = f"连续平均 Reward 达标 (> {grad_threshold})"
                    stage_start_it = it
                elif stage_it >= max_iter:
                    is_graduated = True
                    upgrade_reason = f"达到该阶段 Iteration 上限 ({max_iter}) 强制升级"

            if is_graduated:
                current_stage += 1
                new_uav, new_task, _, _ = get_curriculum_range(current_stage)
                envs.update_range(new_uav, new_task)
                print(f"\n{'='*60}")
                print(f"🚀 [课程升级] Iter {it} | 触发原因: {upgrade_reason}")
                print(f"进入阶段 {current_stage}: UAV={new_uav}, Task={new_task}")
                print(f"{'='*60}\n")
                ep_rewards_history.clear()
                stage_start_it = it
                torch.cuda.empty_cache()

            ep_rewards = [0.0] * num_envs
            ep_count = 0
            iter_start_time = time.time()

            # ★ Mask 统计累加器
            invalid_action_count = 0
            deadlock_count = 0
            crash_count = 0
            timeout_count = 0
            feasible_count = 0
            episode_done_count = 0

            model.eval()
            t_act_total = 0.0
            t_env_total = 0.0
            t_buf_total = 0.0

            for step in range(rollout_len_per_env):
                t0 = time.time()
                with torch.no_grad():
                    batch_obs = batch_obs_list_to_device(obs_list, device)
                    actions, logps, r_logps, entropies, vals = model.act_batch(
                        batch_obs, masks_list, deterministic=False
                    )
                t1 = time.time()
                t_act_total += (t1 - t0)

                next_obs_list, rewards_list, dones_list, infos_list, next_masks_list = envs.step(
                    actions, current_iter=it
                )
                t2 = time.time()
                t_env_total += (t2 - t1)

                for i in range(num_envs):
                    safe_obs = {k: v.copy() for k, v in obs_list[i].items()}
                    safe_mask = {
                        "pair": masks_list[i]["pair"].copy(),
                        "resource": masks_list[i]["resource"].copy()
                    }
                    buffers[i].add(
                        safe_obs, safe_mask, actions[i], rewards_list[i], dones_list[i],
                        logps[i], r_logps[i], vals[i],   # ★ 已由 act_batch 整批转回 CPU，无需逐样本 .cpu() 同步
                    )
                    ep_rewards[i] += rewards_list[i]
                    if dones_list[i]:
                        ep_count += 1
                        completed_ep_rewards.append(ep_rewards[i])
                        ep_rewards[i] = 0.0
                        info = infos_list[i]
                        if 'makespan' in info:
                            ep_makespan.append(info['makespan'])
                        # ★ Mask 统计
                        invalid_action_count += info.get("invalid_action", 0)
                        deadlock_count += int(info.get("deadlock", False))
                        crash_count += int(info.get("crash", False))
                        timeout_count += int(info.get("timeout", False))
                        feasible_count += int(info.get("feasible", True))
                        episode_done_count += 1

                t3 = time.time()
                t_buf_total += (t3 - t2)
                obs_list = next_obs_list
                masks_list = next_masks_list

            print(f"⏱️ 性能探针 -> 推理: {t_act_total:.2f}s | 环境: {t_env_total:.2f}s | 存储: {t_buf_total:.2f}s")
            ep_rewards_history.append(np.mean(completed_ep_rewards) if completed_ep_rewards else 0.0)

            model.eval()
            with torch.no_grad():
                batch_obs = batch_obs_list_to_device(obs_list, device)
                _, _, _, _, last_vals = model.act_batch(batch_obs, masks_list, deterministic=False)
                for i in range(num_envs):
                    buffers[i].compute_returns_adv(last_vals[i].item())

            merged_buffer = MergedBuffer(buffers)

            model.train()
            stage_prog = it / (max_iters * 0.8)
            t4 = time.time()
            stats = ppo.update(merged_buffer, stage=current_stage, stage_prog=stage_prog,
                               epochs=4, batch_size=64)
            ppo_time = time.time() - t4
            print(f"⏱️ PPO 更新: {ppo_time:.2f}s")
            writer.add_scalar("Perf/PPOUpdateTime", ppo_time, global_step)

            for b in buffers:
                b.reset()

            global_step += 1

            actual_updates = int(stats.get("update_count", 0))
            mean_rew = np.mean(completed_ep_rewards) if completed_ep_rewards else 0
            mean_mksp = np.mean(ep_makespan) if ep_makespan else 0

            writer.add_scalar("Train/Mean_Reward", mean_rew, global_step)
            writer.add_scalar("Train/Mean_Makespan", mean_mksp, global_step)
            writer.add_scalar("Loss/Policy", stats.get("policy_loss", 0.0), global_step)
            writer.add_scalar("Loss/Value", stats.get("value_loss", 0.0), global_step)
            writer.add_scalar("Loss/Resource", stats.get("resource_loss", 0.0), global_step)
            writer.add_scalar("Entropy/UAV", stats.get("entropy_uav", 0.0), global_step)
            writer.add_scalar("Entropy/Task", stats.get("entropy_task", 0.0), global_step)
            writer.add_scalar("Entropy/Resource", stats.get("entropy_resource", 0.0), global_step)
            writer.add_scalar("Debug/ActualUpdates", actual_updates, global_step)
            writer.add_scalar("Curriculum/UAV_max", uav_range[1], global_step)
            writer.add_scalar("Curriculum/Task_max", task_range[1], global_step)

            # ★ Mask 统计
            denom = max(episode_done_count, 1)
            writer.add_scalar("Mask/InvalidActionRate", invalid_action_count / denom, global_step)
            writer.add_scalar("Mask/DeadlockRate", deadlock_count / denom, global_step)
            writer.add_scalar("Mask/CrashRate", crash_count / denom, global_step)
            writer.add_scalar("Mask/TimeoutRate", timeout_count / denom, global_step)
            writer.add_scalar("Mask/FeasibilityRate", feasible_count / denom, global_step)

            iter_time = time.time() - iter_start_time
            train_time_total += iter_time
            writer.add_scalar("Perf/IterTime", iter_time, global_step)
            avg_steps = total_rollout_len / max(ep_count, 1)

            print(
                f"Iter {it:4d} | {iter_time:5.1f}s | "
                f"ep {ep_count:3d} | avg_steps {avg_steps:5.0f} | "
                f"Rew {mean_rew:5.2f} | Mksp {mean_mksp:6.1f} | "
                f"PL {stats.get('policy_loss',0.0):6.3f} | "
                f"VL {stats.get('value_loss',0.0):6.4f} | "
                f"upd {actual_updates:3d} | "
                f"Invalid {invalid_action_count:3d} | Dead {deadlock_count:2d} | "
                f"Crash {crash_count:2d} | TO {timeout_count:2d} | "
                f"UAV={uav_range} Task={task_range}"
            )

            # if it % eval_freq == 0 and it > 0:
            #     best_eval_makespan = _run_eval(model, ppo, writer, it, global_step,
            #                                    test_, eval_seeds, max_resource, save_dir,
            #                                    best_eval_makespan, device, args.mask_mode)

            if it % 50 == 0:
                ppo.save_checkpoint(
                    f"{save_dir}/ckpt_{args.encoder}_seed{args.seed}_iter_{it}.pth", it,
                    extra=_collect_resume_state(envs))

    except KeyboardInterrupt:
        print("\n⚠️ 中断，紧急存档...")
        ppo.save_checkpoint(
            f"{save_dir}/emergency_{args.encoder}_seed{args.seed}_iter_{it}.pth", it,
            extra=_collect_resume_state(envs))
        _save_train_summary(os.path.join(save_dir, "train_summary.json"),
                            args.encoder, args.mask_mode, args.seed,
                            START_ITER, it, train_time_total)
        writer.close()
        envs.close()
        return

    torch.save(model.state_dict(),
               f"{save_dir}/final_{args.encoder}_mask-{args.mask_mode}_seed{args.seed}.pth")
    _save_train_summary(os.path.join(save_dir, "train_summary.json"),
                        args.encoder, args.mask_mode, args.seed,
                        START_ITER, max_iters, train_time_total)
    writer.close()
    envs.close()
    print("训练完成")


def _run_eval(model, ppo, writer, it, global_step,
              test_, eval_seeds, max_resource, save_dir,
              best_eval_makespan, device, mask_mode):
    styles = ["uniform", "all_close", "all_far", "clustered", "defeat"]
    style_stats = {s: [] for s in styles}
    global_eval_rewards = []
    global_eval_makespans = []
    global_eval_invalid = []
    global_eval_deadlock = []
    global_eval_crash = []
    global_eval_timeout = []
    global_eval_feasible = []

    print(f"\n🚀 === 评估 Iter {it} | mask_mode={mask_mode} ===")
    model.eval()

    with torch.no_grad():
        for uav_num, task_num in test_:
            scale_name = f"{uav_num}U_{task_num}T"
            eval_envs = TestVecEnv(
                n_uav_range=(uav_num, uav_num),
                n_task_range=(task_num, task_num),
                max_resource=max_resource,
                world_size=50, max_steps=2000,
                mask_mode=mask_mode,
            )
            scale_rewards = []
            scale_makespans = []
            scale_invalid = []
            scale_deadlock = []
            scale_crash = []
            scale_timeout = []
            scale_feasible = []

            for seed in eval_seeds:
                e_obs = eval_envs.reset(seed=seed)
                e_done = False
                e_rew = 0.0
                e_mksp = 0.0
                e_invalid = 0
                e_deadlock = 0
                e_crash = 0
                e_timeout = 0
                e_feasible = 1

                while not e_done:
                    e_mask = eval_envs.get_action_mask()
                    pyg_obs = numpy_dict_to_heterodata_cpu(e_obs).to(device)
                    e_action, _, _, _, _ = model.act(pyg_obs, e_mask, deterministic=True)
                    e_obs, e_reward, e_done, e_info = eval_envs.step(e_action)
                    e_rew += e_reward
                    e_invalid += e_info.get("invalid_action", 0)
                    e_deadlock = max(e_deadlock, int(e_info.get("deadlock", False)))
                    e_crash = max(e_crash, int(e_info.get("crash", False)))
                    e_timeout = max(e_timeout, int(e_info.get("timeout", False)))
                    e_feasible = min(e_feasible, int(e_info.get("feasible", True)))
                    if e_done:
                        s = e_info.get('style', 'defeat')
                        e_mksp = e_info.get('makespan', 5000.0)
                        style_stats[s].append(e_mksp)

                scale_rewards.append(e_rew)
                scale_makespans.append(e_mksp)
                scale_invalid.append(e_invalid)
                scale_deadlock.append(e_deadlock)
                scale_crash.append(e_crash)
                scale_timeout.append(e_timeout)
                scale_feasible.append(e_feasible)

            del eval_envs

            mean_r = np.mean(scale_rewards)
            mean_m = np.mean(scale_makespans)
            mean_inv = np.mean(scale_invalid)
            mean_dead = np.mean(scale_deadlock)
            mean_crash = np.mean(scale_crash)
            mean_to = np.mean(scale_timeout)
            mean_feas = np.mean(scale_feasible)

            writer.add_scalar(f"Eval/{scale_name}_Reward", mean_r, it)
            writer.add_scalar(f"Eval/{scale_name}_Makespan", mean_m, it)
            writer.add_scalar(f"Eval/{scale_name}_Invalid", mean_inv, it)
            writer.add_scalar(f"Eval/{scale_name}_Deadlock", mean_dead, it)
            writer.add_scalar(f"Eval/{scale_name}_Crash", mean_crash, it)
            writer.add_scalar(f"Eval/{scale_name}_Timeout", mean_to, it)
            writer.add_scalar(f"Eval/{scale_name}_Feasibility", mean_feas, it)

            print(f"  [{scale_name:^10}] Rew {mean_r:6.2f} | Mksp {mean_m:6.1f} | "
                  f"Feas {mean_feas:.2f} | Dead {mean_dead:.2f} | "
                  f"Invalid {mean_inv:.2f} | Crash {mean_crash:.2f} | TO {mean_to:.2f}")

            global_eval_rewards.extend(scale_rewards)
            global_eval_makespans.extend(scale_makespans)
            global_eval_invalid.extend(scale_invalid)
            global_eval_deadlock.extend(scale_deadlock)
            global_eval_crash.extend(scale_crash)
            global_eval_timeout.extend(scale_timeout)
            global_eval_feasible.extend(scale_feasible)

    for s in styles:
        if style_stats[s]:
            writer.add_scalar(f"Eval_Style/{s}", np.mean(style_stats[s]), it)

    mean_eval_rew = np.mean(global_eval_rewards)
    mean_eval_mksp = np.mean(global_eval_makespans)
    mean_eval_inv = np.mean(global_eval_invalid)
    mean_eval_dead = np.mean(global_eval_deadlock)
    mean_eval_crash = np.mean(global_eval_crash)
    mean_eval_to = np.mean(global_eval_timeout)
    mean_eval_feas = np.mean(global_eval_feasible)

    writer.add_scalar("Eval_Global/Mean_Reward", mean_eval_rew, global_step)
    writer.add_scalar("Eval_Global/Mean_Makespan", mean_eval_mksp, global_step)
    writer.add_scalar("Eval_Global/Feasibility", mean_eval_feas, global_step)
    writer.add_scalar("Eval_Global/Deadlock", mean_eval_dead, global_step)
    writer.add_scalar("Eval_Global/Invalid", mean_eval_inv, global_step)
    writer.add_scalar("Eval_Global/Crash", mean_eval_crash, global_step)
    writer.add_scalar("Eval_Global/Timeout", mean_eval_to, global_step)

    print(f">>> 全局 Rew {mean_eval_rew:6.2f} | Mksp {mean_eval_mksp:6.1f} | "
          f"Feas {mean_eval_feas:.2f} | Dead {mean_eval_dead:.2f} | "
          f"Invalid {mean_eval_inv:.2f} | Crash {mean_eval_crash:.2f} | TO {mean_eval_to:.2f} <<<\n")

    if mean_eval_mksp < best_eval_makespan:
        best_eval_makespan = mean_eval_mksp
        save_name = f"{save_dir}/best_model_mksp_{int(best_eval_makespan)}.pt"
        torch.save(model.state_dict(), save_name)
        print(f"[!] 🔥 New Best! {mean_eval_mksp:.1f} → {save_name}")

    return best_eval_makespan


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    train()          # ★ 种子在 train() 内部根据 args.seed 设置
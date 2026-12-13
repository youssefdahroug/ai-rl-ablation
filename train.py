"""Train one agent on CartPole-v1 and save its learning curve as JSON.

Usage:
    python train.py --algo dqn        --seed 0 --steps 40000 --out results/dqn_s0.json
    python train.py --algo no_target  --seed 0 --steps 40000 --out results/notarget_s0.json
    python train.py --algo no_replay  --seed 0 --steps 40000 --out results/noreplay_s0.json
    python train.py --algo tabular    --seed 0 --steps 40000 --out results/tabular_s0.json
    python train.py --algo random     --seed 0 --episodes 50 --out results/random_s0.json
"""
import argparse
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
import gymnasium as gym

ENV_ID = "CartPole-v1"


class QNet(nn.Module):
    def __init__(self, obs_dim=4, n_act=2, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, n_act),
        )

    def forward(self, x):
        return self.net(x)


def evaluate(policy, episodes=10, seed=12345):
    """Greedy evaluation on a fixed set of env seeds."""
    env = gym.make(ENV_ID)
    returns = []
    for i in range(episodes):
        obs, _ = env.reset(seed=seed + i)
        done = False
        total = 0.0
        while not done:
            a = policy(obs)
            obs, r, term, trunc, _ = env.step(a)
            done = term or trunc
            total += r
        returns.append(total)
    env.close()
    return float(np.mean(returns)), float(np.std(returns))


def make_policy(algo, net, bins=None):
    if algo == "tabular":
        def pol(obs):
            s = discretize(obs, bins)
            return int(np.argmax(bins["Q"][s]))
        return pol

    def pol(obs):
        with torch.no_grad():
            q = net(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0))
        return int(torch.argmax(q, dim=1).item())
    return pol


BINS_PER_DIM = [1, 3, 12, 6]  # cart pos, cart vel, pole angle, pole ang vel
BIN_LOW = [-2.4, -3.0, -0.2095, -3.0]
BIN_HIGH = [2.4, 3.0, 0.2095, 3.0]


def discretize(obs, bins):
    idx = []
    for v, lo, hi, n in zip(obs, BIN_LOW, BIN_HIGH, BINS_PER_DIM):
        v = min(max(v, lo), hi - 1e-9)
        b = int((v - lo) / (hi - lo) * n)
        idx.append(min(b, n - 1))
    return tuple(idx)


def train_tabular(seed, total_steps, eval_every=5000, eval_episodes=10):
    rng = random.Random(seed)
    shape = tuple(BINS_PER_DIM)
    Q = np.zeros(shape + (2,), dtype=np.float64)
    bins = {"Q": Q}
    alpha, gamma, eps = 0.1, 0.99, 1.0
    eps_decay = 10000
    env = gym.make(ENV_ID)
    obs, _ = env.reset(seed=seed)
    s = discretize(obs, bins)
    ep_return, curve = 0.0, []
    t0 = time.time()
    for step in range(1, total_steps + 1):
        if rng.random() < eps:
            a = rng.randrange(2)
        else:
            a = int(np.argmax(Q[s]))
        nobs, r, term, trunc, _ = env.step(a)
        ns = discretize(nobs, bins)
        target = r + (0.0 if term else gamma * np.max(Q[ns]))
        Q[s + (a,)] += alpha * (target - Q[s + (a,)])
        ep_return += r
        s = ns
        eps = max(0.05, 1.0 - step / float(eps_decay))
        if term or trunc:
            obs, _ = env.reset()
            s = discretize(obs, bins)
            ep_return = 0.0
        if step % eval_every == 0:
            m, sd = evaluate(make_policy("tabular", None, bins), eval_episodes)
            curve.append({"env_steps": step, "eval_return": m, "eval_std": sd,
                          "wall_seconds": round(time.time() - t0, 1)})
            print(f"steps={step} eval={m:.1f}+-{sd:.1f} eps={eps:.2f} "
                  f"t={time.time()-t0:.1f}s", flush=True)
    env.close()
    return curve, Q


def train_dqn(algo, seed, total_steps, eval_every=5000, eval_episodes=10,
              gamma=0.99, lr=1e-3, batch=64, buffer_size=50000,
              learn_start=1000, target_sync=500, eps_decay=10000, hidden=128):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    use_target = algo != "no_target"
    use_replay = algo != "no_replay"

    net = QNet(hidden=hidden)
    target = QNet(hidden=hidden)
    target.load_state_dict(net.state_dict())
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    loss_fn = nn.SmoothL1Loss()

    buf_s = np.zeros((buffer_size, 4), dtype=np.float32)
    buf_a = np.zeros(buffer_size, dtype=np.int64)
    buf_r = np.zeros(buffer_size, dtype=np.float32)
    buf_ns = np.zeros((buffer_size, 4), dtype=np.float32)
    buf_d = np.zeros(buffer_size, dtype=np.float32)
    ptr, size = 0, 0

    env = gym.make(ENV_ID)
    obs, _ = env.reset(seed=seed)
    eps = 1.0
    curve = []
    t0 = time.time()
    ep_return = 0.0
    grad_steps = 0
    for step in range(1, total_steps + 1):
        if random.random() < eps:
            a = random.randrange(2)
        else:
            with torch.no_grad():
                a = int(torch.argmax(net(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0))).item())
        nobs, r, term, trunc, _ = env.step(a)
        buf_s[ptr] = obs; buf_a[ptr] = a; buf_r[ptr] = r
        buf_ns[ptr] = nobs; buf_d[ptr] = float(term)
        ptr = (ptr + 1) % buffer_size
        size = min(size + 1, buffer_size)
        ep_return += r
        obs = nobs
        eps = max(0.05, 1.0 - step / float(eps_decay))

        if use_replay:
            if size >= learn_start:
                idx = np.random.randint(0, size, size=batch)
                s = torch.as_tensor(buf_s[idx]); aa = torch.as_tensor(buf_a[idx])
                rr = torch.as_tensor(buf_r[idx]); ns = torch.as_tensor(buf_ns[idx])
                dd = torch.as_tensor(buf_d[idx])
                q = net(s).gather(1, aa.unsqueeze(1)).squeeze(1)
                with torch.no_grad():
                    if algo == "double":
                        a_star = net(ns).argmax(dim=1, keepdim=True)
                        qn = target(ns).gather(1, a_star).squeeze(1)
                    else:
                        qn = (target if use_target else net)(ns).max(dim=1).values
                    y = rr + gamma * (1.0 - dd) * qn
                loss = loss_fn(q, y)
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0)
                opt.step()
                grad_steps += 1
                if use_target and grad_steps % target_sync == 0:
                    target.load_state_dict(net.state_dict())
        else:
            # online (no replay): one gradient step on the transition just seen
            s = torch.as_tensor(buf_s[(ptr - 1) % buffer_size]).unsqueeze(0)
            aa = torch.as_tensor([a])
            rr = torch.as_tensor([r]); ns = torch.as_tensor(nobs, dtype=torch.float32).unsqueeze(0)
            dd = torch.as_tensor([float(term)])
            q = net(s).gather(1, aa.unsqueeze(1)).squeeze(1)
            with torch.no_grad():
                qn = (target if use_target else net)(ns).max(dim=1).values
                y = rr + gamma * (1.0 - dd) * qn
            loss = loss_fn(q, y)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0)
            opt.step()
            grad_steps += 1
            if use_target and grad_steps % target_sync == 0:
                target.load_state_dict(net.state_dict())

        if term or trunc:
            obs, _ = env.reset()
            ep_return = 0.0
        if step % eval_every == 0:
            net.eval()
            m, sd = evaluate(make_policy(algo, net), eval_episodes)
            net.train()
            curve.append({"env_steps": step, "eval_return": m, "eval_std": sd,
                          "wall_seconds": round(time.time() - t0, 1)})
            print(f"steps={step} eval={m:.1f}+-{sd:.1f} eps={eps:.2f} "
                  f"t={time.time()-t0:.1f}s", flush=True)
    env.close()
    return curve, net


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--algo", required=True,
                   choices=["double", "dqn", "no_target", "no_replay", "tabular", "random"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=40000)
    p.add_argument("--episodes", type=int, default=50)
    p.add_argument("--eval-every", type=int, default=5000)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--eps-decay", type=int, default=10000)
    p.add_argument("--target-sync", type=int, default=500)
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    t0 = time.time()
    if args.algo == "random":
        m, sd = evaluate(lambda obs: random.randrange(2), episodes=args.episodes)
        out = {"algo": "random", "seed": args.seed, "episodes": args.episodes,
               "final_return": m, "final_std": sd, "curve": [],
               "wall_seconds": round(time.time() - t0, 1)}
    elif args.algo == "tabular":
        curve, Q = train_tabular(args.seed, args.steps, args.eval_every)
        out = {"algo": "tabular", "seed": args.seed, "env_steps": args.steps,
               "curve": curve, "wall_seconds": round(time.time() - t0, 1),
               "final_return": curve[-1]["eval_return"],
               "final_std": curve[-1]["eval_std"],
               "states_visited": int((np.abs(Q).sum(axis=-1) > 0).sum())}
    else:
        curve, net = train_dqn(args.algo, args.seed, args.steps, args.eval_every,
                               lr=args.lr, batch=args.batch, eps_decay=args.eps_decay,
                               target_sync=args.target_sync, hidden=args.hidden)
        torch.save(net.state_dict(), args.out.replace(".json", ".pt"))
        out = {"algo": args.algo, "seed": args.seed, "env_steps": args.steps,
               "curve": curve, "wall_seconds": round(time.time() - t0, 1),
               "final_return": curve[-1]["eval_return"],
               "final_std": curve[-1]["eval_std"],
               "params": int(sum(p.numel() for p in net.parameters()))}
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print("WROTE", args.out, "final", round(out["final_return"], 1),
          "in", out["wall_seconds"], "s", flush=True)


if __name__ == "__main__":
    main()

# What actually makes a DQN work? A five-way ablation on CartPole

Day 19 of my daily AI project challenge.

![Day 19 demo card](demo.png)

I trained a DQN on `CartPole-v1` from scratch, then removed one component at a time and
re-ran the whole thing on 5 seeds to see which parts of the recipe are doing the work.

**Short version:** deleting the target network took the agent from a mean return of 297.8
to **9.3** (all five seeds), which is *worse than a random policy* (21.1). Deleting the
replay buffer took it to 61.2. And a 432-state lookup table matched the neural network on
the same 60,000 environment steps in 1.2 s instead of 39.0 s.

## Results

60,000 environment steps per run, 5 seeds per arm, evaluated greedily for 10 episodes every
3,000 steps on fixed evaluation seeds. "Solved" means a greedy evaluation return of at least
475 out of the maximum 500.

| Agent | Final return (mean ± sd) | Best return it reached | Runs ending solved | Wall clock per run |
|---|---|---|---|---|
| DQN (replay + target network) | 297.8 ± 191.6 | 438.7 | 2 / 5 | 39.0 s |
| Tabular Q-learning, 432 states | 292.6 ± 118.6 | 453.5 | 1 / 5 | 1.2 s |
| DQN without replay buffer | 61.2 ± 75.4 | 262.3 | 0 / 5 | 30.2 s |
| DQN without target network | 9.3 ± 0.0 | 9.3 | 0 / 5 | 37.4 s |
| Random policy | 21.1 ± 1.1 | 21.1 | 0 / 5 | 0.0 s |

Final returns per seed, in seed order:

```
DQN           500.0  147.8  242.3  500.0   98.9
tabular       500.0  234.5  211.2  280.4  237.0
no replay       9.3   96.3  178.4   12.0    9.8
no target       9.3    9.3    9.3    9.3    9.4
random         20.0   21.2   20.7   20.7   22.9
```

## What the ablations say

- **The target network is not optional.** Without it the greedy policy falls over
  immediately on every seed: 9.3, below the 21.1 a random policy gets. Bootstrapping from a
  network you are updating at the same time is enough to destroy the Q-values at this
  learning rate.
- **Replay is worth about 5×.** Training online on each transition as it arrives reaches
  61.2 on average, and it did hit 262.3 once, but it never ended a run solved.
- **A lookup table is a serious baseline here.** CartPole's state is four numbers, so
  discretising it into 1×3×12×6 = 432 cells gives tabular Q-learning the same mean return
  as the network (292.6 vs 297.8) in about 1/30th of the wall clock. The network is not
  buying accuracy on this task, only generality.
- **Nothing here is stable.** Even the full DQN only ended 2 of 5 runs solved; 3 of 5 got
  there at some point during training and then fell back. Single-seed CartPole numbers are
  not evidence.

## Setup, exactly as run

- Environment: `gymnasium` `CartPole-v1`, 500-step episode limit, no reward shaping.
- Network: 4 → 128 → 128 → 2, ReLU, Adam at 1e-3, batch 64, Huber loss, gradient norm
  clipped at 10.
- DQN: replay buffer of 50,000 transitions, learning starts after 1,000 steps, one gradient
  step per environment step, target network copied every 500 gradient steps, γ = 0.99,
  ε from 1.0 to 0.05 linearly over the first 10,000 steps.
- Ablations: `no_target` drops the target-network copy and bootstraps from the online
  network; `no_replay` drops the buffer and takes one gradient step on the transition just
  observed.
- Tabular baseline: state binned into [1, 3, 12, 6] cells over
  (cart position, cart velocity, pole angle, pole angular velocity), α = 0.1, γ = 0.99, the
  same ε schedule.
- Budget: 60,000 environment steps per run, evaluation every 3,000 steps, 10 greedy
  episodes on fixed seeds. 5 seeds per arm. Total compute: one CPU core.

## Reproduce

```bash
pip install -r requirements.txt

for s in 0 1 2 3 4; do
  python train.py --algo dqn       --seed $s --steps 60000 --eval-every 3000 --out results/dqn60_s$s.json
  python train.py --algo no_target --seed $s --steps 60000 --eval-every 3000 --out results/notarget60_s$s.json
  python train.py --algo no_replay --seed $s --steps 60000 --eval-every 3000 --out results/noreplay60_s$s.json
  python train.py --algo tabular   --seed $s --steps 60000 --eval-every 3000 --out results/tabular60_s$s.json
  python train.py --algo random    --seed $s --episodes 50 --out results/random_s$s.json
done

python aggregate.py      # writes results_summary.json and prints the table above
python make_demo.py      # writes demo.png
```

## Files

| File | What it is |
|---|---|
| `train.py` | one run of one agent (`dqn`, `no_target`, `no_replay`, `tabular`, `random`) |
| `aggregate.py` | mean, sd, best return and solve counts across seeds → `results_summary.json` |
| `make_demo.py` | renders the demo card from `results_summary.json` |
| `results_summary.json` | every seed's learning curve plus the summary statistics |
| `demo.png` | the demo card, 1280×860 |

## What I learned

The interesting part of a DQN is not the network. It is the two stabilisers around it: the
target network and the replay buffer. Take either away and this agent stops learning at all.
And on a task with a four-number state, a lookup table gets the same score for 1/30th of the
compute, so the honest claim for a neural Q-network is generality, not accuracy.

One small AI project every day. Tomorrow: another one.

`#AI #MachineLearning #Python #100DaysOfCode #DataScience #ReinforcementLearning`

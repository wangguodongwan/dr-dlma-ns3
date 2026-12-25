"""DR-DLMA with a choice of published-code or paper conventions."""
import argparse
from collections import deque
import csv
import json
import time
import hashlib
from fig5.policy import Controller
from model import Nimble, configure, options, WINDOW

import numpy as np
import torch

from environment import HERE, Ns3, Reference
from model import Learner, Replay, STATE, CAPACITY, BATCH



def github_sample(buffer):
    # Preserve Brain.py's physical-index sampling for reproducibility, including
    # partially filled rows and crossing the write head. Paper mode avoids both.
    n = min(buffer.count, CAPACITY)
    i = np.random.choice(n, BATCH)
    boundary = CAPACITY - 10
    for k in np.flatnonzero(i >= boundary):
        i[k] = np.random.randint(0, n - 10)
    j = i + 9
    return buffer.states[i], buffer.actions[i], buffer.rewards[j], buffer.following[j]


def train(args):
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    paper = args.mode != 'github'
    lag = 10 if paper else 9
    if paper:
        cfg = configure(args)
        ctrl = Controller(cfg, lag)
        agent = ctrl.agent
    else:
        agent, replay = Learner(), Replay(lag)
        from dataclasses import replace
        cfg = replace(agent.cfg,mode='github',variant='github',continuous=True)
    metadata = dict(config=cfg.metadata(), mode=args.mode, lag=lag, backend=args.backend,
                    slots=args.slots, seed=args.seed, used=args.used, window=WINDOW)
    source = b''.join((HERE/name).read_bytes() for name in
                      ['model.py','train.py','fig5/model.py','fig5/policy.py','environment.py','channel.cpp'])
    version = hashlib.sha256(source+json.dumps(metadata,sort_keys=True).encode()).hexdigest()
    state = np.zeros(STATE, np.float32)
    pending = deque()
    rewards = np.zeros((args.slots, 2), np.int32)
    last = (0, 0, 0, 0)
    successes = 0
    run = HERE / 'results' / f'{args.backend}-{args.mode}-x{args.used}-s{args.seed}-n{args.slots}'
    if paper:
        run = HERE/'stages'/'root'/args.mode/cfg.variant/version[:12]/run.name
    if args.sweep and not args.force and all((run/name).exists() for name in
                ('summary.json','policy.pt','trace.csv','agent.txt','TDMA.txt')):
        if json.loads((run/'summary.json').read_text())['version']==version:
            print('Reuse',run)
            return str(run.relative_to(HERE))
    run.mkdir(parents=True, exist_ok=True)
    env = (Ns3 if args.backend == 'ns3' else Reference)(args.used)
    start = time.monotonic()
    try:
        with (run / 'trace.csv').open('w', newline='') as file:
            writer = csv.writer(file)
            writer.writerow(['slot','action','feedback_for','obs','agent','tdma','throughput','updated'])
            for t in range(args.slots):
                action = ctrl.act(t) if paper else agent.act(state)
                if not paper:
                    pending.append((state, action))
                # env.step returns feedback at the closing edge of slot t.
                current = env.step(action)
                obs, reward, own, other = last if paper else current
                last = current
                rewards[t] = own, other
                if paper:
                    updated = ctrl.receive(t, action, obs)
                elif t >= lag:
                    old, sent = pending.popleft()
                    if obs == 0 or (abs(obs) == 1) != bool(sent):
                        raise AssertionError(f'feedback mismatch at slot {t}')
                    # Original Run.py uses the state from the action slot.
                    following = np.empty_like(state)
                    following[:-2] = old[2:]
                    following[-2:] = sent, obs
                    replay.push(state, action, reward, following)
                    state = following
                if not paper:
                    updated = t > 200
                    if updated:
                        agent.fit(*github_sample(replay))
                successes += reward
                if t >= WINDOW:
                    successes -= int(rewards[t-WINDOW].sum())
                avg = successes / min(WINDOW, t+1)
                writer.writerow((t,action,t-lag if t>=lag else '',obs,own,other,round(avg,7),int(updated)))
                if (t+1) % 10000 == 0:
                    print(f'{t+1} slots, throughput {avg:.4f}, updates {agent.updates}', flush=True)
    finally:
        env.close()

    if not agent.updates or not all(torch.isfinite(p).all() for p in agent.net.parameters()):
        raise RuntimeError('No valid model update')
    tail = rewards[-WINDOW:].mean(axis=0)
    result = dict({k:v for k,v in vars(args).items() if k in ("mode","backend","used","seed","slots")}, torch_version=str(torch.__version__), feedback_index_lag=lag,
                  updates=agent.updates, last_loss=agent.loss, window=min(WINDOW,args.slots),
                  agent=float(tail[0]), tdma=float(tail[1]), total=avg, optimum=1.,
                  elapsed_seconds=round(time.monotonic()-start,3))
    result.update(version=version,config=cfg.metadata(),mode=args.mode,continuous=cfg.continuous,variant=cfg.variant)
    if paper:
        result.update(ctrl.extra())
    torch.save(agent.net.state_dict(), run/'policy.pt')
    for i, name in enumerate(['agent','TDMA']):
        np.savetxt(run/f'{name}.txt', rewards[:, i][None, :], fmt='%d')
    (run/'summary.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result))
    return str(run.relative_to(HERE))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--backend', choices=['ns3','reference'], default='ns3')
    parser.add_argument('--mode', choices=['github','strict-paper','improved'], default='github')
    parser.add_argument('--slots', type=int, default=50000)
    parser.add_argument('--used', type=int, choices=range(11), default=9)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--continuous', action='store_true', help='disable nimble in paper mode')
    parser.add_argument('--sweep', action='store_true')
    parser.add_argument('--jobs', type=int, default=6)
    parser.add_argument('--force', action='store_true')
    options(parser)
    options = parser.parse_args()
    if options.mode == 'github' and any(v is not None for k,v in vars(options).items()
            if k not in ('mode','backend','slots','used','seed','continuous','sweep','jobs','force')):
        parser.error('Use --mode improved for training overrides')
    if options.slots < 202:
        parser.error('need at least 202 slots for a gradient update')
    if options.sweep:
        from concurrent.futures import ProcessPoolExecutor
        if options.mode=='github' or options.slots!=50000 or options.backend!='ns3':
            parser.error('Sweep requires strict-paper or improved in ns3 for 50000 slots')
        tasks=[argparse.Namespace(**(vars(options)|dict(used=i))) for i in range(11)]
        with ProcessPoolExecutor(max_workers=options.jobs) as pool:
            paths=list(pool.map(train,tasks))
        (HERE/'stages/root/latest.json').write_text(json.dumps(paths,indent=2))
    else:
        train(options)
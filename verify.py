"""Deterministic differential tests. No training or saved traces needed."""
import json
import random

import numpy as np

from environment import Ns3, Reference, HERE
from model import Replay, preset, advance, Learner, InsideRMS
from dataclasses import replace
import torch
from train import Nimble


def check_channel():
    rng = random.Random(123)
    actions = [0]*20 + [1]*20 + [rng.randrange(2) for _ in range(4960)]
    for x in range(11):
        env, ref = Ns3(x), Reference(x)
        try:
            for t, action in enumerate(actions):
                actual, expected = env.step(action), ref.step(action)
                assert actual == expected, (x, t, actual, expected)
                if t < 9:
                    assert actual == (0,0,0,0)
                else:
                    sent = actions[t-9]
                    # Competing transmission received at AP at t_tx + D1.
                    tdma = (t-9+5-8) % 10 >= 10-x
                    assert actual[1] == (sent + tdma == 1)
        finally:
            env.close()
    return 11 * len(actions)


def check_replay():
    np.random.seed(1234)
    replay = Replay(10)
    for t in range(1500):
        replay.push(t, t%2, t-10, t+1)
        if t in (30, 499, 500, 525, 1207, 1499):
            for _ in range(25):
                s, a, r, following = replay.sample()
                assert (s[:,0] == r).all() and (s[:,0]%2 == a).all()
                assert (s[:,0]+11 == following[:,0]).all()
                assert (s[:,0] >= max(0,t-499)).all()


def check_nimble():
    cfg = preset('nimble')
    ctrl, agent = Nimble(cfg), Learner(cfg)
    agent.updates = cfg.min_updates-1
    for _ in range(4100):
        ctrl.observe(.9, agent)
    assert ctrl.active, 'premature first stop'
    agent.updates += 1
    agent.epsilon = cfg.eps_min
    assert ctrl.observe(.9,agent)=='pause'
    state = np.zeros(cfg.dim,np.float32)
    agent.epsilon=1.0
    assert len({agent.act(state,False) for _ in range(100)})==1
    agent.epsilon=cfg.eps_min
    ctrl.observe(.88,agent)
    assert not ctrl.active
    assert ctrl.observe(.8,agent)=='resume' and not ctrl.history
    assert agent.epsilon==cfg.retrain_eps
    for i in range(1,cfg.window):
        agent.updates+=1
        ctrl.observe(.8,agent)
        assert ctrl.active, i
    agent.updates+=1
    assert ctrl.observe(.8,agent)=='pause'
    assert ctrl.baseline==.8 and ctrl.restarts==1
    assert ctrl.observe(.95,agent)=='resume'
    for i in range(cfg.window):
        ctrl.observe(0.,agent)
    assert ctrl.active
    assert ctrl.pauses==2


def check_variants():
    from fig5.policy import Controller, PeriodFit
    import model, fig5.model
    assert model.Nimble is fig5.model.Nimble and model.Learner is fig5.model.Learner
    assert model.Replay is fig5.model.Replay
    cfg=preset('onehot')
    state=np.zeros(cfg.dim,np.float32)
    for j,obs in enumerate([1,-1,2,-2]):
        state=advance(state,int(j<2),obs)
        assert np.array_equal(state[-4:],np.eye(4)[j])
    assert np.array_equal(state[-16:].reshape(4,4),np.eye(4))
    controller=Controller(cfg)
    for t in range(202):
        a=controller.act(t)
        sent=controller.pending[0][1]
        obs=0 if t<10 else (1 if sent else -2)
        assert controller.agent.epsilon==.5
        controller.receive(t,a,obs)
    assert controller.agent.updates==1 and controller.agent.epsilon==.5*cfg.decay
    assert controller.replay.capacity==4000
    controller.agent.epsilon=cfg.eps_min
    controller.agent.restart()
    assert controller.agent.epsilon==cfg.retrain_eps
    for t in range(8050):
        controller.replay.push(t,t%2,t-10,t+1)
    s,a,r,f=controller.replay.sample()
    assert (s[:,0]==r).all() and (f[:,0]==r+11).all()
    param=torch.nn.Parameter(torch.zeros(1))
    param.grad=torch.ones(1)*1e-4
    opt=InsideRMS([param],cfg)
    opt.step()
    value=-cfg.lr*1e-4/np.sqrt((1-cfg.rms_alpha)*1e-8+cfg.rms_eps)
    assert np.isclose(param.item(),value,rtol=1e-5,atol=1e-9)
    for opt_name in ('rmsprop','keras-rmsprop','adam'):
        learner=Learner(replace(cfg,optimizer=opt_name,double=True,huber=True))
        learner.fit(*controller.replay.sample())
        assert np.isfinite(learner.loss)
    phase=PeriodFit(preset('period'))
    rng=np.random.default_rng(67)
    for t in range(2000):
        a=int(rng.integers(2))
        phase.add(t,a,int(a==int(t%7!=4)))
    assert len(phase.delta)==7 and phase.delta[4]<0
    assert all(v>0 for i,v in enumerate(phase.delta) if i!=4)


if __name__ == '__main__':
    checked = check_channel()
    check_replay()
    check_nimble()
    check_variants()
    info = dict(backend='ns-3.38 + AquaSimSimplePropagation', slots_compared=checked,
                tdma_counts=list(range(11)), mismatches=0, replay='pass', nimble='pass', variants='pass')
    (HERE/'results').mkdir(exist_ok=True)
    (HERE/'results'/'verification.json').write_text(json.dumps(info, indent=2)+'\n')
    print(info)
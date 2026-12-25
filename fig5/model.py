"""Shared PyTorch primitives. No scenario or simulator state enters the learner."""
from copy import deepcopy
from dataclasses import dataclass, asdict, replace
from collections import deque
import math
import numpy as np
import torch
from torch import nn

STATE, CAPACITY, BATCH, WINDOW = 60, 500, 32, 2000


@dataclass(frozen=True)
class Config:
    mode: str = 'strict-paper'
    variant: str = 'strict'
    encoding: str = 'scalar'
    history: int = 30
    width: int = 64
    gamma: float = .95
    batch: int = 32
    capacity: int = 500
    target: int = 200
    warmup: int = 201
    eps_start: float = .1
    eps_min: float = .001
    decay: float = .996
    after_update: bool = False
    optimizer: str = 'rmsprop'
    lr: float = .01
    weight_decay: float = 0.
    clip: float = 0.
    huber: bool = False
    double: bool = False
    rms_alpha: float = .9
    rms_eps: float = 1e-7
    window: int = 2000
    threshold: float = .05
    min_updates: int = 0
    retrain_eps: float = .1
    pause_greedy: bool = False
    continuous: bool = False
    stride: int = 1
    period_limit: int = 0
    period_interval: int = 500
    period_penalty: float = 1.
    residual_bound: float = .06

    @property
    def dim(self):
        return self.history * (4 if self.encoding=='onehot' else 2)

    def metadata(self):
        return dict(asdict(self),input_size=self.dim,hidden_layers=6,residual_blocks=2,
                    activation='relu',init='xavier_normal',actions=2,
                    adam_betas=[.9,.999],adam_eps=1e-8,huber_beta=1.0)


def preset(name):
    if name=='strict':
        return Config()
    if name=='nimble':
        return replace(Config(),mode='improved',variant=name,min_updates=6000,
                       retrain_eps=.05,pause_greedy=True)
    if name not in ('adam','onehot','period'):
        raise ValueError(name)
    return replace(preset('nimble'),variant=name,eps_start=.5,eps_min=.01,decay=.9993,
                   after_update=True,optimizer='adam',lr=.0007,capacity=4000,clip=5.,
                   encoding='scalar' if name=='adam' else 'onehot',
                   period_limit=30 if name=='period' else 0)


def options(parser):
    parser.add_argument('--variant',choices=['nimble','adam','onehot','period'])
    parser.add_argument('--optimizer',choices=['adam','rmsprop','keras-rmsprop'])
    parser.add_argument('--encoding',choices=['onehot','scalar'])
    for k in ('min-updates','capacity','stride','period-limit'):
        parser.add_argument('--'+k,type=int)
    for k in ('retrain-eps','eps-start','eps-min','decay','lr','weight-decay','clip'):
        parser.add_argument('--'+k,type=float)
    import argparse
    for k in ('pause-greedy','huber','double','after-update'):
        parser.add_argument('--'+k,action=argparse.BooleanOptionalAction,default=None)


def configure(args):
    mode=args.mode
    c=preset('strict' if mode=='strict-paper' else args.variant or 'onehot')
    changes={k:v for k,v in vars(args).items() if k in asdict(c) and v is not None and k not in ('mode','variant')}
    if mode=='strict-paper' and (args.variant or set(changes)-{'optimizer','retrain_eps','continuous'}
                                 or changes.get('optimizer')=='adam'):
        raise ValueError('Use improved for departures from Table 3')
    c=replace(c,**changes)
    if not (0<=c.eps_min<=c.eps_start<=1 and 0<c.decay<=1 and 0<=c.retrain_eps<=1
            and c.capacity>10 and c.lr>0 and c.clip>=0 and c.weight_decay>=0 and c.stride>0
            and c.min_updates>=0 and c.period_limit>=0):
        raise ValueError('Invalid hyperparameters')
    return c


class Nimble:
    def __init__(self,config=None):
        self.cfg=config or preset('nimble')
        self.active=True
        self.baseline=0.
        self.history=deque(maxlen=self.cfg.window)
        self.pauses=self.restarts=0

    def observe(self,avg,agent=None):
        c=self.cfg
        if c.continuous:
            return
        if not self.active:
            if abs(avg-self.baseline)>c.threshold*self.baseline:
                self.active=True
                self.history.clear()
                self.restarts+=1
                if agent is not None:
                    agent.restart()
                return 'resume'
            return
        self.history.append(avg)
        if len(self.history)<c.window or (agent is not None and agent.updates<c.min_updates):
            return
        old=self.history[0]
        if old>0 and abs(avg-old)<c.threshold*old:
            self.active=False
            self.baseline=avg
            self.pauses+=1
            return 'pause'


def advance(state,sent,obs):
    if obs not in (1,-1,2,-2) or (abs(obs)==1)!=bool(sent):
        raise ValueError((sent,obs))
    out=np.empty_like(state)
    if state.size==120:
        out[:-4]=state[4:]
        out[-4:]=0
        out[-4+{1:0,-1:1,2:2,-2:3}[obs]]=1
    else:
        out[:-2]=state[2:]
        out[-2:]=sent,obs
    return out


class QNet(nn.Module):
    def __init__(self,dim=STATE):
        super().__init__()
        self.layers=nn.ModuleList(nn.Linear(a,b) for a,b in zip([dim]+[64]*6,[64]*6+[2]))
        for layer in self.layers:
            nn.init.xavier_normal_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self,x):
        a,b,c,d,e,f,out=self.layers
        x=b(a(x).relu()).relu()
        x=x+d(c(x).relu()).relu()
        x=x+f(e(x).relu()).relu()
        return out(x)


class InsideRMS(torch.optim.Optimizer):
    """RMSprop with the requested epsilon inside the square root."""
    def __init__(self,params,c):
        super().__init__(params,dict(lr=c.lr,alpha=c.rms_alpha,eps=c.rms_eps,wd=c.weight_decay))

    @torch.no_grad()
    def step(self):
        for g in self.param_groups:
            for p in g['params']:
                if p.grad is None:
                    continue
                d=p.grad.add(p,alpha=g['wd']) if g['wd'] else p.grad
                state=self.state[p]
                if not state:
                    state['v']=torch.zeros_like(p)
                v=state['v']
                v.mul_(g['alpha']).addcmul_(d,d,value=1-g['alpha'])
                p.addcdiv_(d,(v+g['eps']).sqrt(),value=-g['lr'])


class Learner:
    def __init__(self,config=None):
        c=self.cfg=config or Config()
        self.net=QNet(c.dim)
        self.target=deepcopy(self.net).requires_grad_(False)
        if c.optimizer=='adam':
            self.optimizer=torch.optim.Adam(self.net.parameters(),lr=c.lr,weight_decay=c.weight_decay,foreach=True)
        elif c.optimizer=='keras-rmsprop':
            self.optimizer=InsideRMS(self.net.parameters(),c)
        else:
            self.optimizer=torch.optim.RMSprop(self.net.parameters(),lr=c.lr,alpha=c.rms_alpha,
                                                eps=c.rms_eps,weight_decay=c.weight_decay)
        self.epsilon=c.eps_start
        self.updates=0
        self.loss=None
        self.cache={}

    def restart(self):
        self.epsilon=max(self.epsilon,self.cfg.retrain_eps)
        self.cache.clear()

    def decay(self):
        self.epsilon=max(self.cfg.eps_min,self.epsilon*self.cfg.decay)

    @torch.no_grad()
    def act(self,state,active=True,prior=None):
        c=self.cfg
        greedy=not active and c.pause_greedy
        if not greedy and not c.after_update:
            self.decay()
        if not greedy and np.random.random()<self.epsilon:
            return int(np.random.randint(2))
        key=None if active else state.tobytes()
        q=self.cache.get(key) if key is not None else None
        if q is None:
            q=self.net(torch.as_tensor(state))
            if key is not None and len(self.cache)<2048:
                self.cache[key]=q
        if prior is not None:
            return int(prior+c.residual_bound*math.tanh(float(q[1]-q[0]))>0)
        return int(q.argmax())

    def fit(self,states,actions,rewards,following):
        c=self.cfg
        self.cache.clear()
        if self.updates%c.target==0:
            self.target.load_state_dict(self.net.state_dict())
        q=self.net(torch.as_tensor(states))
        with torch.no_grad():
            nxt=torch.as_tensor(following)
            future=self.target(nxt)
            best=(future.gather(1,self.net(nxt).argmax(1,keepdim=True)).squeeze(1)
                  if c.double else future.amax(1))
            target=torch.as_tensor(rewards)+c.gamma*best
        pred=q[torch.arange(len(actions)),actions]
        loss=nn.functional.smooth_l1_loss(pred,target) if c.huber else .5*(pred-target).square().mean()
        self.loss=loss.item()
        if not math.isfinite(self.loss):
            raise FloatingPointError(self.updates)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if c.clip:
            nn.utils.clip_grad_norm_(self.net.parameters(),c.clip,error_if_nonfinite=True)
        self.optimizer.step()
        self.updates+=1
        if c.after_update:
            self.decay()


class Replay:
    def __init__(self,lag,config=None):
        c=config or Config()
        self.lag=lag
        self.count=0
        self.capacity=c.capacity
        self.batch=c.batch
        self.states=np.zeros((c.capacity,c.dim),np.float32)
        self.actions=np.zeros(c.capacity,np.int64)
        self.rewards=np.zeros(c.capacity,np.float32)
        self.following=np.zeros_like(self.states)

    def push(self,state,action,reward,following):
        k=self.count%self.capacity
        self.states[k]=state
        self.actions[k]=action
        self.rewards[k]=reward
        self.following[k]=following
        self.count+=1

    def sample(self):
        start=max(0,self.count-self.capacity)
        ids=np.random.randint(start,self.count-self.lag,self.batch)
        i,j=ids%self.capacity,(ids+self.lag)%self.capacity
        return self.states[i],self.actions[i],self.rewards[j],self.following[j]
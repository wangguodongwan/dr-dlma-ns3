"""Run four independent learners under the same delays as the two reservation models."""
from model import preset
from dataclasses import replace
from engine import execute
from scenarios import epoch

D=[1,2,3,4]


def tasks():
    return [('7',[epoch(0,D)],4,c,42) for c in [preset('strict'),preset('onehot'),replace(preset('period'),capacity=12000)]]


if __name__=='__main__':
    execute(tasks(),3)
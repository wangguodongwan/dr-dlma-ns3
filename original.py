"""Run the authors' Run.main and Brain.DQN using a small PyTorch model adapter."""
import ast
import os
import sys
from types import ModuleType

import numpy as np
import torch

from environment import HERE, SOURCE
from model import QNet


class TorchModel:
    def __init__(self, lr):
        self.net = QNet()
        self.opt = torch.optim.RMSprop(self.net.parameters(), lr=lr, alpha=.9, eps=1e-7)

    @torch.no_grad()
    def predict(self, x):
        return self.net(torch.as_tensor(x, dtype=torch.float32)).numpy()

    def get_weights(self):
        return self.net.state_dict()

    def set_weights(self, weights):
        self.net.load_state_dict(weights)

    def fit(self, x, y, batch_size, epochs, verbose):
        assert epochs == 1 and len(x) == batch_size
        pred = self.net(torch.as_tensor(x, dtype=torch.float32))
        loss = (pred - torch.as_tensor(y)).square().mean()
        if not torch.isfinite(loss):
            raise RuntimeError('non-finite loss in original training')
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        self.opt.step()


def load_brain():
    # Load just the published DQN class, skipping the obsolete TF1 session setup.
    # Only the Keras model factory is replaced. Keep Run.py and Brain.py on disk intact.
    file = SOURCE/'Brain.py'
    tree = ast.parse(file.read_text(encoding='utf8'))
    tree.body = [item for item in tree.body if isinstance(item, ast.ClassDef) and item.name == 'DQN']
    brain = ModuleType('Brain')
    brain.np = np
    exec(compile(tree, str(file), 'exec'), brain.__dict__)
    brain.DQN.build_DenseNet_model = lambda self: TorchModel(self.learning_rate)
    sys.modules['Brain'] = brain


if __name__ == '__main__':
    load_brain()
    import Run
    torch.set_num_threads(1)
    torch.manual_seed(42)
    np.random.seed(42)
    output = HERE/'results'/'original-torch-s42'
    (output/'rewards').mkdir(parents=True, exist_ok=True)
    os.chdir(output)  # Run.main writes to ./rewards
    Run.env = Run.ENVIRONMENT(state_size=60)
    Run.dqn_agent = Run.DQN(60, 2, 2, 10, memory_size=500, replace_target_iter=200,
                            batch_size=32, learning_rate=.01, gamma=.95,
                            epsilon=.1, epsilon_min=.001, epsilon_decay=.996)
    def progress(value, *more):
        if not isinstance(value, int) or value % 10000 == 0:
            print(value, *more, flush=True)
    Run.print = progress
    Run.main(50000)
"""Interface to the ns-3.38 discrete-event channel and the published Python reference."""
import ctypes
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
SOURCE = HERE / 'upstream' / 'SimulCode'
sys.path.append(str(SOURCE))


class Reference:
    def __init__(self, used):
        import env
        env.TDMA_counter = 0
        self.env = env.ENVIRONMENT(state_size=60)
        self.env.action_list = [0]*(10-used) + [1]*used

    def step(self, action):
        return self.env.step(action)

    def close(self):
        pass


class Ns3:
    def __init__(self, used):
        self.lib = ctypes.CDLL(str(HERE / 'build' / 'channel.so'))
        self.lib.dr_start.argtypes = self.lib.dr_step.argtypes = [ctypes.c_int]
        self.lib.dr_close.restype = None
        if self.lib.dr_start(used):
            raise RuntimeError('Invalid channel parameters or Aqua-Sim propagation delay')

    def step(self, action):
        obs = self.lib.dr_step(action)
        return obs, int(obs > 0), int(obs == 1), int(obs == 2)

    def close(self):
        self.lib.dr_close()
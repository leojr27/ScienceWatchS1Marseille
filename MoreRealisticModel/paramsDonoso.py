from dataclasses import dataclass, field
import numpy as np

@dataclass
class Params:
    connectiviti: float = 0.2     # fraction of neurons connected to each other, standard = 0.2
    n: int = 5000          # number of neurons
    dt: float = 0.1        # time step (ms)
    t_max: float = 1100.0  # simulated time (ms)
    tau: float = 20.0      # membrane time constant (ms)
    theta: float = 20.0    # threshold (mV, relative to rest)
    v_reset: float = 10.0  # reset voltage (mV): potential after spike
    mu_ext: float = 25.0   # constant test input (mV), above threshold
    j: float = 0.1         # inhibition size (mV), typical value in footnote 5
    delta: float = 1.0       # latency between a spike and the start of its effect (ms)
    tau_r: float = 0.45      # rise time, recurrent GABA synapse (ms)
    tau_d: float = 1.2       # decay time, recurrent GABA synapse (ms)
    tau_r_ext: float = 0.5   # rise time, external AMPA synapse (ms)
    tau_d_ext: float = 2.0   # decay time, external AMPA synapse (ms)
    seed: int = 1          # for reproducible randomness
    sigma_ext: float = 1.0     # 1.0, 2.0, 5.0

    # derived values: calculated in __post_init__
    c: int = field(init=False)
    c_ext: int = field(init=False)
    j_ext: float = field(init=False)
    nu_ext: float = field(init=False)

    def __post_init__(self):
        self.c = int(self.n * self.connectiviti)
        self.c_ext = self.c
        self.j_ext = self.sigma_ext**2 / self.mu_ext
        self.nu_ext = 1000 * self.mu_ext / (self.j_ext * self.tau * self.c_ext)

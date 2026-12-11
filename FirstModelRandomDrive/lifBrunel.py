import numpy as np
from paramsBrunel import Params


class LIFPopulation:
    def __init__(self, p, rng):
        self.tau = p.tau
        self.theta = p.theta
        self.v_reset = p.v_reset
        self.V = np.zeros(p.n)

    def step(self, dt, kicks, rI=0.0):
        self.V += dt / self.tau * (-self.V + rI)
        self.V += kicks
        spiked = self.V >= self.theta
        self.V[spiked] = self.v_reset
        return spiked

class Recorder:

    def __init__(self, n_steps, n, record_V=True):
        self.V = np.zeros((n_steps, n)) if record_V else None
        self.spikes = np.zeros((n_steps, n), dtype=bool)

    def record(self, i, V, spiked):
        if self.V is not None:
            self.V[i] = V
        self.spikes[i] = spiked

    @classmethod
    def from_arrays(cls, V, spikes):
        rec = cls.__new__(cls)
        rec.V = V
        rec.spikes = spikes
        return rec

class Simulation:
    def __init__(self, p):
        self.p = p
        rng = np.random.default_rng(p.seed)
        self.pop = LIFPopulation(p, rng)
        self.conn = Connectivity(p.n, p.c, rng)
        self.delay = DelayBuffer(round(p.delta / p.dt), p.n)
        self.drive = ExternalDrive(p, rng)

    def run(self, verbose=True, record_V=True):
        n_steps = int(round(self.p.t_max / self.p.dt))
        progress = Progress(n_steps) if verbose else None
        rec = Recorder(n_steps, self.p.n, record_V)
        for i in range(n_steps):
            arriving = self.delay.arriving()
            kicks = self.drive.kicks() - self.p.j * self.conn.count(arriving)
            spiked = self.pop.step(self.p.dt, kicks)
            self.delay.push(spiked)
            rec.record(i, self.pop.V, spiked)
            if progress:
                progress.update(i)
        return rec

class Connectivity:
    def __init__(self, n, c, rng):
        self.sources = np.zeros((n, c), dtype=int)
        for i in range(n):
            choice = rng.choice(n - 1, size=c, replace=False)
            choice[choice >= i] += 1       # skip neuron i itself
            self.sources[i] = choice

    def count(self, spikes):
        return spikes[self.sources].sum(axis=1)

class DelayBuffer:
    def __init__(self, n_delay, n):
        self.buf = np.zeros((n_delay, n), dtype=bool)
        self.pos = 0

    def arriving(self):
        return self.buf[self.pos]

    def push(self, spiked):
        self.buf[self.pos] = spiked
        self.pos = (self.pos + 1) % len(self.buf)

import time

class Progress:
    def __init__(self, n_steps, every=10):
        self.n_steps = n_steps
        self.every = every            # print every x percent
        self.next_report = every
        self.t0 = time.perf_counter()

    def update(self, i):
        percent = 100 * (i + 1) / self.n_steps
        if percent >= self.next_report:
            elapsed = time.perf_counter() - self.t0
            remaining = elapsed / percent * (100 - percent)
            print(f"{percent:5.1f} %  elapsed {elapsed:6.1f} s  remaining ~{remaining:6.1f} s")
            self.next_report += self.every

class ExternalDrive:
    def __init__(self, p, rng):
        self.rng = rng
        self.n = p.n
        self.j_ext = p.j_ext
        self.lam = p.c_ext * p.nu_ext / 1000.0 * p.dt

    def kicks(self):
        return self.j_ext * self.rng.poisson(self.lam, self.n)




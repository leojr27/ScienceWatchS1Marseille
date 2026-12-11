import json, hashlib, time
import numpy as np
from dataclasses import asdict
from lifDonoso import Simulation, Recorder
from paramsDonoso import Params
from pathlib import Path

CODE_VERSION = "4"   # raise this whenever the simulation code changes

def run_key(p):
    text = json.dumps(asdict(p), sort_keys=True) + CODE_VERSION
    return hashlib.sha1(text.encode()).hexdigest()[:10]

LABELS = {"sigma_ext": "sig", "mu_ext": "mu", "t_max": "T", "seed": "seed"}

def run_name(p):
    parts = [f"{short}{getattr(p, key):g}" for key, short in LABELS.items()]
    return "_".join(parts) + "_" + run_key(p)[:6]

class RunStore:
    def __init__(self, folder="runs"):
        self.folder = Path(folder)

    def _dir(self, p):
        return self.folder / run_name(p)

    def exists(self, p):
        return (self._dir(p) / "done").exists()

    def save(self, p, rec, seconds):
        d = self._dir(p)
        d.mkdir(parents=True, exist_ok=True)
        if rec.V is not None:
            np.save(d / "V.npy", rec.V.astype(np.float32))
        np.savez_compressed(d / "spikes.npz", spikes=rec.spikes)
        meta = {"params": asdict(p), "code_version": CODE_VERSION,
                "run_seconds": seconds}
        (d / "params.json").write_text(json.dumps(meta, indent=2))
        (d / "done").touch()

    def load(self, p, mmap=True):
        d = self._dir(p)
        V_file = d / "V.npy"
        V = np.load(V_file, mmap_mode="r" if mmap else None) if V_file.exists() else None
        spikes = np.load(d / "spikes.npz")["spikes"]
        return Recorder.from_arrays(V, spikes)

def cached_run(p, store, force=False, record_V=True):
    if not store.exists(p) or force:
        t0 = time.perf_counter()
        rec = Simulation(p).run(record_V=record_V)
        store.save(p, rec, time.perf_counter() - t0)
    else:
        print("loading saved run")
    return store.load(p)
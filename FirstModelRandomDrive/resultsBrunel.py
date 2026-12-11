import re
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import welch

from storageBrunel import cached_run, run_key, run_name
from analysisBrunel import summarise_run, PopulationActivity
from paramsBrunel import Params


TABLE_PATH = Path("results_1100.csv")
SKIP_MS, BIN_MS, MAX_LAG_MS = 200.0, 0.4, 50.0    # analysis settings, the same for every row


def load_table(path=TABLE_PATH):
    """Read the results table. Gives an empty table if the file does not exist yet."""
    if Path(path).exists():
        return pd.read_csv(path)
    return pd.DataFrame()


def _merge(table, new_rows, redo):
    new = pd.DataFrame(new_rows)
    if len(table) and redo:
        table = table[~table["key"].isin(new["key"])]     # replace old rows of the same run
    return pd.concat([table, new], ignore_index=True)


TABLE_PATH = Path("results_1100.csv")
ARRAYS_PATH = Path("spectra_1100.npz")
SKIP_MS, BIN_MS, MAX_LAG_MS = 200.0, 0.4, 50.0     # settings of the fit, the same for every row
AC_MAX_LAG_MS = 200.0                              # the saved autocorrelation goes up to this lag
PSD_SEGMENT_MS = 200.0                             # length of the pieces for the spectrum (5 Hz resolution)
PSD_MAX_HZ = 500.0


def load_table(path=TABLE_PATH):
    if Path(path).exists():
        return pd.read_csv(path)
    return pd.DataFrame()

def load_arrays(path=ARRAYS_PATH):
    """Autocorrelations and spectra of all runs. Gives None if the file does not exist yet."""
    if not Path(path).exists():
        return None
    z = np.load(path, allow_pickle=False)
    return dict(keys=list(z["keys"]), lags=z["lags"], ac=z["ac"], freqs=z["freqs"], psd=z["psd"])

def load_spectra(segment_ms=PSD_SEGMENT_MS):
    """Spectra of all runs, computed from the saved counts with the chosen piece length."""
    cnt = np.load(COUNTS_PATH)
    psd = []
    for c in cnt["counts"]:
        freqs, p = population_spectrum(c, segment_ms=segment_ms)
        psd.append(p)
    return dict(keys=cnt["keys"], freqs=freqs, psd=np.array(psd))


def population_counts(spikes, dt, skip_ms=SKIP_MS, bin_ms=BIN_MS):
    """Number of spikes of the whole network in every bin (after skip_ms)."""
    per_step = spikes[int(skip_ms / dt):].sum(axis=1)
    k = int(round(bin_ms / dt))
    n_bins = len(per_step) // k
    return per_step[: n_bins * k].reshape(n_bins, k).sum(axis=1).astype(float)


def population_spectrum(counts, bin_ms=BIN_MS, segment_ms=PSD_SEGMENT_MS, max_hz=PSD_MAX_HZ):
    """Power spectrum (Welch): cut the signal into overlapping pieces and average their spectra."""
    nperseg = int(round(segment_ms / bin_ms))
    f, pxx = welch(counts - counts.mean(), fs=1000.0 / bin_ms, window="hann",
                   nperseg=nperseg, noverlap=nperseg // 2)
    keep = f <= max_hz
    return f[keep], pxx[keep]


def _merge(table, new_rows):
    new = pd.DataFrame(new_rows)
    if len(table):
        table = table[~table["key"].isin(new["key"])]       # a new row replaces an old row of the same run
    return pd.concat([table, new], ignore_index=True)


def _merge_arrays(arr, keys, ac, psd, lags, freqs):
    new_keys = set(keys)
    if arr is None:
        return dict(keys=list(keys), lags=lags, ac=np.array(ac), freqs=freqs, psd=np.array(psd))
    keep = [i for i, k in enumerate(arr["keys"]) if k not in new_keys]
    return dict(keys=[arr["keys"][i] for i in keep] + list(keys), lags=lags,
                ac=np.vstack([arr["ac"][keep], np.array(ac)]), freqs=freqs,
                psd=np.vstack([arr["psd"][keep], np.array(psd)]))


def _save_arrays(arr, path):
    np.savez_compressed(path, keys=np.array(arr["keys"], dtype=str), lags=arr["lags"],
                        ac=arr["ac"], freqs=arr["freqs"], psd=arr["psd"])


def update_table(params_list, store, path=TABLE_PATH, arrays_path=ARRAYS_PATH, redo=False, save_every=20):
    """Analyse every run of params_list that is not in the files yet. One row in the table per run,
    plus the autocorrelation and the spectrum of the run in the npz file."""
    table = load_table(path)
    arr = load_arrays(arrays_path)
    done = (set(table["key"]) if len(table) else set()) & (set(arr["keys"]) if arr else set())
    todo = [p for p in params_list if redo or run_key(p) not in done]
    print(f"{len(todo)} runs to analyse, {len(params_list) - len(todo)} already done")

    rows, keys, acs, psds = [], [], [], []
    lags = arr["lags"] if arr else None
    freqs = arr["freqs"] if arr else None

    for i, p in enumerate(todo, start=1):
        rec = cached_run(p, store, record_V=False)

        out = summarise_run(rec.spikes, p.dt, skip_ms=SKIP_MS, bin_ms=BIN_MS, max_lag_ms=MAX_LAG_MS)
        out["n_swings"] = out["tau_c"] * out["freq_hz"] / 1000.0
        rows.append(dict(key=run_key(p), mu_ext=p.mu_ext, sigma_ext=p.sigma_ext,
                         seed=p.seed, t_max=p.t_max, max_lag_ms=MAX_LAG_MS, **out))

        act = PopulationActivity(rec.spikes, p.dt, bin_ms=BIN_MS, skip_ms=SKIP_MS)
        lags, ac = act.autocorrelation(max_lag_ms=AC_MAX_LAG_MS)
        freqs, psd = population_spectrum(population_counts(rec.spikes, p.dt))
        keys.append(run_key(p)); acs.append(ac); psds.append(psd)

        if i % save_every == 0 or i == len(todo):
            table = _merge(table, rows)
            arr = _merge_arrays(arr, keys, acs, psds, lags, freqs)
            rows, keys, acs, psds = [], [], [], []
            table.to_csv(path, index=False)
            _save_arrays(arr, arrays_path)
            print(f"{i}/{len(todo)} saved")
    return table

NAME_RE = re.compile(r"^sig(?P<sigma>[-+\d.eE]+)_mu(?P<mu>[-+\d.eE]+)_T(?P<T>[-+\d.eE]+)"
                     r"_seed(?P<seed>[-+\d.eE]+)_(?P<key>\w+)$")


def params_from_runs(runs_dir, t_max=1100.0):
    """Read the run folder names and rebuild the Params of every run with this t_max."""
    base = Params()
    found, unmatched = [], []
    n_folders = n_unparsed = 0

    for d in sorted(Path(runs_dir).iterdir()):
        if not d.is_dir():
            continue
        n_folders += 1
        m = NAME_RE.match(d.name)
        if m is None:                       # old folders with random names
            n_unparsed += 1
            continue
        if not np.isclose(float(m["T"]), t_max):
            continue

        mu, sigma, seed = float(m["mu"]), float(m["sigma"]), int(float(m["seed"]))
        # the name only holds sigma with 6 digits, so also try sigma = sqrt(0.1*mu) (path of the paper)
        for s in (sigma, float(np.sqrt(0.1 * mu))):
            p = replace(base, mu_ext=mu, sigma_ext=s, t_max=float(t_max), seed=seed)
            if run_name(p) == d.name:       # the safety check
                found.append(p)
                break
        else:
            unmatched.append(d.name)

    print(f"folders: {n_folders}, name not readable (old): {n_unparsed}, "
          f"with T={t_max:g} and accepted: {len(found)}, with T={t_max:g} but rejected: {len(unmatched)}")
    return found, unmatched

COUNTS_PATH = Path("counts_1100.npz")

def _save_counts(have, path):
    np.savez_compressed(path, keys=np.array(list(have)), counts=np.stack(list(have.values())))

def update_counts(params_list, store, path=COUNTS_PATH):
    """Save the binned population counts of every run, so any spectrum can be computed later."""
    have = {}
    if path.exists():
        old = np.load(path)
        have = {str(k): c for k, c in zip(old["keys"], old["counts"])}
    for i, p in enumerate(params_list, 1):
        key = run_key(p)
        if key in have:
            continue
        rec = cached_run(p, store, record_V=False)
        act = PopulationActivity(rec.spikes, p.dt, bin_ms=BIN_MS, skip_ms=SKIP_MS)
        have[key] = act.counts.astype(np.int16)
        if i % 50 == 0:
            _save_counts(have, path)
    _save_counts(have, path)
    return have

def spectrum_from_counts(counts, segment_ms, bin_ms=BIN_MS, max_hz=PSD_MAX_HZ):
    f, p = welch(counts.astype(float), fs=1000.0 / bin_ms,
                 nperseg=int(round(segment_ms / bin_ms)))
    keep = f <= max_hz
    return f[keep], p[keep]
import numpy as np
from scipy.optimize import curve_fit
from scipy.signal import find_peaks
import matplotlib.pyplot as plt
import json, hashlib
from dataclasses import asdict


def damped_cosine(s, c0, omega, tau_c):
        return 1.0 + c0 * np.exp(-np.abs(s) / tau_c) * np.cos(omega * s)

class AutocorrelationFit:
    def __init__(self, lags, ac, min_lag_ms=3.0):
        keep = lags >= min_lag_ms
        self.lags = lags[keep]
        self.ac = ac[keep]

    def initial_guess(self):
        prominence = 0.2 * (self.ac.max() - self.ac.min())
        peaks, _ = find_peaks(self.ac, prominence=prominence)
        first = peaks[0]
        if self.ac[first] <= 1.0:
            raise IndexError("first peak lies below the baseline: no oscillation")
        period = self.lags[first]
        return [self.ac[first] - 1.0, 2 * np.pi / period, 5 * period]

    def fit(self):
        p0 = self.initial_guess()
        popt, pcov = curve_fit(damped_cosine, self.lags, self.ac,
                               p0=p0, bounds=(0, np.inf))
        self.c0, self.omega, self.tau_c = popt
        self.pcov = pcov
        self.residual = self.ac - damped_cosine(self.lags, *popt)
        return popt

    @property
    def frequency_hz(self):
        return self.omega / (2 * np.pi) * 1000

    def plot(self):
        fit_curve = damped_cosine(self.lags, self.c0, self.omega, self.tau_c)
        envelope = self.c0 * np.exp(-self.lags / self.tau_c)

        fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True,
                                       gridspec_kw={"height_ratios": [3, 1]})
        ax1.plot(self.lags, self.ac, ".", label="autocorrelation")
        ax1.plot(self.lags, fit_curve, label="fit")
        ax1.plot(self.lags, 1 + envelope, "--", color="gray")
        ax1.plot(self.lags, 1 - envelope, "--", color="gray")
        ax1.axhline(1.0, color="k", linewidth=0.5)
        ax1.set_ylabel("autocorrelation")
        ax1.legend()

        ax2.plot(self.lags, self.residual, ".")
        ax2.axhline(0.0, color="k", linewidth=0.5)
        ax2.set_xlabel("lag (ms)")
        ax2.set_ylabel("residual")
        plt.show()

class PopulationActivity:
    def __init__(self, spikes, dt, bin_ms=0.4, skip_ms=200.0):
        bin_steps = round(bin_ms / dt)
        skip = round(skip_ms / dt)
        counts = spikes[skip:].sum(axis=1)
        n_bins = len(counts) // bin_steps
        counts = counts[:n_bins * bin_steps].reshape(n_bins, bin_steps).sum(axis=1)
        self.counts = counts
        self.bin_ms = bin_ms
        self.n = spikes.shape[1]
        self.skip_ms = skip_ms

    def rate_hz(self):
        rate = self.counts / (self.n * self.bin_ms) * 1000.0
        t = self.skip_ms + (np.arange(len(rate)) + 0.5) * self.bin_ms
        return t, rate

    def autocorrelation(self, max_lag_ms=300.0):
        x = self.counts / self.counts.mean()
        n = len(x)
        f = np.fft.rfft(x, 2 * n)
        ac = np.fft.irfft(f * np.conj(f))[:n]
        ac /= np.arange(n, 0, -1)
        n_lags = int(max_lag_ms / self.bin_ms)
        lags = np.arange(n_lags) * self.bin_ms
        return lags, ac[:n_lags]

class SingleNeuronStats:
    def __init__(self, spikes, dt, skip_ms=200.0):
        skip = round(skip_ms / dt)
        self.dt = dt
        self.spikes = spikes[skip:]
        self.duration_s = len(self.spikes) * dt / 1000.0
        self.isi_list = self._compute_isis()

    def rates(self):
        return self.spikes.sum(axis=0) / self.duration_s

    def _compute_isis(self):
        out = []
        for i in range(self.spikes.shape[1]):
            times = np.flatnonzero(self.spikes[:, i]) * self.dt
            out.append(np.diff(times))
        return out

    def cv(self, min_isis=5):
        values = np.full(self.spikes.shape[1], np.nan)
        for i, x in enumerate(self.isi_list):
            if len(x) >= min_isis:
                values[i] = x.std() / x.mean()
        return values

    def summary(self):
        r, cv = self.rates(), self.cv()
        print(f"rate per neuron: mean {r.mean():.2f} Hz, "
                f"min {r.min():.2f}, max {r.max():.2f}")
        print(f"CV of ISIs: mean {np.nanmean(cv):.2f} "
                f"({np.isfinite(cv).sum()} neurons with enough spikes)")

    import matplotlib.pyplot as plt

def plot_overview(spikes, dt, length_ms=100.0, n_show=50, skip_ms=200.0,
                  bin_ms=0.4, ac_max_lag_ms=50.0, t0_ms=None):
    t_total = spikes.shape[0] * dt
    if t_total < skip_ms + length_ms:
        raise ValueError(f"run is too short: {t_total:.0f} ms, "
                         f"need at least {skip_ms + length_ms:.0f} ms")
    if t0_ms is None:
        t0_ms = t_total - length_ms
    if t0_ms < skip_ms or t0_ms + length_ms > t_total:
        raise ValueError(f"time window {t0_ms}-{t0_ms + length_ms} ms is outside "
                         f"the usable part of the run ({skip_ms}-{t_total} ms)")

    stats = SingleNeuronStats(spikes, dt, skip_ms)
    act = PopulationActivity(spikes, dt, bin_ms=bin_ms, skip_ms=skip_ms)

    fig = plt.figure(figsize=(11, 6))
    gs = fig.add_gridspec(2, 2, width_ratios=[3, 1])
    ax_ras = fig.add_subplot(gs[0, 0])                     # top left
    ax_act = fig.add_subplot(gs[1, 0], sharex=ax_ras)      # bottom left
    ax_isi = fig.add_subplot(gs[0, 1])                     # top right
    ax_ac = fig.add_subplot(gs[1, 1])                      # bottom right

    # raster: one small square per spike of the first n_show neurons
    s0, s1 = round(t0_ms / dt), round((t0_ms + length_ms) / dt)
    rows, idx = np.nonzero(spikes[s0:s1, :n_show])
    ax_ras.plot((rows + s0) * dt, idx, "s", ms=1.5, color="k")
    ax_ras.set_ylim(-0.5, n_show - 0.5)
    ax_ras.set_ylabel("neuron")
    ax_ras.tick_params(labelbottom=False)

    # global activity: spikes of all neurons per bin, drawn as bars
    t, _ = act.rate_hz()                                   # we only need the bin centres
    window = (t >= t0_ms) & (t < t0_ms + length_ms)
    ax_act.bar(t[window], act.counts[window], width=act.bin_ms, color="k")
    ax_act.set_xlim(t0_ms, t0_ms + length_ms)
    ax_act.set_xlabel("time (ms)")
    ax_act.set_ylabel(f"spikes per {bin_ms} ms bin")

    # ISI histogram of all neurons, drawn as an outline like in the paper
    all_isis = np.concatenate(stats.isi_list)
    ax_isi.hist(all_isis, bins=100, range=(0, 500), histtype="step", color="k")
    ax_isi.set_xlabel("ISI (ms)")

    # autocorrelation of the global activity, short lags only
    lags, ac = act.autocorrelation(max_lag_ms=ac_max_lag_ms)
    ax_ac.plot(lags, ac, color="k")
    ax_ac.set_ylim(0, 2.5)
    ax_ac.set_xlabel("lag (ms)")
    ax_ac.set_ylabel("AC")
    try:
        f = AutocorrelationFit(lags, ac)
        f.fit()
        ax_ac.plot(f.lags, damped_cosine(f.lags, f.c0, f.omega, f.tau_c), "r--", lw=1)
    except (IndexError, RuntimeError):
        pass    # no oscillation found, so there is no fit line to draw

    fig.tight_layout()
    plt.show()

def summarise_run(spikes, dt, skip_ms=200.0, bin_ms=0.4, max_lag_ms=50.0):
    act = PopulationActivity(spikes, dt, bin_ms=bin_ms, skip_ms=skip_ms)
    lags, ac = act.autocorrelation(max_lag_ms=max_lag_ms)
    stats = SingleNeuronStats(spikes, dt, skip_ms)

    out = dict(rate_hz=stats.rates().mean(), status="ok",
               c0=np.nan, freq_hz=np.nan, tau_c=np.nan)
    try:
        f = AutocorrelationFit(lags, ac)
        f.fit()
        out.update(c0=f.c0, freq_hz=f.frequency_hz, tau_c=f.tau_c)
    except IndexError:          # find_peaks found no peak: no visible oscillation
        out["status"] = "no peak"
    except RuntimeError:        # curve_fit did not converge
        out["status"] = "fit failed"
    return out
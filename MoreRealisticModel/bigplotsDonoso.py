# bigplots.py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.colors import LogNorm, Normalize
from matplotlib.cm import ScalarMappable
from matplotlib.patches import Rectangle
from matplotlib.collections import PatchCollection
from resultsDonoso import (load_table, load_arrays, load_spectra, population_spectrum, COUNTS_PATH, PSD_SEGMENT_MS)
from analysisDonoso import AutocorrelationFit          # your file with AutocorrelationFit


def refit_from_arrays(max_lag_ms, c0_max=3.0, tau_min=0.5):
    """Fit the damped cosine again to the saved autocorrelations, using only lags up to max_lag_ms.
    Fits with c0 > c0_max or tau_c < tau_min (ms) are marked 'implausible'."""
    table = load_table()
    arr = load_arrays()
    use = arr["lags"] < max_lag_ms - 1e-9
    lags = arr["lags"][use]
    rows = []
    for key, ac in zip(arr["keys"], arr["ac"][:, use]):
        out = dict(key=key, status="ok", c0=np.nan, freq_hz=np.nan, tau_c=np.nan)
        try:
            f = AutocorrelationFit(lags, ac)
            f.fit()
            out.update(c0=f.c0, freq_hz=f.frequency_hz, tau_c=f.tau_c)
        except IndexError:
            out["status"] = "no peak"
        except RuntimeError:
            out["status"] = "fit failed"
        rows.append(out)
    df = pd.DataFrame(rows)
    implausible = (df["status"] == "ok") & ((df["c0"] > c0_max) | (df["tau_c"] < tau_min))
    df.loc[implausible, "status"] = "implausible"
    df.loc[df["status"] != "ok", ["c0", "freq_hz", "tau_c"]] = np.nan
    df["n_swings"] = df["tau_c"] * df["freq_hz"] / 1000.0
    return df.merge(table[["key", "mu_ext", "sigma_ext", "seed"]], on="key")


def cell_table(df):
    """Mean over the seeds for every (mu, sigma) cell of the grid, plus the number of seeds and of failed fits."""
    d = df.copy()
    d["mu_ext"] = d["mu_ext"].round(3)
    d["sigma_ext"] = d["sigma_ext"].round(3)
    on_grid = (np.isclose(d["mu_ext"] * 4, np.round(d["mu_ext"] * 4)) &
               np.isclose(d["sigma_ext"] * 4, np.round(d["sigma_ext"] * 4)))
    d = d[on_grid]                                        # only the points of the 0.25 grid
    g = d.groupby(["mu_ext", "sigma_ext"])
    cells = g.mean(numeric_only=True).drop(columns=["seed"], errors="ignore")
    cells["n_seeds"] = g["seed"].nunique()
    if "status" in d:
        cells["n_failed"] = g["status"].apply(lambda s: int(s.isin(["fit failed", "no peak"]).sum()))
        cells["n_implausible"] = g["status"].apply(lambda s: int((s == "implausible").sum()))
    return cells


def draw_map(ax, cells, col, title, c0_cells=None, c_noise=0.15, cap=None, levels=None, log=False,
             area_min=0.4, seeds_full=5):
    """One map. Every cell is a coloured square in the middle of the cell. Its area is the share
    seeds / seeds_full of the cell area, so the cell with the most seeds is filled completely.
    Red x: failed fit, magenta +: implausible fit."""
    z = cells[col].copy()
    if c0_cells is not None:
        z = z.where(c0_cells.reindex(z.index) > c_noise)       # hide cells without a real oscillation
    grid = z.unstack("sigma_ext")                              # rows: mu, columns: sigma
    seeds = cells["n_seeds"].unstack("sigma_ext")

    step_mu = np.diff(np.sort(grid.index.values)).min()
    step_mu= 1.0        # smallest mu spacing in the data
    step_sig = np.diff(np.sort(grid.columns.values)).min()     # smallest sigma spacing in the data
    mu = np.round(np.arange(grid.index.min(), grid.index.max() + step_mu / 2, step_mu), 3)
    sig = np.round(np.arange(grid.columns.min(), grid.columns.max() + step_sig / 2, step_sig), 3)
    grid = grid.reindex(index=mu, columns=sig)
    seeds = seeds.reindex(index=mu, columns=sig)

    vals = grid.values.astype(float)
    if cap is not None:
        vals = np.minimum(vals, cap)                           # NaN stays NaN
    lo, hi = np.nanmin(vals), np.nanmax(vals)
    norm = LogNorm(vmin=lo, vmax=hi) if log else Normalize(vmin=lo, vmax=hi)
    cmap = plt.get_cmap("viridis")

    if seeds_full is None:
        seeds_full = int(np.nanmax(seeds.values))              # the most seeds that any cell has
    frac = np.clip(seeds.values / seeds_full, area_min, 1.0)   # share of the cell area that gets coloured
    side_x = step_sig * np.sqrt(frac)                          # width and height shrink by the same factor,
    side_y = step_mu * np.sqrt(frac)                           # so the tile keeps the shape of the cell
    patches, colours = [], []
    for i, m in enumerate(mu):
        for j, s in enumerate(sig):
            if np.isnan(vals[i, j]) or np.isnan(seeds.values[i, j]):
                continue
            patches.append(Rectangle((s - side_x[i, j] / 2, m - side_y[i, j] / 2), side_x[i, j], side_y[i, j]))
            colours.append(vals[i, j])
    pc = PatchCollection(patches, cmap=cmap, norm=norm, edgecolor="face", linewidth=0.3)
    pc.set_array(np.array(colours))
    ax.add_collection(pc)
    ax.set_xlim(sig[0] - step_sig / 2, sig[-1] + step_sig / 2)
    ax.set_ylim(mu[0] - step_mu / 2, mu[-1] + step_mu / 2)

    cs = None
    if levels:
        lev = [l for l in levels if lo < l < hi]          # only levels inside the colour range
        if lev:
            X, Y = np.meshgrid(sig, mu)
            cs = ax.contour(X, Y, np.ma.masked_invalid(vals), levels=lev,
                            colors="k", linewidths=1.3, zorder=3)
            texts = ax.clabel(cs, fmt="%g", fontsize=8, inline=True, inline_spacing=3)
            for t in texts:                               # number in a small white box
                t.set_bbox(dict(boxstyle="round,pad=0.15", facecolor="white",
                                edgecolor="none", alpha=0.9))

    for count_col, marker, color, label in (("n_failed", "x", "r", "fit failed"),
                                            ("n_implausible", "+", "m", "implausible")):
        if count_col in cells:
            hit = cells[cells[count_col] > 0]
            ax.plot(hit.index.get_level_values("sigma_ext"), hit.index.get_level_values("mu_ext"),
                    marker, color=color, ms=5, mew=1.2, ls="none", label=label)
    ax.set_title(title)
    sm = ScalarMappable(norm=norm, cmap=cmap)
    sm.contour_set = cs                                   # None if there are no lines
    return sm


def plot_window(df, max_lag_ms):
    """Four maps (c0, frequency, tau_c, n_swings) for one fit window."""
    cells = cell_table(df)
    tau_levels = [l for l in (5, 10, 20, 30, 50, 100, 150, 200) if l <= max_lag_ms]
    swing_cap = max_lag_ms / 5
    swing_levels = [l for l in (1, 2, 5, 10, 20, 40) if l <= swing_cap]

    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True, sharey=True)
    pcms = [
        draw_map(axes[0, 0], cells, "c0", "c0 (amplitude)", levels=[0.2, 0.3, 0.5, 0.75, 1.0, 1.5]),
        draw_map(axes[0, 1], cells, "freq_hz", "frequency (Hz)", c0_cells=cells["c0"]),
        draw_map(axes[1, 0], cells, "tau_c", f"tau_c (ms), capped at {max_lag_ms:g}",
                 c0_cells=cells["c0"], cap=max_lag_ms, levels=tau_levels),
        draw_map(axes[1, 1], cells, "n_swings", f"n_swings, capped at {swing_cap:g}",
                 c0_cells=cells["c0"], cap=swing_cap, levels=swing_levels),
    ]
    for ax, pcm in zip(axes.ravel(), pcms):
        add_colorbar(fig, ax, pcm)
    for ax in axes[1]:
        ax.set_xlabel("sigma_ext (mV)")
    for ax in axes[:, 0]:
        ax.set_ylabel("mu_ext (mV)")
    axes[0, 0].legend(loc="lower right", fontsize=7)
    fig.suptitle(f"fit window: {max_lag_ms:g} ms   (area of the square in a cell = number of seeds; full cell = most seeds)")
    plt.tight_layout()
    plt.show()


def spectrum_summary(f_lo=40.0, f_hi=400.0, base_lo=400.0, segment_ms=PSD_SEGMENT_MS):
    """Peak of the saved spectrum of every run: its frequency, and its height divided by the flat level at high frequencies."""
    arr = load_spectra(segment_ms)  
    table = load_table()
    freqs = arr["freqs"]
    band = (freqs >= f_lo) & (freqs <= f_hi)
    base = freqs >= base_lo
    rows = []
    for key, psd in zip(arr["keys"], arr["psd"]):
        i = np.argmax(psd[band])
        rows.append(dict(key=key, f_peak=freqs[band][i], peak_ratio=psd[band][i] / psd[base].mean()))
    return pd.DataFrame(rows).merge(table[["key", "mu_ext", "sigma_ext", "seed"]], on="key")


def plot_spectrum_maps(spec_df, c0_cells):
    cells = cell_table(spec_df)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharex=True, sharey=True)
    p1 = draw_map(axes[0], cells, "f_peak", "peak frequency of the spectrum (Hz)", c0_cells=c0_cells)
    p2 = draw_map(axes[1], cells, "peak_ratio", "peak height / flat level (log scale)", log=True)
    for ax, p in zip(axes, (p1, p2)):
        add_colorbar(fig, ax, p)
        ax.set_xlabel("sigma_ext (mV)")
    axes[0].set_ylabel("mu_ext (mV)")
    axes[0].legend(loc="lower right", fontsize=7)
    plt.tight_layout()
    plt.show()


def plot_spectra_along_path(mus=(21, 22, 23, 24, 25, 26, 28, 30), log=False, segment_ms=PSD_SEGMENT_MS):
    arr = load_spectra(segment_ms)          # was: load_arrays()
    """Spectra of the runs on the path of the paper (sigma^2 = 0.1 * mu), seed 1."""
    table = load_table()
    pos = {k: i for i, k in enumerate(arr["keys"])}
    on_path = table[np.isclose(table["sigma_ext"] ** 2 / table["mu_ext"], 0.1, rtol=1e-3) & (table["seed"] == 1)]
    fig, ax = plt.subplots(figsize=(7, 4))
    if log:
        ax.set_yscale("log")
    for mu in mus:
        row = on_path[np.isclose(on_path["mu_ext"], mu)]
        if not row.empty:
            ax.plot(arr["freqs"], arr["psd"][pos[row["key"].iloc[0]]], label=f"mu = {mu:g}")
    ax.set_xlabel("frequency (Hz)")
    ax.set_ylabel("power spectrum")
    ax.legend(fontsize=7)
    plt.tight_layout()
    plt.show()

CONTOURS = {
    "few": dict(c0=[0.3, 1.0], freq=[100, 150], tau=[10, 30],
                swings=[2, 5], ratio=[10, 100]),
    "standard": dict(c0=[0.2, 0.3, 0.5, 0.75, 1.0, 1.5], freq=[80, 100, 120, 140, 160],
                     tau=[5, 10, 20, 30, 50, 100, 150, 200], swings=[1, 2, 5, 10, 20, 40],
                     ratio=[10, 30, 100, 300]),
    "many": dict(c0=[0.2, 0.3, 0.4, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75],
                 freq=list(range(60, 181, 10)),
                 tau=[5, 10, 15, 20, 30, 40, 50, 75, 100, 150, 200],
                 swings=[1, 2, 3, 5, 7.5, 10, 20, 40], ratio=[5, 10, 20, 50, 100, 200, 500]),
}

def plot_final(max_lag_ms=50, segment_ms=200.0, contours="standard", save_as=None, fit_df=None):
    """All maps in one figure. contours: a preset name from CONTOURS or your own dict with the same keys."""
    lv = CONTOURS[contours] if isinstance(contours, str) else contours
    cells = cell_table(fit_df if fit_df is not None else refit_from_arrays(max_lag_ms))
    spec_cells = cell_table(spectrum_summary(segment_ms=segment_ms))
    c0 = cells["c0"]
    tau_lv = [l for l in lv["tau"] if l <= max_lag_ms]            # no lines above the window
    sw_lv = [l for l in lv["swings"] if l <= max_lag_ms / 5]

    fig, axes = plt.subplots(2, 3, figsize=(17, 9), sharex=True, sharey=True)
    maps = [
        draw_map(axes[0, 0], cells, "c0", "c0 (strength of the oscillation)", levels=lv["c0"]),
        draw_map(axes[0, 1], cells, "freq_hz", "fit frequency (Hz)", c0_cells=c0, levels=lv["freq"]),
        draw_map(axes[0, 2], cells, "tau_c", "tau_c (ms)", c0_cells=c0, cap=max_lag_ms, levels=tau_lv),
        draw_map(axes[1, 0], cells, "n_swings", "n_swings", c0_cells=c0, cap=max_lag_ms / 5, levels=sw_lv),
        draw_map(axes[1, 1], spec_cells, "f_peak", "spectrum peak (Hz)", c0_cells=c0, levels=lv["freq"]),
        draw_map(axes[1, 2], spec_cells, "peak_ratio", "peak / flat level (log)", log=True, levels=lv["ratio"]),
    ]
    for ax, m in zip(axes.ravel(), maps):
        add_colorbar(fig, ax, m)
    for ax in axes[1]:
        ax.set_xlabel("sigma_ext (mV)")
    for ax in axes[:, 0]:
        ax.set_ylabel("mu_ext (mV)")
    fig.suptitle(f"fit window {max_lag_ms:g} ms, spectrum pieces {segment_ms:g} ms, contours: "
                 f"{contours if isinstance(contours, str) else 'custom'}")
    plt.tight_layout()
    
    if save_as:
        fig.savefig(save_as, dpi=200, bbox_inches="tight")
    plt.show()

def add_colorbar(fig, ax, sm):
    cb = fig.colorbar(sm, ax=ax)
    if getattr(sm, "contour_set", None) is not None:
        cb.add_lines(sm.contour_set)                      # the lines also appear on the colour bar
    return cb
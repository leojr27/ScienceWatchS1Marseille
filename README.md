# Inhibitory LIF network: delta synapses and double-exponential synapses

Two versions of the same simulation project (Brunel & Hakim 1999 replication and an extension towards
Donoso et al. 2018):

| Folder | Model | Notebook |
|---|---|---|
| `FirstModelRandomDrive/` | inhibitory leaky integrate-and-fire network, delta-shaped synaptic kicks (Brunel & Hakim) | `MasterBrunel.ipynb` |
| `MoreRealisticModel/` | same network with double-exponential synapses (recurrent GABA and external AMPA drive) | `MasterDonoso.ipynb` |

The repository contains **code and notebooks only**. There are no simulation data in it. Everybody builds
their own data on their own computer, as described below. The two folders are independent: each one has
its own `runs` folder, its own table and its own spectra. Always work from inside one folder.

## 1. Set-up (once)

```
git clone https://github.com/leojr27/ScienceWatchS1Marseille.git
cd ScienceWatchS1Marseille
pip install numpy scipy pandas matplotlib jupyter
```

Look at the import lines at the top of the notebook for any further package. Then open the notebook of the
model you want (VS Code or `jupyter notebook`).

## 2. Run your own simulations, starting from zero data

In the notebook, run the cells in this order.

1. **Imports.** The first cell (`%load_ext autoreload`, `%autoreload 2`, numpy, pandas, matplotlib, `Params`,
   the functions from the storage and results modules, the plot functions).
   Check that the module names in the import lines match the file names in the folder.
2. **Say what you want to simulate.** This is the only part you normally change. A simulation is described by
   one `Params` object; a list of such objects is a grid. Example (double-exponential model):

   ```python
   from dataclasses import replace
   import numpy as np

   mus    = np.arange(20.0, 30.1, 1.0)     # mean external drive, mV
   sigmas = [1.0, 2.0, 3.0]                # noise of the external drive, mV
   seeds  = [1, 2]                         # random seeds

   params_grid = [replace(Params(), mu_ext=float(m), sigma_ext=float(s), t_max=1100.0, seed=sd)
                  for m in mus for s in sigmas for sd in seeds]
   print(len(params_grid), "simulations")
   ```

   Look at the number it prints before you go on: it tells you how long you will wait.
3. **Run the missing simulations and put them in the table.**

   ```python
   table = update_table(params_grid, store)
   ```

   Every run is saved in the `runs` folder (`params.json` and `spikes.npz`) and its analysis (rate,
   autocorrelation fit, spectrum) is added to the table `results_1100.csv` and to `spectra_1100.npz`.
   These files are created automatically the first time.
4. **Store the population counts**, so the spectra can be recomputed later with any segment length:

   ```python
   have = update_counts(params_grid, store)
   ```
5. **Plot.** Use the plotting cells of the notebook (`refit_from_arrays`, `plot_final`, `show_point`, ...).

You can stop and restart at any time. Each simulation has a key (a hash of all its parameters and of
`CODE_VERSION`). A run whose key is already known is skipped, so running the same cell twice, or a new grid
that overlaps an old one, only computes what is missing.

## 3. Parameters you can change

All parameters are fields of `Params` (in `params*.py`). Use `replace(Params(), name=value, ...)`.

| Field | Meaning | Default |
|---|---|---|
| `n` | number of neurons | 5000 |
| `connectiviti` | connection probability (gives C = 1000 recurrent inputs per neuron) | 0.2 |
| `dt` | time step, ms | 0.1 |
| `t_max` | simulated time, ms | 1100.0 |
| `tau` | membrane time constant, ms | 20 |
| `theta`, `v_reset` | threshold and reset, mV | 20, 10 |
| `j` | size of a recurrent synaptic effect, mV | 0.1 |
| `delta` | delay of the recurrent connection, ms | see `Params()` of your folder |
| `mu_ext`, `sigma_ext` | mean and noise of the external drive, mV | set in the grid |
| `seed` | random seed | 1 |

The double-exponential model has four more fields: `tau_r`, `tau_d` (recurrent GABA synapse, rise and decay
time in ms) and `tau_r_ext`, `tau_d_ext` (external AMPA drive). `c`, `c_ext`, `j_ext` and `nu_ext` are derived
from the others and are not set by hand.

**Rule:** change a parameter only through `replace(Params(), ...)` in the grid. If you change a default inside
`params*.py`, all keys change and the old runs are no longer found.

## 4. Longer simulations (for example on a stronger computer)

`t_max` is part of the key, so a run with `t_max=5000.0` is a different run from the same parameters at 1100
and does not overwrite it. But:

* The result files are named after the run length (`results_1100.csv`, `spectra_1100.npz`,
  `counts_1100.npz`). Use **separate files for each run length.** Change the three constants at the top of
  `results*.py`, for example:

  ```python
  TABLE_PATH  = Path("results_5000.csv")
  ARRAYS_PATH = Path("spectra_5000.npz")
  COUNTS_PATH = Path("counts_5000.npz")
  ```

  and restart the kernel. The counts file may assume equal lengths, so do not mix lengths in one file.
* Do not mix run lengths in one map. Some quantities (the correlation time `tau_c`, the number of swings)
  still drift with run time, so a map from runs of different lengths would show a jump that is not physics.
* Time and disk space grow linearly with `t_max`.
* The analysis settings stay the same (first 200 ms skipped, 50 ms fit window, 200 ms spectrum pieces).

## 5. Sharing and combining runs

* The tables and the `runs` folder are **not** in the repository.
* To use runs from a colleague: copy their run folders (each with `params.json` and `spikes.npz`) into your
  `runs` folder, then

  ```python
  params_all, rejected = params_from_runs(runs_dir)
  table = update_table(params_all, store)
  ```

  A run folder is accepted only if its name matches the key of the same parameters with your code.
  Everything that does not match is listed in `rejected`.

## 6. If the model code is changed

If you change the model itself (not just the grid), raise `CODE_VERSION` in the storage module. Otherwise
runs from the old and from the new code would share the same key. Runs made with an older code version will
then appear in `rejected` and are not used.

## 7. Common problems

* **`NameError` or an old function behaves strangely:** restart the kernel and run the import cell again.
* **`rejected` contains many folders:** the parameters or `CODE_VERSION` differ from the ones the runs were
  made with (check `delta` and the synapse time constants first).
* **`curve_fit` or "no peak" in the table:** a run has too few spikes or no oscillation. That is normal at low
  rates. Filter by the rate (for example ignore rows with `rate_hz < 2`) before you plot.
* **Long waits:** print `len(params_grid)` first and start with one seed on a coarse grid.

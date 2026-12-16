# Example: choosing the selection method

This example runs cluster-based active learning for reactive water (same input files as
`../cluster_based_active_learning_single_statepoint-VASP-dopt`, linked as `ALL_BASE_FILES`) and shows the
two keywords that choose what is labeled with the QM code in each cycle.

```python
CLUSTER_SELECTION = "DOPT_LOCAL"   # NONE | MC | RANDOM | DOPT | DOPT_LOCAL | QBC
FRAME_SELECTION   = "STRIDE"       # STRIDE | DOPT
```

## Running

1. Edit the paths, account, queues and modules in `config.py` (`DRIVER_DIR`, `WORKING_DIR`,
   `CHIMES_SRCDIR`, `HPC_*`, `VASP_*`, `DOPT_MAXVOL_PYTHON`).
2. Set the two keywords.
3. From this directory, on a login node (keep it alive with `tmux` or `screen`):

   ```
   python3 <DRIVER_DIR>/src/main.py 0 1 2 3
   ```

   The driver resumes from `restart.dat` if it is interrupted.

## Methods

| `CLUSTER_SELECTION` | `FRAME_SELECTION` | What is labeled each cycle | Ends by itself |
|---|---|---|---|
| `"MC"` | `"STRIDE"` | `MEM_NSEL` clusters from MC flattening of the ChIMES energy histogram, evenly spaced frames | no |
| `"RANDOM"` | `"STRIDE"` | `MEM_NSEL` random clusters, evenly spaced frames (baseline) | no |
| `"NONE"` | `"STRIDE"` | evenly spaced frames only (baseline without clusters) | no |
| `"DOPT"` | `"STRIDE"` | clusters with global D-optimal grade in `[DOPT_GAMMA_MIN, DOPT_GAMMA_MAX]`, evenly spaced frames | yes |
| `"DOPT"` | `"DOPT"` | as above, but the `DOPT_NFRAMES` frames with the largest grade | yes |
| `"NONE"` | `"DOPT"` | the `DOPT_NFRAMES` frames with the largest grade, no clusters | yes |
| `"DOPT_LOCAL"` | `"STRIDE"` | clusters graded against the MaxVol basis of their own descriptor-space group | yes |
| `"QBC"` | `"STRIDE"` | clusters whose committee force disagreement is at least `QBC_THRESH` times the training force RMSE | yes |

A method that ends by itself stops when a cycle selects nothing. With `DOPT_STOP_MIN_MD_FRAC = 0.9` the
stop is accepted only if the MD of that cycle ran at least 90 % of its steps.

## Output of the selection step (in each `ALC-N` directory)

| File | Written by | Content |
|---|---|---|
| `all.xyzlist.dat` | all cluster methods | candidate clusters |
| `all.selection.dat` | all cluster methods | indices of the selected candidates |
| `dopt_cluster_gamma.txt` | DOPT, DOPT_LOCAL | grade of every candidate (local grade for DOPT_LOCAL) |
| `dopt_cluster_gamma_global.txt` | DOPT_LOCAL | global grade of every candidate, for comparison |
| `dopt_atom_groups.txt` | DOPT_LOCAL | group of every candidate atom |
| `DOPT_MAXVOL/dopt_maxvol.log` | DOPT, DOPT_LOCAL | rank and condition numbers, group sizes |
| `DOPT_MAXVOL/local_bases.npz` | DOPT_LOCAL | grouping and the inverse of every group's basis |

## Requirements

- `DOPT`, `DOPT_LOCAL` and `QBC` submit a descriptor job (`DOPT_DESC_*`) and a Python job
  (`DOPT_MAXVOL_*`) to the scheduler.
- `DOPT_MAXVOL_PYTHON` needs numpy and scipy, and scikit-learn for `DOPT_LOCAL`. `maxvolpy` is optional.
- Configs written with the older switches (`DO_CLUSTER`, `DO_DOPT`) still work; see the `-dopt` example.

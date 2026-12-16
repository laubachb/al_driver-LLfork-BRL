# Active learning with a choice of selection method
# Based on: cluster_based_active_learning_single_statepoint-VASP-dopt (same ALL_BASE_FILES, linked)
#
# Two keywords choose what is sent to the QM code each cycle:
#   CLUSTER_SELECTION  how molecular clusters are chosen: NONE, MC, RANDOM, DOPT, DOPT_LOCAL or QBC
#   FRAME_SELECTION    how bulk MD frames are chosen:     STRIDE or DOPT
# To switch method, change the two keywords in the "Selection method" section below. The options of the
# other methods can stay in the file; they are only read by the method that uses them.
# See README.md in this directory for the list of methods and what each one writes.

################################
##### General options
################################

ATOM_TYPES = ['O', 'H']
NO_CASES = 1

DRIVER_DIR     = "/p/lustre3/lindsey11/al_driver-myLLfork/"
WORKING_DIR    = "/p/lustre3/lindsey11/al_driver-myLLfork/examples/cluster_based_active_learning_single_statepoint-VASP-selection_methods/"
CHIMES_SRCDIR  = "/p/lustre3/lindsey11/test_chimes_lsq-for-LL_to_ext_PR/chimes_lsq-LLfork/src/"

################################
##### General HPC options
################################

HPC_ACCOUNT = "iap"
HPC_PYTHON  = "/usr/tce/bin/python3"
HPC_SYSTEM  = "slurm"
HPC_PPN     = 56 # Ruby has 56

HPC_EMAIL   = False

################################
##### ChIMES LSQ
################################

ALC0_FILES    = WORKING_DIR + "ALL_BASE_FILES/ALC-0_BASEFILES/"
CHIMES_LSQ    = CHIMES_SRCDIR + "../build/chimes_lsq"
CHIMES_SOLVER = CHIMES_SRCDIR + "../build/chimes_lsq.py"
CHIMES_POSTPRC= CHIMES_SRCDIR + "../build/post_proc_chimes_lsq.py"

# Generic weight settings

WEIGHTS_FORCE = [ ["A"], [[1.0  ]] ]
WEIGHTS_FGAS  = [ ["A"], [[1.0  ]] ]
WEIGHTS_ENER  = [ ["A"], [[0.3  ]] ]
WEIGHTS_EGAS  = [ ["A"], [[1.0  ]] ]
WEIGHTS_STRES = [ ["A"], [[100.0]] ]

REGRESS_ALG = "dlasso"
REGRESS_VAR = "1.0E-5"
REGRESS_NRM = True

# Stress tensor settings

STRS_STYLE = "ALL"  # Options: "DIAG" or "ALL"

# chimes_lsq build job — also reused by gen_subset_dopt for the descriptor job

CHIMES_BUILD_NODES = 1
CHIMES_BUILD_QUEUE = "pdebug"
CHIMES_BUILD_TIME  = "01:00:00"

CHIMES_SOLVE_NODES = 2
CHIMES_SOLVE_QUEUE = "pdebug"
CHIMES_SOLVE_TIME  = "01:00:00"

################################
##### Selection method
################################

CLUSTER_SELECTION = "DOPT_LOCAL"   # NONE | MC | RANDOM | DOPT | DOPT_LOCAL | QBC
FRAME_SELECTION   = "STRIDE"       # STRIDE | DOPT

# Cluster extraction (all methods except CLUSTER_SELECTION = "NONE")
MAX_CLUATM = 10
TIGHT_CRIT = WORKING_DIR + "ALL_BASE_FILES/tight_bond_crit.dat"
LOOSE_CRIT = WORKING_DIR + "ALL_BASE_FILES/loose_bond_crit.dat"
CLU_CODE   = DRIVER_DIR + "utilities/new_ts_clu.cpp"

# --- MC and RANDOM: a fixed number of clusters per cycle
MEM_BINS = 40
MEM_CYCL = MEM_BINS / 10   # MC sweeps (RANDOM sets this to 0)
MEM_NSEL = 40              # clusters selected per cycle
MEM_ECUT = 4000.0

# --- DOPT and DOPT_LOCAL: every cluster with a grade in [DOPT_GAMMA_MIN, DOPT_GAMMA_MAX]
DOPT_GAMMA_MIN = 3.0
DOPT_GAMMA_MAX = 10.0
DOPT_GAMMA_ABS = False     # True: grade with max |a.A^-1| (standard extrapolation grade)
DO_COMPONENT   = True      # grade fx, fy, fz rows separately
DOPT_RCOND     = 1.0e-12

# --- DOPT_LOCAL: one MaxVol basis per descriptor-space group of training atoms
DOPT_LOCAL_K    = 6        # number of groups (groups too small for a full-rank basis are merged)
DOPT_LOCAL_PCA  = 20       # principal components used for the grouping
DOPT_LOCAL_SEED = 42

# --- QBC: clusters whose committee force disagreement is >= QBC_THRESH x training force RMSE
QBC_K      = 8
QBC_THRESH = 1.0
QBC_RIDGE  = 1.0e-6

# --- FRAME_SELECTION = "DOPT": bulk frames with the largest grade
DOPT_NFRAMES = 20

# --- Stop rule (DOPT, DOPT_LOCAL, QBC, and NONE with FRAME_SELECTION = "DOPT")
DOPT_STOP_ON_EMPTY    = True   # an empty selection ends active learning
DOPT_STOP_MIN_MD_FRAC = 0.9    # ... but only if the MD ran at least 90 % of its steps

# Descriptor chimes_lsq Slurm job (MPI via ibrun/srun; can be smaller than BUILD_AMAT).
# Defaults (if unset) mirror CHIMES_BUILD_* / HPC_PPN / CHIMES_LSQ_MODULES.
DOPT_DESC_NODES   = 1
DOPT_DESC_PPN     = HPC_PPN
DOPT_DESC_TIME    = "01:00:00"
DOPT_DESC_QUEUE   = "pdebug"
DOPT_DESC_MODULES = ""   # falls back to CHIMES_LSQ_MODULES if unset

# Maxvol Slurm job (runs in parallel with the descriptor chimes_lsq job).
# Defaults (if unset) mirror CHIMES_BUILD_* / HPC_PPN / CHIMES_LSQ_MODULES.
# Override these when the head/login node cannot hold A_atomic in memory.
DOPT_MAXVOL_NODES   = 1
DOPT_MAXVOL_PPN     = 1      # serial Python; maxvolpy is not MPI
DOPT_MAXVOL_TIME    = "01:00:00"
DOPT_MAXVOL_QUEUE   = "pdebug"
DOPT_MAXVOL_MODULES = ""   # optional module load; prefer DOPT_MAXVOL_PYTHON for conda
# DOPT_MAXVOL_MEM   = "128"  # GB; only applied on UM-ARC via helpers.create_and_launch_job

# Python used ONLY by the maxvol / committee compute job. Needs numpy and scipy; scikit-learn for
# DOPT_LOCAL. maxvolpy is optional (src/maxvol_local.py is used when it is missing).
# Keep this separate from HPC_PYTHON so the rest of ALD can use a different env.
# Example (Pmini conda env):
#   DOPT_MAXVOL_PYTHON = "/path-to/CondaEnv/miniconda/envs/Pmini/bin/python"
DOPT_MAXVOL_PYTHON = HPC_PYTHON

################################
##### Molecular Dynamics
################################

MD_STYLE = "CHIMES"
CHIMES_MD_MPI = CHIMES_SRCDIR + "../build/chimes_md"
CHIMES_MD_SER = CHIMES_SRCDIR + "../build/chimes_md-serial"

MOLANAL  = CHIMES_SRCDIR + "../contrib/molanal/src/"
MOLANAL_SPECIES = ["H2O", "H3O", "OH"]

MD_NODES = [1] * NO_CASES
MD_QUEUE = ['pdebug'] * NO_CASES
MD_TIME  = ['00:05:00'] * NO_CASES

################################
##### QM-Specific variables (Single point calculations)
################################

QM_FILES = WORKING_DIR + "ALL_BASE_FILES/QM_BASEFILES"

VASP_EXE     = "/p/lustre3/lindsey11/vasp_std.5.4.4"
VASP_TIME    = "01:00:00"
VASP_NODES   = 1
VASP_PPN     = 56
VASP_QUEUE   = "pdebug"
VASP_MODULES = "intel-classic/19.1.2 mvapich2/2.3.6 mkl"

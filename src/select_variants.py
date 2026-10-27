"""Selection variants for the method study (branch blaubach/study-variants).

dopt_select_frames   bulk MD frames for DFT chosen by extrapolation grade gamma instead of evenly in time
gen_subset_qbc       cluster selection by bootstrap-committee force disagreement instead of gamma

Both reuse the chimes_lsq descriptor job and the maxvol / committee compute-node jobs of gen_subset_dopt
(nothing heavy runs on the login node). File conventions follow gen_subset_dopt so the analysis tooling
(dopt_al_analysis) can read the results: all.xyzlist.dat / all.selection.dat (0-based), per-candidate score
files, and a diagnostic pdf.
"""
from __future__ import annotations

import gc
import os

import numpy as np

import gen_selections
import helpers

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:  # plots are optional
    plt = None


# ---------------------------------------------------------------- shared pieces

def _frames_of_xyz(path):
    """Split a multi-frame xyz (comment line = 'Lx Ly Lz') into [(natoms, [lines])]."""
    frames = []
    with open(path) as f:
        lines = f.readlines()
    i = 0
    while i < len(lines):
        if not lines[i].strip():
            i += 1
            continue
        n = int(lines[i].split()[0])
        frames.append((n, lines[i:i + n + 2]))
        i += n + 2
    return frames


def _write_frames(path, frames):
    with open(path, "w") as f:
        for _, lines in frames:
            f.writelines(lines)


def _descriptor_job(work_dir, items, fm_setup, args, tag="cand"):
    """Prepare WORK_DIR with xyzf copies of `items` [(natoms, xyz_path)] and launch the chimes_lsq
    descriptor job (same layout as gen_subset_dopt). Returns the job id."""
    helpers.run_bash_cmnd("rm -rf " + work_dir)
    helpers.run_bash_cmnd("mkdir  " + work_dir)
    curr_dir = helpers.run_bash_cmnd("pwd").rstrip()
    traj_list_lines = [str(len(items)) + "\n"]
    for idx, (n_atoms, src_xyz) in enumerate(items):
        dst = os.path.join(work_dir, "{}_{:05d}.xyzf".format(tag, idx))
        src = src_xyz if os.path.isabs(src_xyz) else os.path.join(curr_dir, src_xyz)
        gen_selections._cluster_xyz_to_xyzf(src, dst)
        traj_list_lines.append("1  {}_{:05d}.xyzf  0\n".format(tag, idx))
    with open(os.path.join(work_dir, "candidate_traj_list.dat"), "w") as f:
        f.writelines(traj_list_lines)
    gen_selections._modify_fm_setup_for_descriptors(fm_setup, os.path.join(work_dir, "fm_setup.in"), len(items))

    os.chdir(work_dir)
    cmd = args["job_executable"] + " fm_setup.in | tee fm_setup.log"
    nproc = int(args["job_nodes"]) * int(args["job_ppn"])
    cmd = "-n " + str(nproc) + " " + cmd
    if args["job_system"] == "TACC":
        cmd = "ibrun " + cmd
    elif args["job_system"] in ("slurm", "UM-ARC"):
        cmd = "srun " + cmd
    else:
        cmd = "mpirun " + cmd
    job_id = helpers.create_and_launch_job(
        job_name=args["job_name"], job_nodes=str(args["job_nodes"]), job_ppn=str(args["job_ppn"]),
        job_walltime=str(args["job_walltime"]), job_queue=args["job_queue"], job_account=args["job_account"],
        job_system=args["job_system"], job_email=args["job_email"], job_executable=cmd,
        job_modules=args["job_modules"], job_file="run_desc.cmd")
    os.chdir(curr_dir)
    return job_id


def _python_job(work_dir, script, script_args, args, job_file, log_name):
    """Launch `python script args | tee log` as a serial compute-node job (maxvol / committee)."""
    helpers.run_bash_cmnd("rm -rf " + work_dir)
    helpers.run_bash_cmnd("mkdir  " + work_dir)
    curr_dir = helpers.run_bash_cmnd("pwd").rstrip()
    cmd = " ".join([args["py_python"], script] + script_args + ["|", "tee", log_name])
    os.chdir(work_dir)
    kw = dict(job_name=args["py_job_name"], job_nodes=str(args["py_nodes"]), job_ppn=str(args["py_ppn"]),
              job_walltime=str(args["py_walltime"]), job_queue=args["py_queue"], job_account=args["job_account"],
              job_system=args["job_system"], job_email=args["job_email"], job_executable=cmd,
              job_modules=args["py_modules"], job_file=job_file)
    if args.get("py_mem"):
        kw["job_mem"] = str(args["py_mem"])
    job_id = helpers.create_and_launch_job(**kw)
    os.chdir(curr_dir)
    return job_id


def _default_args(kwargs):
    d = {
        "fm_setup": "GEN_FF/fm_setup.in", "job_name": "desc", "job_nodes": "1", "job_ppn": "36",
        "job_walltime": "01:00:00", "job_queue": "pdebug", "job_account": "", "job_system": "slurm",
        "job_email": False, "job_modules": "", "job_executable": "", "driver_dir": "",
        "py_python": "python3", "py_job_name": "pyjob", "py_nodes": "1", "py_ppn": "1", "py_walltime": "01:00:00",
        "py_queue": "pdebug", "py_modules": "", "py_mem": "",
    }
    d.update(kwargs)
    if not d["driver_dir"]:
        d["driver_dir"] = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return d


def _ref_amat():
    for p in ("GEN_FF/A_comb.txt", "GEN_FF/A.txt"):
        if os.path.exists(p):
            return p
    print("ERROR (select_variants): no GEN_FF/A_comb.txt or GEN_FF/A.txt")
    exit(1)


def _traj_list():
    p = os.path.join("GEN_FF", "traj_list.dat")
    return p if os.path.exists(p) else ""


def _row_scores_stream(amat_path, items, score_row, reduce_atoms):
    """Stream a descriptor A.txt; per item, per atom score = max over its 3 force rows of score_row(row);
    item score = reduce_atoms(list of atom scores). Returns (scores, n_atoms_seen)."""
    out, seen = [], 0
    with open(amat_path) as f:
        for n_atoms, _ in items:
            atom_scores = []
            for _ in range(n_atoms):
                rows = [gen_selections._parse_a_line(f.readline()) for _ in range(3)]
                atom_scores.append(max(float(score_row(r)) for r in rows))
            out.append(float(reduce_atoms(atom_scores)))
            seen += n_atoms
    return np.array(out), seen


def _hist_pdf(scores, lo, hi, xlabel, fname, title):
    if plt is None or len(scores) == 0:
        return
    plt.figure(figsize=(8, 5))
    pos = scores[scores > 0]
    bins = np.logspace(np.log10(max(pos.min(), 1e-3)), np.log10(max(pos.max(), 1e-2) * 1.1), 50) if len(pos) else 20
    plt.hist(scores, bins=bins, alpha=0.75, color="steelblue")
    plt.axvline(lo, color="green", ls="--", label="min = {}".format(lo))
    if hi is not None and np.isfinite(hi) and hi < 1e9:
        plt.axvline(hi, color="red", ls="--", label="max = {}".format(hi))
    plt.xscale("log"); plt.xlabel(xlabel); plt.ylabel("count"); plt.title(title); plt.legend(); plt.grid(True)
    plt.savefig(fname); plt.close()


# ---------------------------------------------------------------- gamma-selected bulk frames

def dopt_select_frames(**kwargs):
    """Replace CASE-*/traj_20F.xyz (evenly spaced bulk frames) by the `nsel` frames of traj_250F.xyz with the
    largest extrapolation grade gamma (frame gamma = max over atoms; atom gamma as in gen_subset_dopt).

    Needs inverse_A_subset.npy for the current fit; if it is not in the ALC dir (no DOPT cluster selection this
    cycle, e.g. DO_CLUSTER=False) the maxvol job is run here. Returns the number of frames with
    gamma >= gamma_min (0 => nothing in the pool is uncertain; caller may stop AL when frames_only).

    Writes dopt_frame_gamma.txt (all pool frames), dopt_frame_selection.dat (0-based picks), dopt_frame_gamma.pdf,
    and keeps the original file as traj_20F.evenly_spaced.xyz.
    """
    args = _default_args(kwargs)
    case = args.get("case_dir", "CASE-0_INDEP_0")
    pool = os.path.join(case, args.get("pool_file", "traj_250F.xyz"))
    target = os.path.join(case, "traj_20F.xyz")
    nsel = int(args.get("nsel", 20))
    gamma_min = float(args.get("gamma_min", 3.0))
    threshold_only = bool(args.get("threshold_only", False))
    component = bool(args.get("component", True))
    rcond = float(args.get("rcond", 1e-12))

    if os.path.exists("dopt_frame_selection.dat"):
        print("dopt_select_frames: dopt_frame_selection.dat exists, frames already selected this cycle.")
        return int(np.loadtxt("dopt_frame_selection.dat", ndmin=1).size)
    if not os.path.isfile(pool):
        print("dopt_select_frames: no {} (ALC-0?) - nothing to do".format(pool))
        return -1

    frames = _frames_of_xyz(pool)
    print("dopt_select_frames: {} pool frames in {}".format(len(frames), pool))
    pool_dir = "DOPT_FRAMES"
    helpers.run_bash_cmnd("rm -rf " + pool_dir)
    helpers.run_bash_cmnd("mkdir " + pool_dir)
    items = []
    for i, (n, lines) in enumerate(frames):
        p = os.path.join(pool_dir, "frame_{:05d}.xyz".format(i))
        with open(p, "w") as f:
            f.writelines(lines)
        items.append((n, p))

    curr_dir = helpers.run_bash_cmnd("pwd").rstrip()
    jobs = []
    desc_args = dict(args, job_name="dopt_fdesc")
    jobs.append(_descriptor_job("DOPT_FRAME_DESC", items, args["fm_setup"], desc_args, tag="frame"))

    inv_path = "inverse_A_subset.npy"
    if not os.path.exists(inv_path):
        script = os.path.join(args["driver_dir"], "src", "run_dopt_maxvol.py")
        sargs = ["--amat", os.path.join(curr_dir, _ref_amat()), "--outdir", os.path.join(curr_dir, "DOPT_MAXVOL"),
                 "--rcond", str(rcond), "--fm-setup", os.path.join(curr_dir, args["fm_setup"])]
        if _traj_list():
            sargs += ["--traj-list", os.path.join(curr_dir, _traj_list())]
        if component:
            sargs.append("--component")
        jobs.append(_python_job("DOPT_MAXVOL", script, sargs, dict(args, py_job_name="dopt_maxvol"),
                                "run_dopt_maxvol.cmd", "dopt_maxvol_job.log"))
        inv_path = os.path.join("DOPT_MAXVOL", "inverse_A_subset.npy")

    helpers.wait_for_jobs(jobs, job_system=args["job_system"], verbose=True, job_name="dopt_frames")
    amat = os.path.join("DOPT_FRAME_DESC", "A.txt")
    if not os.path.exists(amat) or not os.path.exists(inv_path):
        print("ERROR (dopt_select_frames): missing {} or {}".format(amat, inv_path))
        exit(1)
    if inv_path != "inverse_A_subset.npy":
        helpers.run_bash_cmnd("cp " + inv_path + " inverse_A_subset.npy")
    inv = np.load(inv_path)

    def score_row(r):
        return np.max(r @ inv)  # same convention as _compute_cluster_gamma_from_amat
    if not component:
        # non-component inverse expects hstacked fx,fy,fz rows
        def gamma_item(n_atoms, f):
            g = []
            for _ in range(n_atoms):
                row = np.concatenate([gen_selections._parse_a_line(f.readline()) for _ in range(3)])
                g.append(float(np.max(row @ inv)))
            return max(g)
        scores = []
        with open(amat) as f:
            for n, _ in items:
                scores.append(gamma_item(n, f))
        scores = np.array(scores)
    else:
        scores, _ = _row_scores_stream(amat, items, score_row, max)
    del inv
    gc.collect()

    np.savetxt("dopt_frame_gamma.txt", scores)
    order = np.argsort(-scores)
    picks = [i for i in order[:nsel] if (not threshold_only or scores[i] >= gamma_min)]
    n_above = int(np.sum(scores >= gamma_min))
    print("dopt_select_frames: frame gamma median {:.3f} max {:.3f}; {} frames >= {}; picking {}".format(
        float(np.median(scores)), float(scores.max()), n_above, gamma_min, len(picks)))
    np.savetxt("dopt_frame_selection.dat", np.array(sorted(picks), dtype=int), fmt="%d")
    _hist_pdf(scores, gamma_min, None, "frame gamma (max over atoms)", "dopt_frame_gamma.pdf",
              "gamma of bulk MD frames in the labeling pool")
    if os.path.exists(target) and not os.path.exists(target.replace(".xyz", ".evenly_spaced.xyz")):
        helpers.run_bash_cmnd("mv " + target + " " + target.replace(".xyz", ".evenly_spaced.xyz"))
    _write_frames(target, [frames[i] for i in sorted(picks)])
    print("dopt_select_frames: wrote {} with {} frames".format(target, len(picks)))
    helpers.run_bash_cmnd("rm -rf " + pool_dir)
    return n_above


# ---------------------------------------------------------------- committee (QBC) cluster selection

def gen_subset_qbc(**kwargs):
    """Query-by-committee cluster selection.

    A committee of `nboot` force fields is fit on block-bootstrap resamples of the current training set
    (run_qbc_committee.py, compute node, weighted ridge least squares in the same basis). Each candidate
    cluster is scored by the committee's force disagreement, normalised by the committee's disagreement on
    the training rows: q = max_atoms max_xyz std_committee(F) / rms_train std_committee(F).
    Clusters with q >= qbc_min are selected (no upper cap). Returns the number selected (0 => converged).

    Outputs (ALC dir): all.xyzlist.dat, all.selection.dat (0-based), qbc_cluster_score.txt, qbc_score_dist.pdf,
    QBC/committee_x.npy, QBC/qbc_scale.txt.
    """
    args = _default_args(kwargs)
    qbc_min = float(args.get("qbc_min", 3.0))
    nboot = int(args.get("nboot", 8))
    ridge = float(args.get("ridge", 1e-6))
    seed = int(args.get("seed", 0))

    tight = gen_selections._read_xyzlist(args.get("xyzlist", "xyzlist.dat"))
    ts = gen_selections._read_xyzlist(args.get("ts_xyzlist", "ts_xyzlist.dat"))
    cands = tight + ts
    if not cands:
        print("ERROR (gen_subset_qbc): no candidate clusters")
        exit(1)
    print("gen_subset_qbc: {} tight + {} ts = {} candidates; nboot={} qbc_min={}".format(
        len(tight), len(ts), len(cands), nboot, qbc_min))
    helpers.cat_specific("all.xyzlist.dat", [f for f in (args.get("xyzlist", "xyzlist.dat"),
                                                          args.get("ts_xyzlist", "ts_xyzlist.dat"))
                                             if os.path.exists(f) and os.path.getsize(f) > 0])
    curr_dir = helpers.run_bash_cmnd("pwd").rstrip()
    jobs = [_descriptor_job("DOPT_DESCRIPTORS", cands, args["fm_setup"], dict(args, job_name="qbc_desc"))]
    script = os.path.join(args["driver_dir"], "src", "run_qbc_committee.py")
    sargs = ["--amat", os.path.join(curr_dir, _ref_amat()), "--b", os.path.join(curr_dir, "GEN_FF",
             "b_comb.txt" if os.path.exists("GEN_FF/b_comb.txt") else "b.txt"),
             "--weights", os.path.join(curr_dir, "GEN_FF", "weights_comb.dat" if os.path.exists("GEN_FF/weights_comb.dat") else "weights.dat"),
             "--labels", os.path.join(curr_dir, "GEN_FF", "b-labeled_comb.txt" if os.path.exists("GEN_FF/b-labeled_comb.txt") else "b-labeled.txt"),
             "--natoms", os.path.join(curr_dir, "GEN_FF", "natoms_comb.txt" if os.path.exists("GEN_FF/natoms_comb.txt") else "natoms.txt"),
             "--outdir", os.path.join(curr_dir, "QBC"), "--nboot", str(nboot), "--ridge", str(ridge), "--seed", str(seed)]
    jobs.append(_python_job("QBC", script, sargs, dict(args, py_job_name="qbc_committee"), "run_qbc.cmd", "qbc_job.log"))
    helpers.wait_for_jobs(jobs, job_system=args["job_system"], verbose=True, job_name="qbc_desc+committee")

    amat = os.path.join("DOPT_DESCRIPTORS", "A.txt")
    cx = os.path.join("QBC", "committee_x.npy")
    if not os.path.exists(amat) or not os.path.exists(cx):
        print("ERROR (gen_subset_qbc): missing {} or {}".format(amat, cx))
        exit(1)
    X = np.load(cx)                     # (nboot, nfeat_force)  force-column coefficients
    scale = float(np.loadtxt(os.path.join("QBC", "qbc_scale.txt")))
    keep = np.loadtxt(os.path.join("QBC", "kept_columns.txt"), dtype=int, ndmin=1)
    nfeat_cand = gen_selections._read_amat_nfeat(amat)

    def score_row(r):
        rr = r[keep] if len(keep) != nfeat_cand else r
        return np.std(X @ rr) / scale
    scores, seen = _row_scores_stream(amat, cands, score_row, max)
    if seen != sum(n for n, _ in cands):
        print("WARNING (gen_subset_qbc): atom count mismatch {} vs {}".format(seen, sum(n for n, _ in cands)))
    np.savetxt("qbc_cluster_score.txt", scores)
    sel = np.where(scores >= qbc_min)[0]
    print("gen_subset_qbc: {} / {} clusters selected (q >= {}); median q {:.3f}, max {:.3f}".format(
        len(sel), len(cands), qbc_min, float(np.median(scores)), float(scores.max())))
    np.savetxt("all.selection.dat", sel.astype(int), fmt="%5d")
    _hist_pdf(scores, qbc_min, None, "committee disagreement q (normalised)", "qbc_score_dist.pdf",
              "QBC cluster selection")
    return int(len(sel))

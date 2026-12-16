"""Selection variants for the DOPT-vs-cluster-AL study (branch blaubach/study-variants).

  select_frames_dopt  pick the bulk MD frames that go to DFT by extrapolation grade (max atom gamma against
                      the current D-optimal subset) instead of the driver's even stride through the run
  gen_subset_qbc      pick clusters by bootstrap-committee force disagreement (query by committee) instead
                      of gamma; same stop rule (nothing above threshold -> converged)

Both reuse the chimes_lsq descriptor-job machinery of gen_selections.gen_subset_dopt, so a candidate
(cluster or frame) is scored from exactly the design-matrix rows the fit would see.
"""
from __future__ import print_function

import gc
import os

import numpy as np

import gen_selections as gs
import helpers

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except Exception:  # plotting is optional
    plt = None


# ---------------------------------------------------------------- shared helpers

def md_completed_fraction(md_dir, md_input=None):
    """Fraction of the requested MD steps that were actually run (ChIMES md_statistics.out vs N_MDSTP).

    Used to guard the D-opt / QBC stop rule: an MD that crashed early gives a tiny, unrepresentative
    candidate pool, and "no candidate above the threshold" then says nothing about convergence.
    Returns 1.0 when the information is not available (non-ChIMES MD), so the guard is inert there.
    """
    try:
        if md_input is None:
            md_input = [f for f in sorted(os.listdir(md_dir)) if f.endswith("run_md.in")][0]
        lines = open(os.path.join(md_dir, md_input)).read().split("\n")
        nreq  = [int(lines[i + 1].split()[0]) for i, l in enumerate(lines) if "N_MDSTP" in l][0]
        ndone = 0
        with open(os.path.join(md_dir, "md_statistics.out")) as f:
            for l in f:
                t = l.split()
                if t and t[0].isdigit():
                    ndone = int(t[0])
        return min(1.0, ndone / float(nreq))
    except Exception as e:
        print("md_completed_fraction: could not determine MD progress in", md_dir, "(", e, ") - assuming complete")
        return 1.0


def stop_allowed(n_cases, min_frac):
    """True if every case's MD ran at least min_frac of its requested steps (see md_completed_fraction)."""
    fracs = [md_completed_fraction("CASE-" + str(c) + "_INDEP_0") for c in range(n_cases)]
    ok = min(fracs) >= min_frac
    print("stop-rule guard: MD completed fractions =", ["%.3f" % f for f in fracs],
          "; required >=", min_frac, "->", "stop allowed" if ok else "stop NOT allowed, cycle continues")
    return ok


def _read_xyz_frames(path):
    """Multi-frame xyz with 'Lx Ly Lz' comment lines -> list of (natoms, [lines of that frame])."""
    frames = []
    with open(path) as f:
        lines = f.readlines()
    i = 0
    while i < len(lines):
        if not lines[i].strip():
            i += 1
            continue
        nat = int(lines[i].split()[0])
        frames.append((nat, lines[i:i + nat + 2]))
        i += nat + 2
    return frames


def _write_candidates(items, workdir, wrap):
    """items: list of (natoms, lines) -> workdir/candidate_NNNNN.xyzf + candidate_traj_list.dat.
    wrap=True keeps WRAPTRJ true in fm_setup (bulk frames); clusters use False."""
    helpers.run_bash_cmnd("rm -rf " + workdir)
    helpers.run_bash_cmnd("mkdir  " + workdir)
    traj_list = [str(len(items)) + "\n"]
    for idx, (nat, lines) in enumerate(items):
        tag = "{:05d}".format(idx)
        tmp = os.path.join(workdir, "tmp_{}.xyz".format(tag))
        with open(tmp, "w") as f:
            f.writelines(lines)
        gs._cluster_xyz_to_xyzf(tmp, os.path.join(workdir, "candidate_{}.xyzf".format(tag)))
        os.remove(tmp)
        traj_list.append("1  candidate_{}.xyzf  0\n".format(tag))
    with open(os.path.join(workdir, "candidate_traj_list.dat"), "w") as f:
        f.writelines(traj_list)


def _write_fm_setup(src, dst, nframes, wrap):
    gs._modify_fm_setup_for_descriptors(src, dst, nframes)
    if wrap:
        with open(dst) as f:
            lines = f.readlines()
        out, flag = [], False
        for ln in lines:
            if flag:
                out.append("\ttrue\n"); flag = False
            else:
                out.append(ln)
                if "WRAPTRJ" in ln:
                    flag = True
        with open(dst, "w") as f:
            f.writelines(out)


def _launch_descriptor_job(workdir, a):
    """Submit the chimes_lsq descriptor job in workdir (same launch pattern as gen_subset_dopt)."""
    curr = helpers.run_bash_cmnd("pwd").rstrip()
    os.chdir(workdir)
    cmd = a["job_executable"] + " fm_setup.in | tee fm_setup.log"
    nproc = int(a["job_nodes"]) * int(a["job_ppn"])
    cmd = "-n " + str(nproc) + " " + cmd
    if a["job_system"] == "TACC":
        cmd = "ibrun " + cmd
    elif a["job_system"] in ("slurm", "UM-ARC"):
        cmd = "srun " + cmd
    else:
        cmd = "mpirun " + cmd
    jid = helpers.create_and_launch_job(
        job_name=a["job_name"], job_nodes=str(a["job_nodes"]), job_ppn=str(a["job_ppn"]),
        job_walltime=str(a["job_walltime"]), job_queue=a["job_queue"], job_account=a["job_account"],
        job_system=a["job_system"], job_email=a["job_email"], job_executable=cmd,
        job_modules=a["job_modules"], job_file="run_desc.cmd")
    os.chdir(curr)
    return jid


def _launch_python_job(workdir, script_cmd, a, job_file):
    curr = helpers.run_bash_cmnd("pwd").rstrip()
    os.chdir(workdir)
    jid = helpers.create_and_launch_job(
        job_name=a["job_name"], job_nodes=str(a["job_nodes"]), job_ppn=str(a["job_ppn"]),
        job_walltime=str(a["job_walltime"]), job_queue=a["job_queue"], job_account=a["job_account"],
        job_system=a["job_system"], job_email=a["job_email"], job_executable=script_cmd,
        job_modules=a["job_modules"], job_file=job_file)
    os.chdir(curr)
    return jid


def _stream_atom_scores(amat_path, natoms_list, score_rows):
    """Stream A.txt item by item (3 rows per atom). score_rows(fx, fy, fz) -> atom score.
    Returns list (per item) of np.array of atom scores."""
    out = []
    with open(amat_path) as f:
        for nat in natoms_list:
            sc = np.empty(nat)
            for k in range(nat):
                fx = gs._parse_a_line(f.readline())
                fy = gs._parse_a_line(f.readline())
                fz = gs._parse_a_line(f.readline())
                sc[k] = score_rows(fx, fy, fz)
            out.append(sc)
    return out


def _gamma_score(inverse, component, use_abs):
    def score(fx, fy, fz):
        if component:
            vals = [row @ inverse for row in (fx, fy, fz)]
        else:
            vals = [np.concatenate((fx, fy, fz)) @ inverse]
        return max(float(np.max(np.abs(v))) if use_abs else float(np.max(v)) for v in vals)
    return score


# ---------------------------------------------------------------- gamma-selected bulk frames

def _launch_maxvol_job(fm_setup, component, rcond, job, driver_dir=""):
    """Run run_dopt_maxvol.py for the current fit (used when no DOPT cluster selection produced the inverse,
    i.e. frames-only D-opt with DO_CLUSTER=False). Returns (job id, path of inverse_A_subset.npy)."""
    curr = helpers.run_bash_cmnd("pwd").rstrip()
    gen_ff = os.path.dirname(fm_setup)
    amat = os.path.join(gen_ff, "A_comb.txt") if os.path.exists(os.path.join(gen_ff, "A_comb.txt")) \
        else os.path.join(gen_ff, "A.txt")
    traj_list = os.path.join(gen_ff, "traj_list.dat")
    driver_dir = driver_dir or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    work = "DOPT_MAXVOL"
    helpers.run_bash_cmnd("rm -rf " + work); helpers.run_bash_cmnd("mkdir " + work)
    parts = [job.get("maxvol_job_python") or job.get("job_python", "python3"),
             os.path.join(driver_dir, "src", "run_dopt_maxvol.py"),
             "--amat", os.path.join(curr, amat), "--outdir", os.path.join(curr, work), "--rcond", str(rcond),
             "--fm-setup", os.path.join(curr, fm_setup)]
    if os.path.exists(traj_list):
        parts += ["--traj-list", os.path.join(curr, traj_list)]
    if component:
        parts.append("--component")
    parts += ["|", "tee", "dopt_maxvol_job.log"]
    mj = dict(job, job_name="dopt_maxvol", job_nodes=job.get("maxvol_job_nodes") or job["job_nodes"],
              job_ppn=job.get("maxvol_job_ppn") or "1", job_walltime=job.get("maxvol_job_walltime") or job["job_walltime"],
              job_queue=job.get("maxvol_job_queue") or job["job_queue"],
              job_modules=job.get("maxvol_job_modules", "") if job.get("maxvol_job_modules", "") != "" else job["job_modules"])
    jid = _launch_python_job(work, " ".join(parts), mj, "run_dopt_maxvol.cmd")
    return jid, os.path.join(work, "inverse_A_subset.npy")


def select_frames_dopt(md_dir, n_frames, inverse_path, fm_setup, component, gamma_abs, job,
                       gamma_min=None, rcond=1.0e-12, driver_dir=""):
    """Replace md_dir/traj_20F.xyz by the n_frames frames of md_dir/traj_250F.xyz with the largest
    extrapolation grade (max atom gamma against inverse_path). The even-stride file is kept as
    traj_20F.even.xyz. Writes dopt_frame_gamma.txt / dopt_frame_selection.dat in md_dir.

    If inverse_path does not exist (frames-only D-opt, DO_CLUSTER=False) the maxvol job is run here.
    Returns (n_chosen, n_above): n_above = frames with max atom gamma >= gamma_min (None -> n_chosen), the
    frames-only convergence signal. Idempotent: an existing dopt_frame_selection.dat is reused."""
    pool = os.path.join(md_dir, "traj_250F.xyz")
    done = os.path.join(md_dir, "dopt_frame_selection.dat")
    if not os.path.isfile(pool):
        # DO_CLUSTER=False: the driver only pared 20 frames; build the 250-frame pool from the full run
        full = os.path.join(md_dir, "traj_bad_r.ge.rin+dp_dftbfrq.xyz")
        if os.path.isfile(full):
            allf = _read_xyz_frames(full)
            skip = max(1, len(allf) // 250)
            with open(pool, "w") as f:
                for _, lines in allf[::skip][:250]:
                    f.writelines(lines)
            print("select_frames_dopt: built {} from {} ({} of {} frames)".format(pool, full, min(250, len(allf[::skip])), len(allf)))
    if os.path.isfile(done):
        chosen = np.loadtxt(done, dtype=int, ndmin=1)
        g = np.loadtxt(os.path.join(md_dir, "dopt_frame_gamma.txt"), ndmin=2)[:, 0]
        n_above = int(np.sum(g >= gamma_min)) if gamma_min is not None else len(chosen)
        print("select_frames_dopt: {} exists ({} frames); skipping".format(done, len(chosen)))
        return len(chosen), n_above
    if not os.path.isfile(pool):
        print("select_frames_dopt: {} missing, keeping even-stride frames".format(pool))
        return 0, -1
    frames = _read_xyz_frames(pool)
    print("select_frames_dopt: {} candidate frames in {}".format(len(frames), pool))
    work = "DOPT_FRAMES"
    _write_candidates(frames, work, wrap=True)
    _write_fm_setup(fm_setup, os.path.join(work, "fm_setup.in"), len(frames), wrap=True)
    jobs = [_launch_descriptor_job(work, dict(job, job_name="dopt_frames"))]
    if not os.path.isfile(inverse_path):
        mv_id, inverse_path = _launch_maxvol_job(fm_setup, component, rcond, job, driver_dir)
        jobs.append(mv_id)
    helpers.wait_for_jobs(jobs, job_system=job["job_system"], verbose=True, job_name="dopt_frames")
    amat = os.path.join(work, "A.txt")
    if not os.path.isfile(amat) or not os.path.isfile(inverse_path):
        print("ERROR (select_frames_dopt): descriptor/maxvol job produced no output; keeping even-stride frames")
        return 0, -1
    inverse = np.load(inverse_path)
    scores = _stream_atom_scores(amat, [n for n, _ in frames], _gamma_score(inverse, component, gamma_abs))
    del inverse
    gc.collect()
    frame_max = np.array([s.max() for s in scores])
    frame_mean = np.array([s.mean() for s in scores])
    order = np.argsort(-frame_max)
    chosen = np.sort(order[:min(n_frames, len(frames))])
    np.savetxt(os.path.join(md_dir, "dopt_frame_gamma.txt"), np.c_[frame_max, frame_mean],
               header="max_atom_gamma mean_atom_gamma (per frame of traj_250F.xyz)")
    np.savetxt(os.path.join(md_dir, "dopt_frame_selection.dat"), chosen, fmt="%d")
    even = os.path.join(md_dir, "traj_20F.xyz")
    if os.path.isfile(even) and not os.path.isfile(even.replace("traj_20F.xyz", "traj_20F.even.xyz")):
        helpers.run_bash_cmnd("cp {} {}".format(even, even.replace("traj_20F.xyz", "traj_20F.even.xyz")))
    with open(even, "w") as f:
        for i in chosen:
            f.writelines(frames[i][1])
    print("select_frames_dopt: wrote {} gamma-selected frames to {} (gamma max {:.3g}, median {:.3g}, "
          "selected min {:.3g})".format(len(chosen), even, frame_max.max(), float(np.median(frame_max)),
                                        frame_max[chosen].min()))
    helpers.run_bash_cmnd("rm -f " + os.path.join(work, "candidate_*.xyzf"))
    n_above = int(np.sum(frame_max >= gamma_min)) if gamma_min is not None else len(chosen)
    if gamma_min is not None:
        print("select_frames_dopt: {} of {} frames have gamma >= {}".format(n_above, len(frames), gamma_min))
    return len(chosen), n_above


# ---------------------------------------------------------------- query by committee

def gen_subset_qbc(**kwargs):
    """Cluster selection by bootstrap-committee force disagreement.

    A committee of K ridge-regularised force-only fits is trained on bootstrap resamples of the current
    training rows (GEN_FF/A_comb.txt) by run_qbc_committee.py on a compute node, in parallel with the
    candidate descriptor job. Candidate atom score = max over force components of
    std_k(a . x_k) / sigma_ref, sigma_ref = force RMSE of the committee-mean model on the training rows;
    cluster score = mean over its atoms (mirrors gen_subset_dopt). Clusters with score >= qbc_thresh are
    selected; zero selections at ALC > 0 means converged (same stop rule as DOPT).
    Returns the number of clusters selected.
    """
    a = {"qbc_k": 8, "qbc_thresh": 1.0, "qbc_ridge": 1.0e-6, "xyzlist": "xyzlist.dat", "ts_xyzlist": "ts_xyzlist.dat",
         "fm_setup": "GEN_FF/fm_setup.in", "driver_dir": "", "job_python": "python3",
         "job_name": "qbc_desc", "job_nodes": "1", "job_ppn": "36", "job_walltime": "01:00:00",
         "job_queue": "pdebug", "job_account": "", "job_system": "slurm", "job_email": False,
         "job_modules": "", "job_executable": "",
         "committee_job_nodes": "", "committee_job_ppn": "", "committee_job_walltime": "", "committee_job_queue": "",
         "committee_job_modules": "", "committee_job_python": ""}
    a.update(kwargs)
    K, THRESH, RIDGE = int(a["qbc_k"]), float(a["qbc_thresh"]), float(a["qbc_ridge"])
    print("gen_subset_qbc: K={}, thresh={}, ridge={}".format(K, THRESH, RIDGE))

    tight = gs._read_xyzlist(a["xyzlist"])
    ts = gs._read_xyzlist(a["ts_xyzlist"])
    clusters = tight + ts
    if not clusters:
        print("ERROR (gen_subset_qbc): no candidate clusters"); exit()
    print("gen_subset_qbc: {} tight + {} ts = {} candidates".format(len(tight), len(ts), len(clusters)))
    helpers.cat_specific("all.xyzlist.dat", [f for f in (a["xyzlist"], a["ts_xyzlist"])
                                             if os.path.exists(f) and os.path.getsize(f) > 0])

    curr = helpers.run_bash_cmnd("pwd").rstrip()
    gen_ff = os.path.dirname(a["fm_setup"])
    amat = os.path.join(gen_ff, "A_comb.txt") if os.path.exists(os.path.join(gen_ff, "A_comb.txt")) \
        else os.path.join(gen_ff, "A.txt")
    labels = os.path.join(gen_ff, "b-labeled_comb.txt")
    bfile = os.path.join(gen_ff, "b_comb.txt")
    wfile = os.path.join(gen_ff, "weights_comb.dat")
    for f in (amat, labels, bfile):
        if not os.path.exists(f):
            print("ERROR (gen_subset_qbc): missing", f); exit()

    # candidate descriptors (clusters: xyz with box comment line, already wrapped)
    work = "DOPT_DESCRIPTORS"
    items = []
    for nat, path in clusters:
        p = path if os.path.isabs(path) else os.path.join(curr, path)
        with open(p) as f:
            items.append((nat, f.readlines()[:nat + 2]))
    _write_candidates(items, work, wrap=False)
    _write_fm_setup(a["fm_setup"], os.path.join(work, "fm_setup.in"), len(clusters), wrap=False)
    desc_id = _launch_descriptor_job(work, a)

    # committee job
    cwork = "QBC_COMMITTEE"
    helpers.run_bash_cmnd("rm -rf " + cwork); helpers.run_bash_cmnd("mkdir " + cwork)
    driver_dir = a["driver_dir"] or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    script = os.path.join(driver_dir, "src", "run_qbc_committee.py")
    py = a["committee_job_python"] or a["job_python"]
    cmd = " ".join([py, script, "--amat", os.path.join(curr, amat), "--labels", os.path.join(curr, labels),
                    "--b", os.path.join(curr, bfile), "--weights", os.path.join(curr, wfile),
                    "--k", str(K), "--ridge", str(RIDGE), "--outdir", os.path.join(curr, cwork),
                    "|", "tee", "qbc_committee_job.log"])
    cj = dict(a, job_name="qbc_committee",
              job_nodes=a["committee_job_nodes"] or a["job_nodes"], job_ppn=a["committee_job_ppn"] or "1",
              job_walltime=a["committee_job_walltime"] or a["job_walltime"],
              job_queue=a["committee_job_queue"] or a["job_queue"],
              job_modules=a["committee_job_modules"] if a["committee_job_modules"] != "" else a["job_modules"])
    com_id = _launch_python_job(cwork, cmd, cj, "run_qbc_committee.cmd")
    helpers.wait_for_jobs([desc_id, com_id], job_system=a["job_system"], verbose=True, job_name="qbc_desc+committee")

    cand_amat = os.path.join(work, "A.txt")
    X = np.load(os.path.join(cwork, "committee.npy"))          # (n_kept, K)
    sigma_ref = float(np.loadtxt(os.path.join(cwork, "sigma_ref.txt")))
    n_feat = gs._read_amat_nfeat(cand_amat)
    if X.shape[0] != n_feat:
        print("ERROR (gen_subset_qbc): committee width {} != candidate width {}".format(X.shape[0], n_feat)); exit()

    def score(fx, fy, fz):
        return max(float(np.std(row @ X)) for row in (fx, fy, fz)) / sigma_ref

    atom_scores = _stream_atom_scores(cand_amat, [n for n, _ in clusters], score)
    cluster_score = np.array([s.mean() for s in atom_scores])
    selected = np.where(cluster_score >= THRESH)[0]
    print("gen_subset_qbc: {} / {} clusters selected (score >= {}; median {:.3f}, max {:.3f}; sigma_ref {:.3f})"
          .format(len(selected), len(clusters), THRESH, float(np.median(cluster_score)), cluster_score.max(), sigma_ref))
    np.savetxt("all.selection.dat", selected.astype(int), fmt="%5d")
    np.savetxt("qbc_cluster_score.txt", cluster_score)
    if plt is not None:
        plt.figure(figsize=(8, 5))
        plt.hist(cluster_score, bins=min(50, len(cluster_score)), alpha=0.7)
        plt.axvline(THRESH, color="green", ls="--", label="threshold {}".format(THRESH))
        plt.xlabel("committee disagreement / training force RMSE (cluster mean of atom max)")
        plt.ylabel("count"); plt.legend(); plt.savefig("qbc_score_dist.pdf"); plt.close()
    helpers.run_bash_cmnd("rm -f " + os.path.join(work, "candidate_*.xyzf"))
    return int(len(selected))

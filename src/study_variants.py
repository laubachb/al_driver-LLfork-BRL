"""Selection-method variants for the DOPT method study (branch blaubach/study-variants).

Two additions to the driver, both config-switched and inert by default:

DOPT_FRAMES (bool, needs DO_DOPT): choose the bulk MD frames that go to DFT by extrapolation grade
    instead of evenly in time. After gen_subset_dopt has produced DOPT_MAXVOL/inverse_A_subset.npy,
    the 250 evenly spaced frames the driver already harvested (CASE-*/traj_250F.xyz) get ChIMES
    descriptors (one chimes_lsq job, same machinery as the candidate clusters), each frame is graded
    by gamma = mean over atoms of max |a . inverse| (the driver's cluster convention), and the
    DOPT_NFRAMES highest-gamma frames replace the evenly spaced ones in CASE-*/traj_20F.xyz (the
    penalty frames the driver appends are kept). Diagnostics: DOPT_FRAMES/frame_gamma.txt.

DO_QBC (bool, instead of DO_DOPT): query-by-committee. A compute-node job (run_qbc_committee.py)
    fits K bootstrap weighted-least-squares models to the current training set (force rows of
    GEN_FF/A_comb.txt) and records the committee disagreement on the training atoms themselves.
    Candidate clusters are scored by the committee's force disagreement (per atom: rms over x,y,z
    of the std over models; per cluster: mean over atoms, like gen_subset_dopt) relative to the
    99th percentile of the same quantity on training atoms. Clusters with
    QBC_MIN <= score/ref_p99 <= QBC_MAX are selected; an empty selection stops the campaign exactly
    like DOPT_STOP_ON_EMPTY. Diagnostics: qbc_cluster_score.txt, qbc_score_dist.pdf,
    QBC_COMMITTEE/committee.json.
"""
from __future__ import print_function

import glob
import json
import os

import numpy as np

import helpers
import gen_selections as gs


# ---------------------------------------------------------------- shared helpers

def _xyz_frames(path):
    """Yield (n_atoms, comment, atom_lines) for each frame of a multi-frame xyz file."""
    with open(path, 'r') as f:
        while True:
            head = f.readline()
            if not head.strip():
                return
            n = int(head.split()[0])
            comment = f.readline()
            atoms = [f.readline() for _ in range(n)]
            yield n, comment, atoms


def _write_xyzf_frame(dst, n, comment, atoms):
    """Write one xyz frame ('Lx Ly Lz' comment) as a zero-force ChIMES xyzf."""
    Lx, Ly, Lz = comment.split()[:3]
    with open(dst, 'w') as f:
        f.write("{}\n".format(n))
        f.write("NON_ORTHO  {} 0.0 0.0  0.0 {} 0.0  0.0 0.0 {}  0.0 0.0 0.0 0.0 0.0 0.0  0.0\n".format(Lx, Ly, Lz))
        for ln in atoms:
            p = ln.split()
            f.write("{} {} {} {}  0.0 0.0 0.0\n".format(p[0], p[1], p[2], p[3]))


def _descriptor_job(workdir, xyzf_files, fm_setup, args):
    """Prepare `workdir` (traj list + descriptor fm_setup) and submit the chimes_lsq descriptor job.
    xyzf_files are already inside workdir. Returns the Slurm job id."""
    with open(os.path.join(workdir, "candidate_traj_list.dat"), 'w') as f:
        f.write("{}\n".format(len(xyzf_files)))
        for x in xyzf_files:
            f.write("1  {}  0\n".format(os.path.basename(x)))
    gs._modify_fm_setup_for_descriptors(fm_setup, os.path.join(workdir, "fm_setup.in"), len(xyzf_files))
    curr = os.getcwd()
    os.chdir(workdir)
    cmd = args["job_executable"] + " fm_setup.in | tee fm_setup.log"
    nproc = int(args["job_nodes"]) * int(args["job_ppn"])
    cmd = "-n " + str(nproc) + " " + cmd
    if args["job_system"] == "TACC":
        cmd = "ibrun " + cmd
    elif args["job_system"] in ("slurm", "UM-ARC"):
        cmd = "srun " + cmd
    else:
        cmd = "mpirun " + cmd
    jid = helpers.create_and_launch_job(
        job_name=args["job_name"], job_nodes=str(args["job_nodes"]), job_ppn=str(args["job_ppn"]),
        job_walltime=str(args["job_walltime"]), job_queue=args["job_queue"], job_account=args["job_account"],
        job_system=args["job_system"], job_email=args["job_email"], job_executable=cmd,
        job_modules=args["job_modules"], job_file="run_desc.cmd")
    os.chdir(curr)
    return jid


def _stream_groups(amat_path, n_atoms_list):
    """Yield (fx, fy, fz) row triplets grouped per structure: for each n_atoms, a list of n_atoms triplets."""
    with open(amat_path, 'r') as f:
        for n in n_atoms_list:
            rows = []
            for _ in range(n):
                rows.append((gs._parse_a_line(f.readline()), gs._parse_a_line(f.readline()),
                             gs._parse_a_line(f.readline())))
            yield rows


def _gamma_of_rows(rows, inverse, component):
    g = []
    for fx, fy, fz in rows:
        if component:
            g.append(max(float(np.max(r @ inverse)) for r in (fx, fy, fz)))
        else:
            g.append(float(np.max(np.concatenate((fx, fy, fz)) @ inverse)))
    return g


# ---------------------------------------------------------------- DOPT_FRAMES

def select_frames_by_gamma(**kwargs):
    """Replace the evenly spaced bulk frames in CASE-*/traj_20F.xyz by the highest-gamma frames of
    CASE-*/traj_250F.xyz. Must run in the ALC directory after gen_subset_dopt (needs
    DOPT_MAXVOL/inverse_A_subset.npy and GEN_FF/fm_setup.in). Returns the number of CASE dirs rewritten."""
    args = {"n_frames": 20, "component": False, "fm_setup": "GEN_FF/fm_setup.in", "job_name": "dopt_frames",
            "job_nodes": "1", "job_ppn": "36", "job_walltime": "01:00:00", "job_queue": "pdebug",
            "job_account": "", "job_system": "slurm", "job_email": True, "job_modules": "", "job_executable": ""}
    args.update(kwargs)
    NSEL = int(args["n_frames"])
    inv_path = os.path.join("DOPT_MAXVOL", "inverse_A_subset.npy")
    if not os.path.isfile(inv_path):
        print("WARNING (select_frames_by_gamma): {} missing; keeping evenly spaced frames.".format(inv_path))
        return 0
    cases = sorted(glob.glob("CASE-*_INDEP_*"))
    cases = [c for c in cases if os.path.isfile(os.path.join(c, "traj_250F.xyz"))]
    if not cases:
        print("WARNING (select_frames_by_gamma): no CASE-*/traj_250F.xyz; nothing to do.")
        return 0

    work = "DOPT_FRAMES"
    helpers.run_bash_cmnd("rm -rf " + work)
    os.makedirs(work)
    frames = []   # (case, index, n, comment, atoms)
    xyzf = []
    for c in cases:
        for i, (n, comment, atoms) in enumerate(_xyz_frames(os.path.join(c, "traj_250F.xyz"))):
            dst = os.path.join(work, "frame_{}_{:05d}.xyzf".format(c, i))
            _write_xyzf_frame(dst, n, comment, atoms)
            frames.append((c, i, n, comment, atoms))
            xyzf.append(dst)
    print("select_frames_by_gamma: grading {} harvested frames from {}".format(len(frames), cases))
    jid = _descriptor_job(work, xyzf, args["fm_setup"], args)
    helpers.wait_for_jobs([jid], job_system=args["job_system"], verbose=True, job_name="dopt_frames_desc")
    amat = os.path.join(work, "A.txt")
    if not os.path.isfile(amat):
        print("ERROR (select_frames_by_gamma): descriptor job produced no {}; keeping evenly spaced frames.".format(amat))
        return 0
    inverse = np.load(inv_path)
    gam = []
    for rows in _stream_groups(amat, [fr[2] for fr in frames]):
        g = _gamma_of_rows(rows, inverse, bool(args["component"]))
        gam.append((float(np.mean(g)), float(np.max(g))))
    gam = np.array(gam)
    with open(os.path.join(work, "frame_gamma.txt"), 'w') as f:
        f.write("# case frame gamma_mean gamma_max\n")
        for (c, i, n, _, _), (gm, gx) in zip(frames, gam):
            f.write("{} {} {:.6g} {:.6g}\n".format(c, i, gm, gx))

    nrew = 0
    for c in cases:
        idx = [k for k, fr in enumerate(frames) if fr[0] == c]
        order = sorted(idx, key=lambda k: -gam[k, 0])[:NSEL]
        order.sort()
        even = os.path.join(c, "traj_20F.xyz")
        # the driver appended up to 20 penalty frames after the evenly spaced ones: keep them
        n_even = min(20, len(idx))
        tail = []
        if os.path.isfile(even):
            for j, fr in enumerate(_xyz_frames(even)):
                if j >= n_even:
                    tail.append(fr)
        helpers.run_bash_cmnd("cp {} {}".format(even, os.path.join(c, "traj_20F.evenly_spaced.xyz")))
        with open(even, 'w') as f:
            for k in order:
                _, _, n, comment, atoms = frames[k]
                f.write("{}\n{}".format(n, comment))
                f.writelines(atoms)
            for n, comment, atoms in tail:
                f.write("{}\n{}".format(n, comment))
                f.writelines(atoms)
        sel_g = gam[order, 0]
        print("select_frames_by_gamma: {}: kept {} frames by gamma (mean gamma {:.3g}..{:.3g}; evenly spaced "
              "frames would have had median {:.3g}) + {} penalty frames".format(
                  c, len(order), sel_g.min(), sel_g.max(), float(np.median(gam[idx, 0])), len(tail)))
        nrew += 1
    return nrew


# ---------------------------------------------------------------- QBC

def gen_subset_qbc(**kwargs):
    """Committee-disagreement cluster selection. Mirrors gen_subset_dopt's I/O contract:
    reads xyzlist.dat / ts_xyzlist.dat, writes all.xyzlist.dat and all.selection.dat (0-based indices),
    returns the number selected."""
    args = {"qbc_min": 2.0, "qbc_max": 1.0e12, "k": 8, "ridge": 1.0e-8, "seed": 0, "amat_path": "",
            "xyzlist": "xyzlist.dat", "ts_xyzlist": "ts_xyzlist.dat", "fm_setup": "GEN_FF/fm_setup.in",
            "driver_dir": "", "job_python": "python3",
            "job_name": "qbc_desc", "job_nodes": "1", "job_ppn": "36", "job_walltime": "01:00:00",
            "job_queue": "pdebug", "job_account": "", "job_system": "slurm", "job_email": True,
            "job_modules": "", "job_executable": "",
            "committee_job_nodes": "", "committee_job_ppn": "", "committee_job_walltime": "",
            "committee_job_queue": "", "committee_job_modules": ""}
    args.update(kwargs)
    QMIN, QMAX, K = float(args["qbc_min"]), float(args["qbc_max"]), int(args["k"])
    print("gen_subset_qbc: qbc_min={}, qbc_max={}, K={}, ridge={}".format(QMIN, QMAX, K, args["ridge"]))

    tight = gs._read_xyzlist(args["xyzlist"])
    ts = gs._read_xyzlist(args["ts_xyzlist"])
    clusters = tight + ts
    if not clusters:
        print("ERROR (gen_subset_qbc): no candidate clusters."); exit()
    print("gen_subset_qbc: {} tight + {} ts = {} candidate clusters".format(len(tight), len(ts), len(clusters)))
    helpers.cat_specific("all.xyzlist.dat", [f for f in (args["xyzlist"], args["ts_xyzlist"])
                                            if os.path.exists(f) and os.path.getsize(f) > 0])
    ref_amat = args["amat_path"] or ("GEN_FF/A_comb.txt" if os.path.exists("GEN_FF/A_comb.txt") else "GEN_FF/A.txt")
    gen_ff = os.path.dirname(args["fm_setup"])
    curr = os.getcwd()

    # candidate descriptors (same as DOPT)
    work = "DOPT_DESCRIPTORS"
    helpers.run_bash_cmnd("rm -rf " + work); os.makedirs(work)
    xyzf = []
    for idx, (n, src) in enumerate(clusters):
        dst = os.path.join(work, "candidate_{:05d}.xyzf".format(idx))
        gs._cluster_xyz_to_xyzf(src if os.path.isabs(src) else os.path.join(curr, src), dst)
        xyzf.append(dst)
    desc_id = _descriptor_job(work, xyzf, args["fm_setup"], args)

    # committee job
    cdir = "QBC_COMMITTEE"
    helpers.run_bash_cmnd("rm -rf " + cdir); os.makedirs(cdir)
    driver_dir = args["driver_dir"] or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    script = os.path.join(driver_dir, "src", "run_qbc_committee.py")
    cmd = " ".join([args["job_python"], script, "--amat", os.path.join(curr, ref_amat),
                    "--gen-ff", os.path.join(curr, gen_ff), "--outdir", os.path.join(curr, cdir),
                    "--k", str(K), "--ridge", str(args["ridge"]), "--seed", str(args["seed"]),
                    "|", "tee", "qbc_committee_job.log"])
    os.chdir(cdir)
    com_id = helpers.create_and_launch_job(
        job_name="qbc_committee", job_nodes=str(args["committee_job_nodes"] or args["job_nodes"]),
        job_ppn=str(args["committee_job_ppn"] or args["job_ppn"]),
        job_walltime=str(args["committee_job_walltime"] or args["job_walltime"]),
        job_queue=args["committee_job_queue"] or args["job_queue"], job_account=args["job_account"],
        job_system=args["job_system"], job_email=args["job_email"], job_executable=cmd,
        job_modules=args["committee_job_modules"] if args["committee_job_modules"] != "" else args["job_modules"],
        job_file="run_qbc_committee.cmd")
    os.chdir(curr)
    helpers.wait_for_jobs([desc_id, com_id], job_system=args["job_system"], verbose=True, job_name="qbc_desc+committee")

    amat = os.path.join(work, "A.txt")
    X = os.path.join(cdir, "committee_x.npy")
    meta = os.path.join(cdir, "committee.json")
    for p in (amat, X, meta):
        if not os.path.isfile(p):
            print("ERROR (gen_subset_qbc): missing {}".format(p)); exit()
    Xc = np.load(X)                       # (n_feat, K)
    ref = json.load(open(meta))
    ref_p99 = float(ref["train_atom_disagreement_p99"])
    print("gen_subset_qbc: training-atom disagreement p50/p99/max = {:.4g}/{:.4g}/{:.4g} kcal/mol/A; "
          "mean-model train force RMSE {:.4g}".format(ref["train_atom_disagreement_p50"], ref_p99,
                                                      ref["train_atom_disagreement_max"], ref["train_force_rmse"]))

    score_mean, score_max = [], []
    for rows in _stream_groups(amat, [n for n, _ in clusters]):
        per_atom = []
        for fx, fy, fz in rows:
            P = np.vstack((fx, fy, fz)) @ Xc          # (3, K)
            per_atom.append(float(np.sqrt(np.mean(np.var(P, axis=1, ddof=1)))))
        score_mean.append(float(np.mean(per_atom))); score_max.append(float(np.max(per_atom)))
    score_mean, score_max = np.array(score_mean), np.array(score_max)
    rel = score_mean / ref_p99
    selected = np.where((rel >= QMIN) & (rel <= QMAX))[0]
    np.savetxt("all.selection.dat", selected.astype(int), fmt='%5d')
    with open("qbc_cluster_score.txt", 'w') as f:
        f.write("# disagreement_mean_kcal/mol/A disagreement_max relative_to_train_p99\n")
        for a, b, r in zip(score_mean, score_max, rel):
            f.write("{:.6g} {:.6g} {:.6g}\n".format(a, b, r))
    print("gen_subset_qbc: {} / {} clusters selected (relative disagreement in [{}, {}]; "
          "candidate median {:.3g}, max {:.3g})".format(len(selected), len(clusters), QMIN, QMAX,
                                                        float(np.median(rel)), float(rel.max())))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.figure(figsize=(8, 5))
        plt.hist(rel, bins=min(60, len(rel)), color="steelblue", alpha=0.8)
        plt.axvline(QMIN, color="green", ls="--", label="qbc_min"); plt.axvline(min(QMAX, rel.max() * 1.1), color="red", ls="--", label="qbc_max")
        plt.xscale("log"); plt.xlabel("committee force disagreement / training p99"); plt.ylabel("clusters"); plt.legend()
        plt.savefig("qbc_score_dist.pdf"); plt.close()
    except Exception as exc:  # plotting is optional
        print("gen_subset_qbc: no plot ({})".format(exc))
    if len(selected) == 0:
        print("WARNING (gen_subset_qbc): no cluster exceeds the committee-disagreement threshold.")
    return int(len(selected))

"""Exploratory critical-mode derivatives on saved hemibrain sources (B5)."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import shlex
import sys
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.linalg import eig
from scipy.special import expit

LABEL = "exploratory, post-confirmation"
PARTS = {"TH_A": "A", "TH_C": "C"}
HS = (1e-2, 1e-3, 1e-4)
EPS = (.01, .05)
DT = .1
ROOT_TOL = 1e-10
MAX_STEPS = 5000
NEWTON_STEPS = 50
SINGULAR_TOL = 1e-8
BOUNDARY_TOL = 1e-7
MODE_TOL = 1e-7
RANDOM_STATE = 11019


def activation(z, model, cap=10.):
    if model == "A":
        r = expit(z)
        D = r*(1-r)
        return r, D, D*(1-2*r)
    if model == "C":
        return np.clip(z, 0, cap), ((z > 0) & (z < cap)).astype(float), np.zeros_like(z)
    raise ValueError(model)


def linearize(M, r, b, tau, model, cap):
    z = M @ r + b
    _, D, dd = activation(z, model, cap)
    # Continuous-time Jacobian; Euler eigenvalues would be 1 + DT*lambda.
    J = (-np.eye(len(r)) + D[:, None]*M)/tau[:, None]
    return J, D, dd, z


def critical(J, reference=None):
    values, left, right = eig(J, left=True, right=True)
    if reference is None:
        i = np.lexsort((values.imag, values.real))[-1]
    else:
        i = np.argmax(abs(reference.conj() @ right))
    v, u = right[:, i], left[:, i]
    gap = np.min(abs(np.delete(values, i)-values[i]), initial=np.inf)
    overlap = np.nan if reference is None else abs(np.vdot(reference, v))
    return values[i], u, v, gap, overlap


def heading_overlap(v, tangent):
    norm = np.linalg.norm(tangent)
    return abs(np.vdot(v, tangent))/norm if norm else np.nan


def sensitivity(J, D, dd, M, r, tau, H, u, v, tangent, db=0.):
    # Differentiate the equilibrium equation, optionally fixing its heading phase.
    direct = H @ r + db
    rhs = -D*direct/tau
    singular = np.linalg.svd(J, compute_uv=False)
    bordered = singular[-1] <= SINGULAR_TOL*singular[0]
    if bordered:
        norm = np.linalg.norm(tangent)
        if not norm:
            raise np.linalg.LinAlgError("Near-singular J without heading tangent")
        t = tangent/norm
        system = np.block([[J, t[:, None]], [t[None, :], np.zeros((1, 1))]])
        dr = np.linalg.lstsq(system, np.r_[rhs, 0.], rcond=SINGULAR_TOL)[0][:-1]
    else:
        dr = np.linalg.solve(J, rhs)
    residual = np.linalg.norm(J @ dr-rhs)/max(np.linalg.norm(rhs), 1e-12)
    dD = dd*(direct + M @ dr)
    dJ0 = D[:, None]*H/tau[:, None]
    dJ = dJ0 + dD[:, None]*M/tau[:, None]
    uv = np.vdot(u, v)
    if abs(uv) < 1e-12:
        raise np.linalg.LinAlgError("Ill-conditioned eigenvalue")
    return np.vdot(u, dJ @ v)/uv, np.vdot(u, dJ0 @ v)/uv, bordered, residual


def euler_settle(M, r, b, tau, model, cap, cost):
    r = r.copy()
    for step in range(MAX_STEPS+1):
        next_r = activation(M @ r+b, model, cap)[0]
        cost["forward_evals"] += 1
        residual = np.max(abs(next_r-r))
        if not np.isfinite(residual):
            return r, residual, False
        if residual <= ROOT_TOL:
            return r, residual, True
        if step < MAX_STEPS:
            r += DT/tau*(next_r-r)
    return r, residual, False


def newton(M, initial, b, model, cap, tangent, cost):
    """Solve F(r)=0 at fixed heading phase when a tangent is available."""
    r = initial.copy()
    norm = np.linalg.norm(tangent)
    t = tangent/norm if norm else None
    for step in range(NEWTON_STEPS+1):
        next_r, D, _ = activation(M @ r+b, model, cap)
        cost["forward_evals"] += 1
        F = next_r-r
        residual = np.max(abs(F))
        if not np.isfinite(residual):
            break
        if residual <= ROOT_TOL:
            return r, residual, step, True
        if step == NEWTON_STEPS:
            break
        J = -np.eye(len(r)) + D[:, None]*M
        try:
            if t is None:
                dr = np.linalg.solve(J, -F)
            else:
                system = np.block([[J, t[:, None]], [t[None, :], np.zeros((1, 1))]])
                rhs = np.r_[-F, -t @ (r-initial)]
                dr = np.linalg.lstsq(system, rhs, rcond=SINGULAR_TOL)[0][:-1]
        except np.linalg.LinAlgError:
            break
        if not np.isfinite(dr).all() or np.max(abs(dr)) <= np.finfo(float).eps:
            break
        r += dr
    return r, residual, step, False


def settle(M, r, b, tau, model, cap, cost, tangent=None):
    if tangent is None:
        tangent = np.zeros_like(r)
    root, residual, steps, ok = newton(M, r, b, model, cap, tangent, cost)
    cost["newton_iterations"] = cost.get("newton_iterations", 0)+steps
    if ok:
        return root, residual, "Newton"
    # Start fallback from the original state, not a possibly divergent Newton iterate.
    root, residual, ok = euler_settle(M, r, b, tau, model, cap, cost)
    return root, residual, "Euler" if ok else "failed"


def boundary(z, model, cap):
    return model == "C" and bool(np.any((abs(z) <= BOUNDARY_TOL) |
                                        (abs(z-cap) <= BOUNDARY_TOL)))


def row_distortion(seed, model):
    rng = np.random.Generator(np.random.PCG64([RANDOM_STATE, seed, "AC".index(model)]))
    return rng.choice([-1., 1.], size=6)


def analyze_state(W, r_saved, b, tau, tid, tangent, model, seed, state, cap=10.):
    start = perf_counter()
    cost = dict(forward_evals=0, backward_evals=0, eig_evals=0)
    identity = dict(model=model, seed=seed, state=state, target="hemibrain", run_label=LABEL)
    rows, distortions = [], []
    saved_J, _, _, saved_z = linearize(W, r_saved, b, tau, model, cap)
    saved_value, _, saved_v, _, _ = critical(saved_J)
    cost["eig_evals"] += 1
    saved_residual = np.max(abs(activation(saved_z, model, cap)[0]-r_saved))
    cost["forward_evals"] += 1
    r, root_residual, solver = settle(W, r_saved, b, tau, model, cap, cost, tangent)
    converged = solver != "failed"
    # The moving-point derivative applies to equilibria, not arbitrary 50-step states.
    if not converged:
        r = r_saved
    J, D, dd, z = linearize(W, r, b, tau, model, cap)
    value, u, v, gap, match = critical(J, saved_v)
    cost["eig_evals"] += 1
    at_boundary = boundary(z, model, cap) or boundary(saved_z, model, cap)
    common = dict(identity, saved_lambda_real=saved_value.real, saved_lambda_imag=saved_value.imag,
                  saved_heading_overlap=heading_overlap(saved_v, tangent),
                  lambda_real=value.real, lambda_imag=value.imag,
                  heading_overlap=heading_overlap(v, tangent), baseline_mode_overlap=match,
                  eigen_gap=gap, saved_residual=saved_residual, root_residual=root_residual,
                  settled_shift=np.linalg.norm(r-r_saved), converged=converged, solver=solver,
                  boundary_flag=at_boundary)
    sens = []
    for k in range(6):
        H = W*(tid == k)[:, None]
        analytic = noD = complex(np.nan, np.nan)
        bordered, residual = False, np.nan
        reason = ""
        try:
            analytic, noD, bordered, residual = sensitivity(J, D, dd, W, r, tau, H, u, v, tangent)
        except np.linalg.LinAlgError as exc:
            reason = str(exc)
        sens.append(analytic)
        for h in HS:
            fd = complex(np.nan, np.nan)
            matches = [np.nan, np.nan]
            solvers = ["not_attempted", "not_attempted"]
            flag = reason
            if at_boundary:
                flag = "activation_boundary"
            elif not converged:
                flag = "baseline_not_equilibrium"
            elif gap <= MODE_TOL or match < .5:
                flag = "ambiguous_baseline_mode"
            elif not np.isfinite(analytic) or residual > 1e-6:
                flag = flag or "invalid_equilibrium_derivative"
            else:
                vals = []
                for i, sign in enumerate((-1, 1)):
                    M = W*np.exp(sign*h*(tid == k))[:, None]
                    rp, _, solvers[i] = settle(M, r, b, tau, model, cap, cost, tangent)
                    if solvers[i] == "failed":
                        flag = "perturbed_not_equilibrium"
                        break
                    Jp, Dp, _, zp = linearize(M, rp, b, tau, model, cap)
                    if boundary(zp, model, cap) or (model == "C" and not np.array_equal(D, Dp)):
                        flag = "perturbed_activation_boundary"
                        break
                    vp, _, _, gp, matches[i] = critical(Jp, v)
                    cost["eig_evals"] += 1
                    if matches[i] < .5 or gp <= MODE_TOL:
                        flag = "ambiguous_perturbed_mode"
                        break
                    vals.append(vp)
                if len(vals) == 2:
                    fd = (vals[1]-vals[0])/(2*h)
            rows.append(dict(common, k=k, h=h, analytic=analytic.real, analytic_imag=analytic.imag,
                             analytic_noD=noD.real, analytic_noD_imag=noD.imag,
                             fd_h=fd.real, fd_imag=fd.imag,
                             rel_err=abs(fd-analytic)/max(abs(analytic), 1e-12),
                             rel_err_noD=abs(fd-noD)/max(abs(noD), 1e-12),
                             bordered=bordered, derivative_residual=residual,
                             overlap_minus=matches[0], overlap_plus=matches[1],
                             solver_minus=solvers[0], solver_plus=solvers[1],
                             status=flag or "ok"))
    n = row_distortion(seed, model)
    for eps in EPS:
        a = 1+eps*n
        Wp = a[tid, None]*W
        gain = -np.log(a)
        restored = np.exp(gain[tid, None])*Wp
        Jr = linearize(restored, r, b, tau, model, cap)[0]
        restored_value = critical(Jr, v)[0]
        cost["eig_evals"] += 1
        exact_error = abs(restored_value-value)
        exact_ok = exact_error <= 1e-10*max(1., abs(value))
        c = complex(np.nan, np.nan)
        status = "ok"
        try:
            c, _, _, residual = sensitivity(J, D, dd, W, r, tau, Wp-W, u, v, tangent)
            if not converged or at_boundary or gap <= MODE_TOL or match < .5 or residual > 1e-6:
                status = "invalid_equilibrium_derivative"
        except np.linalg.LinAlgError as exc:
            status = str(exc)
        if not all(np.isfinite(sens)) or any(not np.isfinite(x["derivative_residual"]) or
                                             x["derivative_residual"] > 1e-6 for x in rows):
            status = "invalid_gain_derivative"
        distortions.append(dict(identity, eps=eps, c_real=c.real, c_imag=c.imag,
                                exact_eig_error=exact_error, exact_ok=exact_ok,
                                exact_weight_error=np.max(abs(restored-W)), status=status,
                                **{f"s{k}_real": s.real for k,s in enumerate(sens)},
                                **{f"s{k}_imag": s.imag for k,s in enumerate(sens)},
                                **{f"exact_{k}": g for k,g in enumerate(gain)}))
    return rows, distortions, dict(identity, **cost, seconds=perf_counter()-start)


def compensation(rows):
    results = []
    for (model, seed, eps), group in rows.groupby(["model", "seed", "eps"]):
        valid = group[group.status == "ok"]
        exact = group.iloc[0][[f"exact_{k}" for k in range(6)]].to_numpy(dtype=float)
        S = np.vstack([valid[[f"s{k}_{part}" for k in range(6)]].to_numpy()
                       for part in ("real", "imag")])
        c = np.r_[valid.c_real, valid.c_imag]
        if len(valid):
            prediction, _, rank, singular = np.linalg.lstsq(S, -c, rcond=1e-8)
            projected = np.linalg.pinv(S, rcond=1e-8) @ (S @ exact)
            condition = singular[0]/singular[-1] if rank == 6 else np.inf
            error = np.linalg.norm(prediction-exact)
            projected_error = np.linalg.norm(prediction-projected)
            residual = np.linalg.norm(S @ prediction+c)
        else:
            prediction = np.full(6, np.nan)
            rank, condition, error, projected_error, residual = 0, np.inf, np.nan, np.nan, np.nan
        results.append(dict(model=model, seed=seed, eps=eps, valid_states=len(valid), rank=rank,
                            condition=condition, gain_error=error, projected_error=projected_error,
                            linear_residual=residual, max_exact_eig_error=group.exact_eig_error.max(),
                            exact_failures=int((~group.exact_ok).sum()),
                            run_label=LABEL, **{f"pred_{k}": g for k,g in enumerate(prediction)},
                            **{f"exact_{k}": g for k,g in enumerate(exact)}))
    return pd.DataFrame(results)


def freeze(out, part, confirmation):
    from . import search_confirm_design as c, search_confirm_runner as cf, grid_fit as fit, confirm_design as d
    cf.protocol_marker(confirmation)
    out.mkdir(parents=True, exist_ok=True)
    spec = dict(label=LABEL, part=part, confirmation=str(confirmation.resolve()), seeds=c.SEEDS,
                setting=asdict(d.setting(PARTS[part])), cues=fit.CUES.tolist(), dt=DT, hs=HS,
                eps=EPS, root_tol=ROOT_TOL, max_steps=MAX_STEPS, newton_steps=NEWTON_STEPS, singular_tol=SINGULAR_TOL,
                boundary_tol=BOUNDARY_TOL, mode_tol=MODE_TOL, random_state=RANDOM_STATE,
                code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                confirmation_marker=(confirmation/"amendment.json").read_text())
    path = out/f"{part}_design.json"
    data = json.dumps(spec, indent=2)
    if path.exists() and path.read_text() != data:
        raise ValueError("Incompatible B5 design")
    if not path.exists():
        path.write_text(data)


def run_seed(out, confirmation, model, seed, hb):
    from . import pilot, grid_fit as fit, search_confirm_design as c
    folder = confirmation/model/str(seed)
    dest = out/model/str(seed)
    dest.mkdir(parents=True, exist_ok=True)
    paths = [folder/"source.npz", folder/"own.npz"]
    if not all(p.is_file() for p in paths):
        print("Deferred missing source checkpoint", model, seed, flush=True)
        return
    with np.load(paths[0], allow_pickle=False) as source, np.load(paths[1], allow_pickle=False) as own:
        for data in (source, own):
            if (str(data["run_label"]), str(data["model"]), int(data["seed"])) != (c.LABEL, model, seed):
                raise ValueError("Source checkpoint identity mismatch")
        params = {k: source[k] for k in ("b", "ltau", "lw0", "Z")}
        for k in params:
            if not np.array_equal(params[k], own[k]):
                raise ValueError(f"Source parameter mismatch: {k}")
        if not np.array_equal(own["cue_rad"], fit.CUES):
            raise ValueError("Source cue mismatch")
        states = np.array(own["states"], dtype=float)
    fingerprint = hashlib.sha256(b"".join(p.read_bytes() for p in paths)).hexdigest()
    marker = dest/"source.sha256"
    if marker.exists() and marker.read_text() != fingerprint:
        raise ValueError("Source checkpoint changed during B5")
    marker.write_text(fingerprint)
    tid = np.asarray(hb["tid"])
    W = np.asarray(pilot.weights(params, hb), dtype=float)
    b = params["b"][tid].astype(float)
    tau = np.exp(params["ltau"][tid]).astype(float)
    if states.shape != (len(fit.CUES), len(tid)):
        raise ValueError("Unexpected settled state shape")
    for state, r in enumerate(states):
        case = dest/str(state)
        case.mkdir(exist_ok=True)
        if (case/"cost.csv").exists():
            continue
        tangent = (states[(state+1)%len(states)]-states[state-1])/(4*np.pi/len(states))
        start = perf_counter()
        try:
            rows, distortion, cost = analyze_state(W, r, b, tau, tid, tangent, model, seed, state, hb["cap"])
            fit.save_csv(pd.DataFrame(rows), case/"theory_check.csv")
            fit.save_csv(pd.DataFrame(distortion), case/"distortion.csv")
            cost["status"] = "ok"
        except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
            cost = dict(model=model, seed=seed, state=state, run_label=LABEL,
                        status=f"{type(exc).__name__}: {exc}", seconds=perf_counter()-start,
                        forward_evals=np.nan, backward_evals=0, eig_evals=np.nan)
        fit.save_csv(pd.DataFrame([cost]), case/"cost.csv")


def collect(out):
    from . import grid_fit as fit, search_confirm_design as c
    frames = {}
    for name in ("theory_check", "distortion", "cost"):
        paths = sorted(p for p in out.glob(f"[AC]/*/*/{name}.csv")
                       if (p.parent/"cost.csv").exists())
        frames[name] = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True) if paths else pd.DataFrame()
        if paths:
            fit.save_csv(frames[name], out/f"{name}.csv")
    rows, dist, cost = (frames[k] for k in ("theory_check", "distortion", "cost"))
    if not dist.empty:
        fit.save_csv(compensation(dist), out/"compensation.csv")
    missing = [dict(model=m, seed=s, state=i) for m in "AC" for s in c.SEEDS for i in range(len(fit.CUES))
               if not (out/m/str(s)/str(i)/"cost.csv").exists()]
    fit.save_csv(pd.DataFrame(missing, columns=["model","seed","state"]).assign(run_label=LABEL), out/"pending.csv")
    states = rows.drop_duplicates(["model","seed","state"]) if not rows.empty else rows
    good = rows[rows.status == "ok"] if not rows.empty else rows
    summary = [
        LABEL, "B5 hemibrain only; no retraining or gain selection.",
        f"Expected states: {2*len(c.SEEDS)*len(fit.CUES)}; pending: {len(missing)}",
        f"Completed states: {len(cost)}; failed states: {int((cost.status != 'ok').sum()) if len(cost) else 0}",
        f"Boundary states: {int(states.boundary_flag.sum()) if len(states) else 0}",
        f"Converged states: {int(states.converged.sum()) if len(states) else 0}",
        f"FD comparisons: {len(good)}/{len(rows)}; median relative error: {good.rel_err.median() if len(good) else np.nan}",
        f"Median no-D relative error: {good.rel_err_noD.median() if len(good) else np.nan}",
        f"Max exact compensation eigenvalue error: {dist.exact_eig_error.max() if len(dist) else np.nan}; failures: {int((~dist.exact_ok).sum()) if len(dist) else 0}",
        f"Known forward evaluations: {cost.forward_evals.sum() if len(cost) else 0}; backward: 0; seconds: {cost.seconds.sum() if len(cost) else 0}",
    ]
    for model in "AC":
        subset = states[states.model == model] if len(states) else states
        attempted = len(subset)
        # State-level exceptions also count as failed equilibrium checks, not pending.
        failures = int(((cost.model == model) & (cost.status != "ok")).sum()) if len(cost) else 0
        total = attempted+failures
        counts = {method: int((subset.solver == method).sum()) if attempted else 0
                  for method in ("Newton", "Euler", "failed")}
        counts["failed"] += failures
        valid = int((good.model == model).sum()) if len(good) else 0
        fractions = ", ".join(f"{key}={value}/{total} ({value/total:.1%})" if total
                              else f"{key}=0/0 (undefined)" for key, value in counts.items())
        summary.append(f"{model} baseline equilibrium: {fractions}; valid FD comparisons: {valid}")
        perturbations = rows.loc[rows.model == model, ["solver_minus","solver_plus"]].to_numpy().ravel() if len(rows) else []
        counts = {method: int(np.sum(np.asarray(perturbations) == method)) for method in ("Newton","Euler","failed")}
        total = sum(counts.values())
        fractions = ", ".join(f"{key}={value}/{total} ({value/total:.1%})" if total
                              else f"{key}=0/0 (undefined)" for key,value in counts.items())
        summary.append(f"{model} attempted perturbed equilibria: {fractions}")
    (out/"summary.txt").write_text("\n".join(summary)+"\n")


def main():
    from . import runner, grid_fit as fit, confirm_design as d, search_confirm_design as c
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--confirmation", type=Path, required=True)
    parser.add_argument("--part", choices=PARTS, required=True)
    parser.add_argument("--phase", choices=("freeze", "run", "collect"), required=True)
    parser.add_argument("--worker", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.out.resolve().is_relative_to(args.confirmation.resolve()):
        parser.error("Use a separate exploratory output root")
    if not 0 <= args.worker < args.workers:
        parser.error("Invalid worker")
    freeze(args.out, args.part, args.confirmation)
    with (args.out/f"{args.part}_{args.phase}_{args.worker}_commands.txt").open("a") as log:
        log.write("cd "+shlex.quote(str(Path.cwd()))+" && "+shlex.join(sys.orig_argv)+"\n")
    if args.phase == "collect":
        collect(args.out)
    elif args.phase == "run":
        work = args.out/args.part/f"worker{args.worker}"
        work.mkdir(parents=True, exist_ok=True)
        hb, = runner.load_networks(runner.ARCHIVE, work, ("hemibrain",))
        model = PARTS[args.part]
        hb = fit.configured(hb, d.setting(model))
        for seed in c.SEEDS[args.worker::args.workers]:
            run_seed(args.out, args.confirmation, model, seed, hb)


if __name__ == "__main__":
    main()

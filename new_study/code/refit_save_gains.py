"""Re-run level-zero Fix C after deposit and save validation-selected log gains.

Kaggle: attach the repository, enable a GPU, and extract hd_networks_all.zip
under new_study. For read-only inputs, use --out
/kaggle/working/results_v3/refit_gains_L0.npz. The default destination is
new_study/results_v3/refit_gains_L0.npz. --smoke uses one network and one
target with Fix C's small settings and produces no archive.

The optimizer, tensor padding, batch sizes, RNG order, train/validation/test
sets, and restart choices mirror fixC_refit_protocols.py. Keep all clean
sources in each target batch to preserve the restart draws. H2 applies the
own-wiring eligibility screen separately.
"""

import argparse
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
from scipy.sparse import load_npz

from confirm_h1_h3 import NETWORK_DIR, OUTPUT_DIR, PARAMETERS, SMOKE_NETWORK, SMOKE_TARGET
from confirm_h1_h3 import load_maps, transplant_indices
from drift_check1 import ALPHA, CUE_STEPS, MICRO, VERSIONS

PROTOCOLS = ("orig", "long", "restart", "cold")
T_TRAIN, BATCH, N_TRAIN = 40, 128, 1000


class FixC:
    def __init__(self, torch, device, smoke):
        self.torch = torch
        self.device = device
        self.orig, self.long, self.restarts = (20, 40, 2) if smoke else (600, 2000, 4)
        n_val, n_test = (100, 200) if smoke else (500, 2000)
        self.train = self.hold_set(N_TRAIN, T_TRAIN, 12345)
        self.validation = self.hold_set(n_val, T_TRAIN, 4242)
        self.tests = {40: self.hold_set(n_test, 40, 1001), 200: self.hold_set(n_test, 200, 1003)}

    def hold_set(self, n, steps, seed):
        theta = np.random.default_rng(seed).uniform(-np.pi, np.pi, n)
        return (
            self.torch.tensor(theta, dtype=self.torch.float32),
            self.torch.tensor(np.repeat(theta[:, None], steps, axis=1), dtype=self.torch.float32),
        )

    def run(self, theta, steps, weights, masks, gains, Wc, bc, bv, R, r):
        torch = self.torch
        W = weights * torch.exp(gains)[:, :, None]
        er, pen, epg = (masks[:, i, None, :] for i in range(3))
        cue = torch.stack([torch.cos(theta), torch.sin(theta), torch.ones_like(theta)], -1)
        u_cue = (torch.bmm(cue, Wc) + bc[:, None, :]) * er + bv[:, None, :] * pen
        u_base = bc[:, None, :] * er + bv[:, None, :] * pen
        h = torch.zeros(weights.shape[0], theta.shape[1], weights.shape[-1], device=self.device)
        outputs = []
        for step in range(steps):
            u = u_cue if step < CUE_STEPS else u_base
            for _ in range(MICRO):
                h = (1 - ALPHA) * h + ALPHA * (torch.bmm(torch.relu(h), W) + u)
            outputs.append(torch.bmm(torch.relu(h) * epg, R) + r[:, None, :])
        return torch.stack(outputs, 2)

    def evaluate(self, data, steps, weights, masks, gains, fixed):
        torch = self.torch
        theta, target = data
        total = 0
        with torch.no_grad():
            for i in range(0, len(theta), 500):
                batch = theta[i:i + 500].to(self.device)[None].expand(weights.shape[0], -1)
                expected = target[i:i + 500].to(self.device)
                pred = self.run(batch, steps, weights, masks, gains, *fixed)
                delta = torch.remainder(
                    torch.atan2(pred[..., 1], pred[..., 0]) - expected[None] + np.pi, 2 * np.pi
                ) - np.pi
                error = torch.rad2deg(delta[:, :, CUE_STEPS:].abs()).mean((1, 2))
                total = total + error * batch.shape[1]
        return (total / len(theta)).cpu().numpy()

    def refit(self, weights, masks, initial, types, valid, fixed, delta0, steps, seed=0):
        torch = self.torch
        delta = delta0.clone().requires_grad_(True)
        optimizer = torch.optim.Adam([delta], lr=0.02)
        rng = torch.Generator().manual_seed(seed)
        theta, target = self.train
        for _ in range(steps):
            indices = torch.randint(N_TRAIN, (BATCH,), generator=rng)
            batch = theta[indices].to(self.device)[None].expand(weights.shape[0], -1)
            desired = target[indices].to(self.device)
            gains = initial + torch.gather(delta, 1, types) * valid
            pred = self.run(batch, T_TRAIN, weights, masks, gains, *fixed)
            desired_xy = torch.stack([torch.cos(desired), torch.sin(desired)], -1)[None]
            loss = ((pred - desired_xy) ** 2).mean((1, 2, 3)).sum()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        return (initial + torch.gather(delta, 1, types) * valid).detach()

    def fit_target(self, weights, masks, inherited, types, valid, fixed, n_types):
        torch = self.torch
        batch_size = weights.shape[0]
        zero = torch.zeros(batch_size, n_types, device=self.device)
        candidates = [
            self.refit(weights, masks, inherited, types, valid, fixed, zero, steps)
            for steps in (self.orig, self.long)
        ]
        restart_id = [np.full(batch_size, -1), np.full(batch_size, -1)]

        def repeat(tensor):
            return tensor.repeat_interleave(self.restarts, 0)

        big_weights, big_masks = repeat(weights), repeat(masks)
        big_types, big_valid = repeat(types), repeat(valid)
        big_fixed = tuple(repeat(tensor) for tensor in fixed)
        for warm in (True, False):
            initial = inherited if warm else torch.zeros_like(inherited)
            delta = 0.5 * torch.randn(
                batch_size * self.restarts, n_types, generator=torch.Generator().manual_seed(7)
            ).to(self.device)
            if warm:
                delta[::self.restarts] = 0
            gains = self.refit(
                big_weights, big_masks, repeat(initial), big_types, big_valid,
                big_fixed, delta, self.long, seed=11,
            )
            validation = self.evaluate(
                self.validation, T_TRAIN, big_weights, big_masks, gains, big_fixed
            ).reshape(batch_size, self.restarts)
            best = np.where(np.isfinite(validation), validation, np.inf).argmin(axis=1)
            j = torch.arange(batch_size, device=self.device)
            candidates.append(gains.reshape(batch_size, self.restarts, -1)[
                j, torch.as_tensor(best, device=self.device)
            ])
            restart_id.append(best)

        # Fix C records validation again on the selected restart's smaller batch.
        scores = np.stack([
            self.evaluate(self.validation, T_TRAIN, weights, masks, gain, fixed)
            for gain in candidates
        ])
        best = np.where(np.isfinite(scores), scores, np.inf).argmin(axis=0)
        j = np.arange(batch_size)
        valid_selection = np.isfinite(scores[best, j])
        chosen = torch.stack(candidates)[torch.as_tensor(best, device=self.device),
                                         torch.arange(batch_size, device=self.device)]
        e40, e200 = [
            self.evaluate(self.tests[steps], steps, weights, masks, chosen, fixed)
            for steps in (40, 200)
        ]
        return (chosen.cpu().numpy(), best, np.stack(restart_id)[best, j],
                scores[best, j], e40, e200, valid_selection)


def load_networks(directory):
    data = {}
    for version in VERSIONS:
        path = directory / version
        counts = load_npz(path / "subnetwork_adjacency.npz").toarray().astype(np.float64)
        signs = pd.read_csv(path / "subnetwork_nt.csv").sort_values("index")["sign"].to_numpy()
        weights = counts * signs[:, None]
        weights *= 0.9 / np.abs(np.linalg.eigvals(weights)).max()
        types = pd.read_csv(path / "subnetwork_neurons.csv")["type"].astype(str)
        groups = types.str.extract(r"^(EPG|PEN|PEG|Delta7|ER)")[0].to_numpy()
        data[version] = (weights, groups, pd.factorize(types)[0])
    return data


def refit_target(model, target, conditions, params, sources, maps, networks, nmax, ntmax):
    torch, device = model.torch, model.device
    counts = {name: len(row[0]) for name, row in networks.items()}
    weights, groups, types = networks[target]
    n = len(weights)
    batch_size = len(sources)
    weights_padded = np.zeros((nmax, nmax))
    weights_padded[:n, :n] = weights
    masks = np.zeros((3, nmax))
    masks[:, :n] = [groups == name for name in ("ER", "PEN", "EPG")]
    ids = np.zeros((batch_size, nmax), dtype=np.int64)
    valid = np.zeros((batch_size, nmax))
    for j, index in enumerate(sources):
        source = conditions[index].split("|")[0]
        mapping = transplant_indices(maps, counts, source, target)
        if mapping is None:
            raise ValueError(f"Missing Fix C transplant map: {source}, {target}")
        ids[j, :n], valid[j, :n] = mapping, 1
    ids = torch.as_tensor(ids, device=device)
    valid = torch.as_tensor(valid, dtype=torch.float32, device=device)

    def batch(array):
        return torch.as_tensor(array, dtype=torch.float32, device=device)[None].expand(
            batch_size, -1, -1
        ).contiguous()

    def take(name):
        return torch.gather(params[name][sources], 1, ids) * valid

    Wc = torch.gather(params["Wc"][sources], 2, ids[:, None, :].expand(-1, 3, -1)) * valid[:, None, :]
    R = torch.gather(params["R"][sources], 1, ids[:, :, None].expand(-1, -1, 2)) * valid[:, :, None]
    fixed = (Wc, take("bc"), take("bv"), R, params["r"][sources])
    types = torch.as_tensor(np.pad(types, (0, nmax - n)), device=device)[None].expand(batch_size, -1)
    gains, protocols, restarts, vals, e40, e200, selected = model.fit_target(
        batch(weights_padded), batch(masks), take("g_neuron"), types, valid, fixed, ntmax
    )
    rows = []
    for j, index in enumerate(sources):
        source, _, seed, level = conditions[index].split("|")
        status = "ok" if selected[j] and np.isfinite(e200[j]) else "diverged"
        rows.append(dict(
            network=conditions[index], source=source, target=target, seed=int(seed),
            level=float(level), target_n=n, status=status,
            protocol=PROTOCOLS[protocols[j]] if selected[j] else "",
            restart=int(restarts[j]) if selected[j] else -1,
            val=vals[j] if selected[j] else np.nan, test40=e40[j] if selected[j] else np.nan,
            test200=e200[j] if selected[j] else np.nan,
            gain=gains[j] if selected[j] else np.full(nmax, np.nan, dtype=np.float32),
        ))
    return rows


def save_archive(output, rows):
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, suffix=".npz", delete=False) as file:
        temporary = Path(file.name)
    try:
        np.savez_compressed(temporary, **{key: np.asarray([row[key] for row in rows]) for key in rows[0]})
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)


def report_reference(rows, path):
    keys = ["source", "target", "seed", "level"]
    old = pd.read_csv(path)
    old = old.loc[old["protocol"].isin(PROTOCOLS) & np.isfinite(old["val"])]
    old = old.loc[old.groupby(keys)["val"].idxmin(), keys + ["test40", "test200"]]
    new = pd.DataFrame(rows)
    joined = new.merge(old, on=keys, suffixes=("_rerun", "_fixc"), validate="one_to_one")
    for label, group in [("pooled", joined), *joined.groupby("target")]:
        for endpoint in ("test40", "test200"):
            pair = group[[f"{endpoint}_rerun", f"{endpoint}_fixc"]].dropna()
            diff = (pair.iloc[:, 0].median() - pair.iloc[:, 1].median()) if len(pair) else np.nan
            print(f"{label} {endpoint}: median shift {diff:+.3f}° over {len(pair)} matched fits"
                  f"{' (difference exceeds 5°)' if abs(diff) > 5 else ''}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--dir", type=Path, default=NETWORK_DIR)
    parser.add_argument("--params", type=Path, default=OUTPUT_DIR / "stage4d_params.npz")
    parser.add_argument("--reference", type=Path, default=OUTPUT_DIR / "fixC_L0.csv")
    parser.add_argument("--out", type=Path, default=OUTPUT_DIR / "refit_gains_L0.npz")
    args = parser.parse_args()
    import torch

    if not args.smoke and not torch.cuda.is_available():
        parser.error("The full Fix C refit requires a CUDA GPU")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    model = FixC(torch, device, args.smoke)
    networks = load_networks(args.dir)
    maps = load_maps(args.dir)
    nmax = max(len(row[0]) for row in networks.values())
    ntmax = max(int(row[2].max()) + 1 for row in networks.values())
    with np.load(args.params, allow_pickle=False) as archive:
        conditions = archive["conds"]
        params = {name: torch.as_tensor(archive[name], dtype=torch.float32, device=device)
                  for name in PARAMETERS}
    selected = [k for k, condition in enumerate(conditions)
                if float(condition.split("|")[3]) == 0 and
                (not args.smoke or condition == SMOKE_NETWORK)]
    rows = []
    for target in (SMOKE_TARGET,) if args.smoke else VERSIONS:
        sources = [k for k in selected if conditions[k].split("|")[0] != target]
        for attempt in (1, 2):
            try:
                rows.extend(refit_target(
                    model, target, conditions, params, sources, maps, networks, nmax, ntmax
                ))
                print(f"{target}: completed {len(sources)} source networks", flush=True)
                break
            except RuntimeError as error:
                print(f"{target}: attempt {attempt} failed: {error}", flush=True)
                if attempt == 2:
                    if args.smoke:
                        raise
                    for index in sources:
                        source, _, seed, level = conditions[index].split("|")
                        rows.append(dict(
                            network=conditions[index], source=source, target=target,
                            seed=int(seed), level=float(level), target_n=len(networks[target][0]),
                            status="crashed", protocol="", restart=-1, val=np.nan,
                            test40=np.nan, test200=np.nan,
                            gain=np.full(nmax, np.nan, dtype=np.float32),
                        ))
    if args.smoke:
        if len(rows) != 1 or rows[0]["status"] != "ok":
            raise RuntimeError("The one-network, one-target refit smoke did not produce finite gains")
        print(f"Smoke passed: {SMOKE_NETWORK} → {SMOKE_TARGET}.")
        return
    save_archive(args.out, rows)
    print(f"Saved {len(rows)} fitted units to {args.out}")
    print(pd.DataFrame(rows)["status"].value_counts().to_string())
    report_reference(rows, args.reference)


if __name__ == "__main__":
    main()

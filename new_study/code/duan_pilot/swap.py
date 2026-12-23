"""Fixed-seed perturbations, preserving the original coordinate labels."""
import numpy as np
import jax.numpy as jnp


def drop(net, frac, rng):
    counts = net["counts"]
    if not np.all(counts == np.floor(counts)) or np.any(counts < 0):
        raise ValueError("Synapse thinning requires nonnegative integer counts")
    remaining = rng.binomial(counts.astype(np.int64), 1 - frac)
    # Retain the training denominator so thinning reduces input strength.
    return dict(net, C=jnp.asarray(remaining.T / counts[counts > 0].mean()))


def paired_drop10(net, rng):
    """Use one binomial draw for both strengths, retaining sign and normalization."""
    dropped = drop(net, .10, rng)
    return dropped, dict(dropped, C=dropped["C"] / .90)


def shuffle(net, rng):
    # Reassign outgoing projections within each type. Keep postsynaptic
    # identities, cues, transmitter signs and heading readout fixed.
    perm = np.arange(net["N"])
    for family in np.unique(net["types"]):
        idx = np.flatnonzero(net["types"] == family)
        perm[idx] = rng.permutation(idx)
    return dict(net, C=net["C"][:, perm])


def transfer(params, source, target, pairs):
    """Gather log-gains from the aligned source cell for each target neuron."""
    if "g" not in params:
        return params
    indices = np.asarray(pairs)
    if (indices.shape != (target["N"],) or indices.dtype.kind not in "iu"
            or np.any(indices < 0) or np.any(indices >= source["N"])
            or params["g"].shape != (source["N"],)
            or not np.array_equal(source["types"][indices], target["types"])):
        raise ValueError("Invalid same-type target-to-source gain map")
    return dict(params, g=params["g"][indices])

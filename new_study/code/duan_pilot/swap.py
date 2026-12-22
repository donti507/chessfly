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


def shuffle(net, rng):
    # Reassign outgoing projections within each type. Keep postsynaptic
    # identities, cues, transmitter signs and heading readout fixed.
    perm = np.arange(net["N"])
    for family in np.unique(net["types"]):
        idx = np.flatnonzero(net["types"] == family)
        perm[idx] = rng.permutation(idx)
    return dict(net, C=net["C"][:, perm])

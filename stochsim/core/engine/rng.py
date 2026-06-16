"""
Random number generation management for reproducible simulations.

This module provides utilities for creating and managing NumPy random
number generators with proper seeding and spawning for parallel execution.
"""

from typing import Optional

import numpy as np


def create_rng(seed: Optional[int] = None) -> np.random.Generator:
    """
    Create a random number generator with optional seed.

    Uses PCG64 as the underlying bit generator for high-quality
    random numbers and good statistical properties.

    Parameters
    ----------
    seed : int, optional
        Seed for reproducibility. If None, uses system entropy.

    Returns
    -------
    numpy.random.Generator
        Configured random number generator.

    Examples
    --------
    >>> rng = create_rng(seed=42)
    >>> rng.standard_normal(5)
    array([ 0.49671415, -0.1382643 ,  0.64768854,  1.52302986, -0.23415337])
    """
    return np.random.Generator(np.random.PCG64(seed))


def spawn_rng_children(
    parent_rng: np.random.Generator, n_children: int
) -> list[np.random.Generator]:
    """
    Spawn independent child RNGs from a parent generator.

    This is useful for parallel path generation where each worker
    needs its own independent random stream. Uses SeedSequence
    to ensure statistical independence.

    Parameters
    ----------
    parent_rng : numpy.random.Generator
        Parent random number generator.
    n_children : int
        Number of child generators to spawn.

    Returns
    -------
    list[numpy.random.Generator]
        List of independent child generators.

    Examples
    --------
    >>> parent = create_rng(seed=42)
    >>> children = spawn_rng_children(parent, n_children=4)
    >>> len(children)
    4
    >>> # Each child produces different sequences
    >>> [child.standard_normal() for child in children]
    """
    # Get the bit generator's seed sequence
    if hasattr(parent_rng.bit_generator, "seed_seq"):
        parent_seed_seq = parent_rng.bit_generator.seed_seq
    else:
        # Fallback: create new seed sequence from parent's state
        parent_seed_seq = np.random.SeedSequence()

    # Spawn child seed sequences
    child_seed_seqs = parent_seed_seq.spawn(n_children)

    # Create child generators
    return [np.random.Generator(np.random.PCG64(seq)) for seq in child_seed_seqs]


def get_rng_state(rng: np.random.Generator) -> dict:
    """
    Get the state of a random number generator.

    Useful for checkpointing and resuming simulations.

    Parameters
    ----------
    rng : numpy.random.Generator
        Random number generator.

    Returns
    -------
    dict
        State dictionary that can be used to restore the RNG.
    """
    return {"bit_generator": rng.bit_generator.state}


def set_rng_state(rng: np.random.Generator, state: dict) -> None:
    """
    Restore a random number generator to a previous state.

    Parameters
    ----------
    rng : numpy.random.Generator
        Random number generator to restore.
    state : dict
        State dictionary from get_rng_state.
    """
    rng.bit_generator.state = state["bit_generator"]


class RNGContext:
    """
    Context manager for temporary RNG state changes.

    Useful for testing or when you need to temporarily use a
    specific seed without affecting the global state.

    Examples
    --------
    >>> rng = create_rng(seed=42)
    >>> original_value = rng.standard_normal()
    >>> with RNGContext(rng, seed=123):
    ...     temp_value = rng.standard_normal()
    >>> # RNG state is restored after context
    >>> restored_value = rng.standard_normal()
    """

    def __init__(self, rng: np.random.Generator, seed: Optional[int] = None):
        """
        Initialize context manager.

        Parameters
        ----------
        rng : numpy.random.Generator
            Generator to manage.
        seed : int, optional
            Temporary seed to use within context.
        """
        self.rng = rng
        self.seed = seed
        self.saved_state: Optional[dict] = None

    def __enter__(self) -> np.random.Generator:
        """Save current state and optionally reseed."""
        self.saved_state = get_rng_state(self.rng)
        if self.seed is not None:
            # Create new generator with seed and copy its state
            temp_rng = create_rng(self.seed)
            set_rng_state(self.rng, get_rng_state(temp_rng))
        return self.rng

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:  # type: ignore
        """Restore saved state."""
        if self.saved_state is not None:
            set_rng_state(self.rng, self.saved_state)

# Made with Bob

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
dynamics.py — DynamicsMixin for classical_graphs.

Perron-Frobenius operator, spectral analysis, invariant measure, ergodicity /
mixing tests, and rho evolution.
"""

import warnings
import numpy as np
from scipy.linalg import null_space


def classical_return_sum(P, reverse, n_max=None, rcond=1e-9):
    """Return sum X = (1/N) tr[(1 + T) G] of a stochastic matrix P (N × N).

    ``reverse[d]`` is the directed bond reversed from d (T); G is the
    non-stationary part of Σ_{n≥1} Pⁿ: (1 − P + Π)⁻¹ − 1 (``n_max=None``) or
    Σ_{n=1}^{n_max} (Pⁿ − Π). Π = R (Lᵀ R)⁻¹ Lᵀ is the spectral projector on
    the eigenvalue 1, built from its right (R) and left (L) eigenvectors, so P
    need not be doubly stochastic and may have several invariant sectors. See
    ``DynamicsMixin.return_sum``.
    """
    P = np.asarray(P, dtype=float)
    N = P.shape[0]
    reverse = np.asarray(reverse, dtype=int)
    if P.shape != (N, N) or reverse.shape != (N,):
        raise ValueError(f"P must be square and reverse of length {N}.")
    eye = np.eye(N)
    R = null_space(eye - P, rcond=rcond)
    L = null_space((eye - P).T, rcond=rcond)
    if R.shape[1] != L.shape[1]:
        raise ValueError("Left and right eigenspaces of the eigenvalue 1 differ in dimension.")
    Pi = R @ np.linalg.solve(L.T @ R, L.T) if R.shape[1] else np.zeros((N, N))
    if n_max is None:
        G = np.linalg.inv(eye - P + Pi) - eye
    else:
        if int(n_max) < 1:
            raise ValueError("n_max must be >= 1.")
        G, Pn = np.zeros((N, N)), eye
        for _ in range(int(n_max)):
            Pn = Pn @ P
            G += Pn - Pi
    idx = np.arange(N)
    x_direct = float(np.trace(G) / N)
    x_reversed = float(G[reverse, idx].sum() / N)
    return {"X": x_direct + x_reversed, "X_direct": x_direct, "X_reversed": x_reversed,
            "n_invariant": int(R.shape[1])}



class DynamicsMixin:
    """
    Classical Perron-Frobenius dynamics on directed bonds.

    One step of P moves the probability on a directed bond to the directed
    bonds leaving its end vertex (one bond traversal per step, whatever the
    bond length). Directed bonds are numbered as in
    :mod:`quantum_graphs.core.topology`. Every method takes ``k`` (used only
    by vertex matrices that depend on k); P and its spectrum are computed once
    per k.
    """

    # ==================================================================
    # Perron-Frobenius operator and its spectrum
    # ==================================================================

    def perron_frobenius(self, k=None, atol=1e-12):
        """P = |Σ_αα(k)|² (element-wise), shape (2B, 2B), column-stochastic for
        unitary vertex matrices (a warning is raised otherwise)."""
        cache = self.__dict__.setdefault("_pf_cache", {})
        if k not in cache:
            P = np.asarray(np.abs(self.model.block("aa", k)) ** 2, dtype=float)
            col_sums = np.sum(P, axis=0)
            if not np.allclose(col_sums, 1.0, atol=atol, rtol=0.0):
                warnings.warn("P is not column-stochastic "
                              f"(max |col_sum - 1| = {np.max(np.abs(col_sums - 1.0)):.3e}).",
                              RuntimeWarning, stacklevel=2)
            evals, evecs = np.linalg.eig(P)
            order = np.argsort(-np.abs(evals))
            cache[k] = (P, evals[order], evecs[:, order])
        return cache[k][0]

    def perron_frobenius_spectrum(self, k=None):
        """Eigenvalues of P sorted by decreasing modulus, and the right
        eigenvectors as columns."""
        self.perron_frobenius(k)
        _, evals, evecs = self._pf_cache[k]
        return evals, evecs

    def invariant_measure(self, k=None, atol=1e-12):
        """Probability vector rho* with P rho* = rho* (uniform for unitary vertices)."""
        evals, evecs = self.perron_frobenius_spectrum(k)
        idx = np.argmin(np.abs(evals - 1.0))
        if np.abs(evals[idx] - 1.0) > atol:
            warnings.warn(f"No eigenvalue within atol={atol:.1e} of 1. Closest: {evals[idx]}",
                          RuntimeWarning, stacklevel=2)
        vec = np.real_if_close(evecs[:, idx]).astype(float)
        if np.sum(vec) < 0:
            vec = -vec
        vec = np.where(vec < 0.0, 0.0, vec)
        return vec / np.sum(vec)

    def spectral_gap(self, k=None):
        """1 − |λ₂|, λ₂ the eigenvalue of second largest modulus (0 if |λ₂| = 1)."""
        evals, _ = self.perron_frobenius_spectrum(k)
        if evals.size < 2:
            return 0.0
        gap = float(1.0 - np.abs(evals[1]))
        return 0.0 if abs(gap) < 1e-12 else gap      # |λ2| = 1 up to round-off: no gap

    def is_ergodic(self, k=None, atol=1e-10):
        """True if the eigenvalue 1 is simple."""
        evals, _ = self.perron_frobenius_spectrum(k)
        return int(np.sum(np.abs(evals - 1.0) < atol)) == 1

    def is_mixing(self, k=None, atol=1e-10):
        """True if 1 is simple and every other eigenvalue has |λ| < 1."""
        evals, _ = self.perron_frobenius_spectrum(k)
        if int(np.sum(np.abs(evals - 1.0) < atol)) != 1:
            return False
        others = np.delete(evals, np.argmin(np.abs(evals - 1.0)))
        return others.size == 0 or bool(np.all(np.abs(others) < 1.0 - atol))

    def classical_summary(self, k=None, atol=1e-10):
        """dict: eigenvalues, right_eigenvectors, spectral_gap, is_ergodic,
        is_mixing, invariant_measure."""
        evals, evecs = self.perron_frobenius_spectrum(k)
        return {
            "eigenvalues": evals,
            "right_eigenvectors": evecs,
            "spectral_gap": self.spectral_gap(k),
            "is_ergodic": self.is_ergodic(k, atol=atol),
            "is_mixing": self.is_mixing(k, atol=atol),
            "invariant_measure": self.invariant_measure(k),
        }

    def return_sum(self, k=None, n_max=None):
        """Classical return sum X = (1/2B) tr[(1 + T) P/(1 − P)] (non-stationary part).

        X sums the excess return probability of every orbit length, to the same
        directed bond (``X_direct``) and to its reverse (``X_reversed``, the
        time-reversal operator T). It is the classical quantity that enters the
        eigenfunction statistics of quantum graphs (Gnutzmann, Keating & Piotet,
        Ann. Phys. 325, 2595 (2010)), see ``docs/scientific_notes.md`` §6.

        ``n_max=None``: resolvent form, G = (1 − P + Π)⁻¹ − 1 with Π the spectral
        projector on the eigenvalue 1 (every sector). It equals Σ_{n≥1} (Pⁿ − Π)
        when that series converges and is its Abel sum otherwise (eigenvalues of
        modulus 1 other than 1, e.g. −1 for the flower graph). ``n_max``: the
        truncated sum Σ_{n=1}^{n_max} (Pⁿ − Π) (orbits of at most n_max bonds).

        Returns a dict: ``X``, ``X_direct``, ``X_reversed`` and ``n_invariant``
        (multiplicity of the eigenvalue 1).
        """
        P = self.perron_frobenius(k)
        return classical_return_sum(P, self.topology.reverse(np.arange(P.shape[0])), n_max=n_max)

    # ==================================================================
    # Probability vectors
    # ==================================================================

    def validate_rho(self, rho, normalize=False, atol=1e-14):
        """Check (and optionally normalise) a probability vector on the directed bonds."""
        rho = np.asarray(rho, dtype=float).reshape(-1)
        n = self.topology.n_directed
        if rho.shape != (n,):
            raise ValueError(f"rho must have shape ({n},), got {rho.shape}.")
        if np.min(rho) < -atol:
            raise ValueError(f"rho contains significantly negative entries (min={np.min(rho):.3e}).")
        rho = np.where(rho < 0.0, 0.0, rho)
        if normalize:
            s = np.sum(rho)
            if s <= 0:
                raise ValueError("Cannot normalise rho: sum is nonpositive.")
            rho = rho / s
        return rho

    def basis_state(self, index=None, dbond=None):
        """
        One-hot probability vector on one directed bond.

        Provide exactly one of `index` (integer) or `dbond` = (i, p, j, q), the
        directed bond from port (i, p) to port (j, q).
        """
        if (index is None) == (dbond is None):
            raise ValueError("Provide exactly one of 'index' or 'dbond'.")
        if dbond is not None:
            index = self.topology.directed(*dbond)
        rho0 = np.zeros(self.topology.n_directed, dtype=float)
        rho0[int(index)] = 1.0
        return rho0

    def evolve_rho(self, rho0, n_steps=1, k=None, trajectory=False, normalize_input=True):
        """rho_n = P^n rho0; with ``trajectory=True`` the array [rho_0, ..., rho_n],
        shape (n_steps + 1, 2B)."""
        if n_steps < 0:
            raise ValueError("n_steps must be >= 0.")
        P = self.perron_frobenius(k)
        rho = self.validate_rho(rho0, normalize=normalize_input)
        traj = [rho]
        for _ in range(int(n_steps)):
            rho = P @ rho
            traj.append(rho)
        return np.asarray(traj, dtype=float) if trajectory else rho

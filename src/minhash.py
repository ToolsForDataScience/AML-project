"""MinHash signatures and LSH banding for sets of integer elements (MMDS ch. 3).

Sets are stored in CSR form: the elements of set i are indices[indptr[i]:indptr[i+1]].
Element IDs must be non-negative integers below PRIME; here they are account
node IDs, so a set is the counterparties of one account.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse

# Mersenne prime 2^31 - 1. With a, b, x < PRIME, a*x + b < 2^63 fits in uint64.
PRIME = (1 << 31) - 1


@dataclass(frozen=True)
class Sets:
    indptr: np.ndarray
    indices: np.ndarray

    @property
    def n(self) -> int:
        return len(self.indptr) - 1

    def sizes(self) -> np.ndarray:
        return np.diff(self.indptr)

    @classmethod
    def from_pairs(cls, n: int, owner, element) -> "Sets":
        """Group (owner, element) pairs into n sets; duplicate pairs are dropped."""
        owner, element = np.asarray(owner, np.int64), np.asarray(element, np.int64)
        if len(element) and (element.min() < 0 or element.max() >= PRIME):
            raise ValueError(f"Elements must lie in [0, {PRIME})")
        width = int(element.max()) + 1 if len(element) else 1
        keys = np.unique(owner * width + element)
        owner, element = keys // width, keys % width
        indptr = np.concatenate([[0], np.cumsum(np.bincount(owner, minlength=n))])
        return cls(indptr, element)

    def take(self, ids) -> "Sets":
        """The sets with the given IDs, renumbered 0..len(ids)-1."""
        ids = np.asarray(ids, np.int64)
        starts, sizes = self.indptr[ids], self.sizes()[ids]
        offsets = np.repeat(starts - np.r_[0, np.cumsum(sizes)[:-1]], sizes)
        return Sets(np.r_[0, np.cumsum(sizes)], self.indices[np.arange(sizes.sum()) + offsets])

    def matrix(self) -> sparse.csr_matrix:
        """Binary set-membership matrix, one row per set."""
        width = int(self.indices.max()) + 1 if len(self.indices) else 1
        data = np.ones(len(self.indices), np.int32)
        return sparse.csr_matrix((data, self.indices, self.indptr), shape=(self.n, width))


def hash_parameters(num_perm: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Random (a, b) for h(x) = (a x + b) mod p, with a != 0."""
    rng = np.random.default_rng(seed)
    return (rng.integers(1, PRIME, num_perm, dtype=np.uint64),
            rng.integers(0, PRIME, num_perm, dtype=np.uint64))


def signatures(sets: Sets, num_perm: int = 128, seed: int = 0, chunk_entries: int = 1 << 22) -> np.ndarray:
    """MinHash signature matrix of shape (n, num_perm), dtype uint32.

    Each of the num_perm universal hash functions stands in for a random
    permutation of the element universe; the signature of a set is the minimum
    hash value over its elements. Hash functions are processed in chunks so the
    temporary (chunk x entries) matrix stays below chunk_entries values.
    Empty sets get PRIME in every row, so they never agree with a real set.
    """
    a, b = hash_parameters(num_perm, seed)
    x = sets.indices.astype(np.uint64)
    out = np.full((sets.n, num_perm), PRIME, np.uint32)
    nonempty = np.flatnonzero(sets.sizes() > 0)
    if not len(nonempty):
        return out
    step = max(1, chunk_entries // max(1, len(x)))
    for start in range(0, num_perm, step):
        hashed = (a[start:start + step, None] * x[None, :] + b[start:start + step, None]) % PRIME
        out[nonempty, start:start + step] = np.minimum.reduceat(hashed, sets.indptr[nonempty], axis=1).T
    return out


def candidate_probability(s, bands: int, rows: int):
    """P(a pair with Jaccard s shares at least one band) = 1 - (1 - s^r)^b."""
    return 1 - (1 - np.asarray(s, float) ** rows) ** bands


def choose_bands(num_perm: int, threshold: float, fn_weight: float = 0.5) -> tuple[int, int]:
    """Pick (bands, rows) with bands * rows <= num_perm for a target Jaccard threshold.

    Minimizes the weighted area of false positives below the threshold and
    false negatives above it under the S-curve, integrated numerically. The
    S-curve's steepest point is then close to (1/b)^(1/r).
    """
    if not 0 < threshold < 1:
        raise ValueError("threshold must be in (0, 1)")
    low, high = np.linspace(0, threshold, 401), np.linspace(threshold, 1, 401)
    best, best_cost = (1, num_perm), np.inf
    for rows in range(1, num_perm + 1):
        bands = num_perm // rows
        fp = np.trapezoid(candidate_probability(low, bands, rows), low)
        fn = np.trapezoid(1 - candidate_probability(high, bands, rows), high)
        cost = (1 - fn_weight) * fp + fn_weight * fn
        if cost < best_cost:
            best, best_cost = (bands, rows), cost
    return best


def band_keys(signature: np.ndarray, bands: int, rows: int) -> np.ndarray:
    """One uint64 bucket key per (set, band), shape (n, bands).

    The r signature values of a band are combined with a polynomial hash mod
    2^64. Unrelated bands can collide; such false candidates are removed by the
    exact Jaccard check afterwards.
    """
    if bands * rows > signature.shape[1]:
        raise ValueError("bands * rows exceeds the signature length")
    block = signature[:, :bands * rows].astype(np.uint64).reshape(len(signature), bands, rows)
    keys = np.zeros(block.shape[:2], np.uint64)
    with np.errstate(over="ignore"):
        for j in range(rows):
            keys = keys * np.uint64(0x100000001B3) + block[:, :, j] + np.uint64(1)
    return keys


def pairs_in_buckets(keys: np.ndarray, max_bucket: int | None = None) -> tuple[np.ndarray, np.ndarray, int]:
    """Candidate pairs (i < j) that share a bucket key, given keys of one band.

    Buckets larger than max_bucket are skipped and their number is returned,
    since a bucket of size s alone produces s(s-1)/2 pairs.
    """
    order = np.argsort(keys, kind="stable")
    sorted_keys = keys[order]
    starts = np.flatnonzero(np.r_[True, sorted_keys[1:] != sorted_keys[:-1]])
    sizes = np.diff(np.r_[starts, len(keys)])
    skipped = 0
    left, right = [], []
    for size in np.unique(sizes[sizes > 1]):
        if max_bucket is not None and size > max_bucket:
            skipped += int((sizes == size).sum())
            continue
        i, j = np.triu_indices(size, 1)
        first = starts[sizes == size][:, None]
        left.append(order[first + i].ravel())
        right.append(order[first + j].ravel())
    if not left:
        return np.empty(0, np.int64), np.empty(0, np.int64), skipped
    a, b = np.concatenate(left), np.concatenate(right)
    return np.minimum(a, b), np.maximum(a, b), skipped


def lsh_candidates(signature: np.ndarray, bands: int, rows: int,
                   max_bucket: int | None = None) -> tuple[np.ndarray, np.ndarray, int]:
    """Unique candidate pairs (row a < row b of the signature matrix) over all bands."""
    n = len(signature)
    keys = band_keys(signature, bands, rows)
    found, skipped = [np.empty(0, np.int64)], 0
    for band in range(bands):
        a, b, dropped = pairs_in_buckets(keys[:, band], max_bucket)
        found.append(a * n + b)
        skipped += dropped
    unique = np.unique(np.concatenate(found))
    return unique // n, unique % n, skipped


@dataclass(frozen=True)
class LshResult:
    """Verified pairs a < b (set IDs), their Jaccard and signature estimate, and candidate counts."""
    a: np.ndarray
    b: np.ndarray
    jaccard: np.ndarray
    estimate: np.ndarray
    candidates: int
    skipped_buckets: int


def similar_pairs(sets: Sets, threshold: float, num_perm: int, bands: int, rows: int, active=None,
                  seed: int = 0, max_bucket: int | None = None) -> LshResult:
    """Pairs of active sets with Jaccard >= threshold: MinHash, banding, then exact verification.

    Signatures are only computed for active sets, so memory grows with the
    number of active sets rather than the number of accounts.
    """
    ids = np.arange(sets.n) if active is None else np.flatnonzero(active)
    subset = sets.take(ids)
    signature = signatures(subset, num_perm, seed)
    a, b, skipped = lsh_candidates(signature, bands, rows, max_bucket)
    similarity = jaccard(subset, a, b)
    keep = similarity >= threshold
    a, b = a[keep], b[keep]
    return LshResult(ids[a], ids[b], similarity[keep], estimated_jaccard(signature, a, b),
                     len(keep), skipped)


def jaccard(sets: Sets, a, b, matrix: sparse.csr_matrix | None = None) -> np.ndarray:
    """Exact Jaccard similarity of the set pairs (a[k], b[k])."""
    a, b = np.asarray(a, np.int64), np.asarray(b, np.int64)
    if not len(a):
        return np.empty(0)
    matrix = sets.matrix() if matrix is None else matrix
    intersection = np.asarray(matrix[a].multiply(matrix[b]).sum(axis=1)).ravel()
    sizes = sets.sizes()
    union = sizes[a] + sizes[b] - intersection
    return np.divide(intersection, union, out=np.zeros(len(a)), where=union > 0)


def estimated_jaccard(signature: np.ndarray, a, b) -> np.ndarray:
    """Share of signature rows on which the two sets agree."""
    return (signature[a] == signature[b]).mean(axis=1)


def exact_pairs(sets: Sets, threshold: float, active=None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """All pairs i < j with Jaccard >= threshold, via the sparse product X X^T.

    The product only touches pairs that share an element, so its cost is the
    sum over elements of (number of sets containing it)^2. That is small for
    sparse transaction sets but quadratic for a popular counterparty.
    """
    matrix = sets.matrix()
    if active is not None:
        keep = np.zeros(sets.n)
        keep[np.flatnonzero(active)] = 1
        matrix = sparse.diags(keep).dot(matrix).tocsr()
        matrix.eliminate_zeros()
    product = sparse.triu(matrix @ matrix.T, k=1).tocoo()
    sizes = sets.sizes()
    union = sizes[product.row] + sizes[product.col] - product.data
    similarity = product.data / union
    keep = similarity >= threshold
    return product.row[keep].astype(np.int64), product.col[keep].astype(np.int64), similarity[keep]

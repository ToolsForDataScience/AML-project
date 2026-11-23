"""Check MinHash estimates, the S-curve, band choice and exact pairs."""
from itertools import combinations
import unittest

import numpy as np

from src.minhash import (Sets, band_keys, candidate_probability, choose_bands, estimated_jaccard, exact_pairs,
                         jaccard, lsh_candidates, pairs_in_buckets, signatures, similar_pairs)


def random_pairs(count: int, seed: int = 0) -> tuple[Sets, np.ndarray]:
    """Sets 2i and 2i+1 share a random number of elements out of a large universe."""
    rng = np.random.default_rng(seed)
    owners, elements = [], []
    for i in range(count):
        size = rng.integers(5, 60)
        shared = rng.choice(10**6, rng.integers(0, size + 1), replace=False)
        for owner in (2 * i, 2 * i + 1):
            own = np.r_[shared, rng.choice(10**6, size - len(shared))]
            owners += [owner] * len(own)
            elements += own.tolist()
    sets = Sets.from_pairs(2 * count, owners, elements)
    return sets, np.arange(0, 2 * count, 2)


class MinHashTests(unittest.TestCase):
    def test_sets_drop_duplicates_and_keep_empty_rows(self):
        sets = Sets.from_pairs(4, [0, 0, 0, 2], [5, 3, 5, 7])
        self.assertEqual(sets.sizes().tolist(), [2, 0, 1, 0])
        self.assertEqual(sets.indices.tolist(), [3, 5, 7])

    def test_jaccard_matches_python_sets(self):
        sets = Sets.from_pairs(3, [0, 0, 0, 1, 1, 2], [1, 2, 3, 2, 3, 9])
        np.testing.assert_allclose(jaccard(sets, [0, 0, 1], [1, 2, 2]), [2 / 3, 0, 0])

    def test_identical_sets_have_identical_signatures(self):
        sets = Sets.from_pairs(3, [0, 0, 1, 1, 2], [4, 8, 8, 4, 4])
        signature = signatures(sets, 64)
        np.testing.assert_array_equal(signature[0], signature[1])
        self.assertLess(estimated_jaccard(signature, [0], [2])[0], 1)

    def test_signature_is_minimum_hash_and_chunking_does_not_matter(self):
        sets, _ = random_pairs(50)
        np.testing.assert_array_equal(signatures(sets, 40, seed=3), signatures(sets, 40, seed=3, chunk_entries=1))

    def test_estimate_error_shrinks_with_signature_length(self):
        sets, a = random_pairs(1500)
        exact = jaccard(sets, a, a + 1)
        errors = [np.abs(estimated_jaccard(signatures(sets, k), a, a + 1) - exact).mean() for k in (16, 256)]
        # Standard error is sqrt(J(1-J)/k), so 16x more rows gives about 4x less error.
        self.assertLess(errors[1], errors[0] / 3)
        self.assertLess(errors[1], 0.02)

    def test_lsh_follows_the_s_curve(self):
        sets, a = random_pairs(3000, seed=1)
        exact = jaccard(sets, a, a + 1)
        found = set(zip(*(x.tolist() for x in lsh_candidates(signatures(sets, 128), 42, 3)[:2])))
        hit = np.array([(i, i + 1) in found for i in a])
        for low in (0.1, 0.2, 0.3, 0.4):
            inside = (exact >= low) & (exact < low + 0.1)
            self.assertAlmostEqual(hit[inside].mean(), candidate_probability(exact[inside], 42, 3).mean(),
                                   delta=0.08)

    def test_choose_bands(self):
        for threshold in (0.3, 0.5, 0.8):
            bands, rows = choose_bands(128, threshold)
            self.assertLessEqual(bands * rows, 128)
            self.assertAlmostEqual((1 / bands) ** (1 / rows), threshold, delta=0.06)
        self.assertEqual(choose_bands(128, 0.3), (42, 3))

    def test_buckets_give_all_pairs_once_and_respect_cap(self):
        keys = np.array([7, 1, 7, 7, 2, 1], np.uint64)
        a, b, skipped = pairs_in_buckets(keys)
        self.assertEqual(sorted(zip(a.tolist(), b.tolist())), [(0, 2), (0, 3), (1, 5), (2, 3)])
        self.assertEqual(skipped, 0)
        a, b, skipped = pairs_in_buckets(keys, max_bucket=2)
        self.assertEqual(list(zip(a.tolist(), b.tolist())), [(1, 5)])
        self.assertEqual(skipped, 1)

    def test_band_keys_agree_only_on_equal_bands(self):
        # Buckets are formed per band, so equal keys in different bands are harmless.
        signature = np.array([[1, 2, 3, 4], [1, 2, 9, 9], [2, 1, 3, 4]], np.uint32)
        keys = band_keys(signature, 2, 2)
        self.assertEqual(keys[0, 0], keys[1, 0])
        self.assertNotEqual(keys[0, 1], keys[1, 1])
        self.assertNotEqual(keys[0, 0], keys[2, 0])
        self.assertEqual(keys[0, 1], keys[2, 1])

    def test_take_keeps_selected_sets(self):
        sets = Sets.from_pairs(4, [0, 1, 1, 3, 3, 3], [9, 4, 5, 1, 2, 3])
        subset = sets.take([3, 1])
        self.assertEqual(subset.sizes().tolist(), [3, 2])
        self.assertEqual(subset.indices.tolist(), [1, 2, 3, 4, 5])

    def test_similar_pairs_skip_inactive_sets_and_verify(self):
        sets = Sets.from_pairs(4, [0, 0, 1, 1, 2, 2, 3, 3], [5, 6, 5, 6, 5, 6, 5, 7])
        result = similar_pairs(sets, 0.5, 32, 16, 2, active=[True, False, True, True])
        self.assertEqual(list(zip(result.a.tolist(), result.b.tolist())), [(0, 2)])
        self.assertEqual(result.jaccard.tolist(), [1.0])
        self.assertEqual(result.estimate.tolist(), [1.0])

    def test_exact_pairs_match_brute_force(self):
        rng = np.random.default_rng(2)
        owners = rng.integers(0, 60, 400)
        sets = Sets.from_pairs(60, owners, rng.integers(0, 40, 400))
        active = sets.sizes() >= 3
        a, b, similarity = exact_pairs(sets, 0.2, active)
        members = [set(sets.indices[sets.indptr[i]:sets.indptr[i + 1]].tolist()) for i in range(60)]
        expected = {(i, j) for i, j in combinations(np.flatnonzero(active).tolist(), 2)
                    if len(members[i] & members[j]) / len(members[i] | members[j]) >= 0.2}
        self.assertEqual(set(zip(a.tolist(), b.tolist())), expected)
        np.testing.assert_allclose(similarity, jaccard(sets, a, b))


if __name__ == "__main__":
    unittest.main()

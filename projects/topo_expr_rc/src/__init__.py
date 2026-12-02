"""Cascade-CRC core mathematical operators and benchmark hygiene utilities."""

from .hygiene import filter_garcia_pdb_unseen, assert_group_disjoint
from .operators import (
    serial_log_cascade_score,
    serial_log_cascade_grad,
    equal_coverage_global_threshold,
    min_support_for_binomial_ltt,
    exact_binomial_fixed_seq_ltt,
    estimate_cluster_icc,
    cluster_beta_binomial_fixed_seq_ltt,
    length_normalized_pairwise_win_rate,
    clipped_hajek_ipw,
)

__all__ = [
    "filter_garcia_pdb_unseen",
    "assert_group_disjoint",
    "serial_log_cascade_score",
    "serial_log_cascade_grad",
    "equal_coverage_global_threshold",
    "min_support_for_binomial_ltt",
    "exact_binomial_fixed_seq_ltt",
    "estimate_cluster_icc",
    "cluster_beta_binomial_fixed_seq_ltt",
    "length_normalized_pairwise_win_rate",
    "clipped_hajek_ipw",
]

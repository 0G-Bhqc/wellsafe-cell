"""WellSafe-Cell core mathematical operators and data hygiene utilities."""

from .hygiene import strip_cls_marker, filter_tahoe_samples, assert_well_disjoint
from .operators import (
    oracle_ceiling_corr,
    same_well_corr_random_effects,
    same_well_corr_centered_anova,
    is_super_ceiling_random_effects,
    is_super_ceiling_centered_anova,
    floor_project,
    right_continuous_fdp_envelope,
    envelope_weighted_crc_select,
    clip_weights_with_ess,
    make_semi_synthetic_dmso_oracle,
)

__all__ = [
    "strip_cls_marker",
    "filter_tahoe_samples",
    "assert_well_disjoint",
    "oracle_ceiling_corr",
    "same_well_corr_random_effects",
    "same_well_corr_centered_anova",
    "is_super_ceiling_random_effects",
    "is_super_ceiling_centered_anova",
    "floor_project",
    "right_continuous_fdp_envelope",
    "envelope_weighted_crc_select",
    "clip_weights_with_ess",
    "make_semi_synthetic_dmso_oracle",
]

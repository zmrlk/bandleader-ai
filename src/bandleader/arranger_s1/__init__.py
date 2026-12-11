"""8-Family Orchestral Arranger Brain (`arranger_s1`) — System 1 v4.

Public API shared with Global Functional Ear and the Multi-Articulation SINE Orchestrator.
"""

from bandleader.arranger_s1.feature_mask import (
    DECODE_PRIORITY,
    FEATURE_DIM,
    WINDOW_BARS,
    CausalFeatureBuffer,
    compute_family_logit_masks,
    decode_joint_ensemble_intent,
)
from bandleader.arranger_s1.router import (
    DEFAULT_TCN_MODEL_DIR,
    HEAD_SLICES,
    TOTAL_LOGITS,
    CausalTCNArranger,
    RuleBaselineArranger,
    arrange_bars,
)
from bandleader.arranger_s1.schema import (
    FAMILY_ROLE_SPECS,
    FAMILY_ROLES,
    BarEarContext,
    CC11ArcTarget,
    EnsembleIntent,
    EnsembleInteraction,
    ProfileName,
    RoleSpec,
    SelfBandState,
    VocalContour,
    get_role_spec,
)
from bandleader.music_kernel.rhythm_grid import ORCHESTRA_FAMILIES, OrchestraFamily

__all__ = [
    "BarEarContext",
    "CC11ArcTarget",
    "CausalFeatureBuffer",
    "CausalTCNArranger",
    "DECODE_PRIORITY",
    "DEFAULT_TCN_MODEL_DIR",
    "EnsembleIntent",
    "EnsembleInteraction",
    "FAMILY_ROLES",
    "FAMILY_ROLE_SPECS",
    "FEATURE_DIM",
    "HEAD_SLICES",
    "ORCHESTRA_FAMILIES",
    "OrchestraFamily",
    "ProfileName",
    "RoleSpec",
    "RuleBaselineArranger",
    "SelfBandState",
    "TOTAL_LOGITS",
    "VocalContour",
    "WINDOW_BARS",
    "arrange_bars",
    "compute_family_logit_masks",
    "decode_joint_ensemble_intent",
    "get_role_spec",
]

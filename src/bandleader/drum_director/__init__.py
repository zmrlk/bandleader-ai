"""Autonomous Drum Director package (AI Ear v2 -> Decision Model -> Rudiment Engine -> SFZ)."""

from bandleader.drum_director.director_qwen import (
    SectionPlan,
    direct_track_with_qwen4,
    expand_section_plans_to_bars,
    parse_and_validate_section_plans,
    unload_ollama_model,
)
from bandleader.drum_director.ear_v2 import (
    FORBIDDEN_MODULES,
    BarDramaturgy,
    DramaturgyMap,
    SectionSummary,
    analyze_drumless_backing,
    build_drumless_mix,
    check_forbidden_imports,
)
from bandleader.drum_director.percussion_sfz import (
    MultiKitPercussionRenderer,
    limit_true_peak,
    measure_true_peak_dbtp,
    mix_drums_with_backing,
    write_wav_24bit,
)
from bandleader.drum_director.rudiment_engine import (
    ALLOWED_FILLS,
    ALLOWED_MODES,
    BarDecision,
    DrumHit,
    enforce_hand_physics,
    generate_baseline_fsm_decisions,
    generate_drum_performance,
    load_decisions_json,
    save_decisions_json,
    validate_decisions,
)

__all__ = [
    "ALLOWED_FILLS",
    "ALLOWED_MODES",
    "FORBIDDEN_MODULES",
    "BarDecision",
    "BarDramaturgy",
    "DramaturgyMap",
    "DrumHit",
    "MultiKitPercussionRenderer",
    "SectionPlan",
    "SectionSummary",
    "analyze_drumless_backing",
    "build_drumless_mix",
    "check_forbidden_imports",
    "direct_track_with_qwen4",
    "enforce_hand_physics",
    "expand_section_plans_to_bars",
    "generate_baseline_fsm_decisions",
    "generate_drum_performance",
    "limit_true_peak",
    "load_decisions_json",
    "measure_true_peak_dbtp",
    "mix_drums_with_backing",
    "parse_and_validate_section_plans",
    "save_decisions_json",
    "unload_ollama_model",
    "validate_decisions",
    "write_wav_24bit",
]

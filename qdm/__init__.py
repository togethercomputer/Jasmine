"""quality-decision-model: contract, probabilities, and calibration for a Jev-style decision model.

Standard library only. The decision contract is byte-compatible with togethercomputer/tev1
so data and endpoints built there work here unchanged.
"""

from qdm.contract import SYSTEM, LABELS, KINDS, validate_record, messages, request_body
from qdm.probs import letter_distribution, expected_score
from qdm.calibration import fit_temperature, apply_temperature, brier, nll, ece, reliability

__all__ = [
    "SYSTEM", "LABELS", "KINDS", "validate_record", "messages", "request_body",
    "letter_distribution", "expected_score",
    "fit_temperature", "apply_temperature", "brier", "nll", "ece", "reliability",
]

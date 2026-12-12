"""sonarlake: lakebed side-scan sonar inference toolkit (stdlib only)."""

from .model import SonarModel, CLASSES
from .devices import DeviceRegistry
from .survey import (
    Cell, Sector, SurveyLine, UNKNOWN,
    infer_batch, infer_single, surviving_score,
    evaluate_eligibility, clip_no_evidence_zone,
    confidence_patches, confident_fraction,
)

__all__ = [
    "SonarModel", "CLASSES", "DeviceRegistry",
    "Cell", "Sector", "SurveyLine", "UNKNOWN",
    "infer_batch", "infer_single", "surviving_score",
    "evaluate_eligibility", "clip_no_evidence_zone",
    "confidence_patches", "confident_fraction",
]

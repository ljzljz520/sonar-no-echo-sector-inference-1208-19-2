"""sonarlake: lakebed side-scan sonar inference toolkit (stdlib only)."""

from .model import SonarModel, CLASSES
from .devices import DeviceRegistry
from .survey import (
    Cell, Sector, SurveyLine, UNKNOWN,
    infer_batch, infer_single, surviving_score,
    evaluate_eligibility, clip_no_evidence_zone,
    confidence_patches, confident_fraction,
)
from .review import (
    Delivery, SectionLine, Sounding, SegmentReview, MissingBoundary,
    RELEASE, RETURN, MIN_SUPPORT,
    review_line, review_delivery, check_against_sounding_sheet,
    load_acceptance_survey, load_sounding_sheet,
    build_intersection_tables, generate_intersection_points,
    collate_intersections, collate_intersections_pool,
)

__all__ = [
    "SonarModel", "CLASSES", "DeviceRegistry",
    "Cell", "Sector", "SurveyLine", "UNKNOWN",
    "infer_batch", "infer_single", "surviving_score",
    "evaluate_eligibility", "clip_no_evidence_zone",
    "confidence_patches", "confident_fraction",
    "Delivery", "SectionLine", "Sounding", "SegmentReview", "MissingBoundary",
    "RELEASE", "RETURN", "MIN_SUPPORT",
    "review_line", "review_delivery", "check_against_sounding_sheet",
    "load_acceptance_survey", "load_sounding_sheet",
    "build_intersection_tables", "generate_intersection_points",
    "collate_intersections", "collate_intersections_pool",
]

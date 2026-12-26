"""闪测引擎包导出（整合原有批量/YOLO/模板匹配与精密 Homography + RANSAC 测量）。"""

from .flash_analyzer import DEFAULT_FEATURE_ROLES, FlashAnalyzer, ToleranceSpec, WorkpieceResult, MeasureItemResult
from .task_manager import save_task_recipe, load_task_recipe
from .yolo_inspector import YOLODefectInspector, YOLODetection
from .ng_dimension_analyzer import NGDimensionAnalyzer, NGAnalysisResult
from .metrology_engine import MetrologyConfig, MetrologyEngine
from .caliper import (
    CaliperMeasurementResult,
    CaliperROI,
    CaliperType,
    EdgePolarity,
    EdgeSelection,
    FixturePose,
    measure_caliper,
)
from .virtual_geometry import (
    GeometryElement,
    VirtualConstructType,
    VirtualFeatureResult,
    VirtualFeatureSpec,
    resolve_virtual_features,
)
from .gdt_evaluator import (
    DatumConfig,
    GDTFeatureSpec,
    GDTMetricType,
    GDTResult,
    evaluate_gdt_specs,
)
from .dxf_programmer import (
    DXFProgramProposal,
    DeviationMapResult,
    DeviationSample,
    align_dxf_entities,
    auto_align_dxf_to_contour,
    compute_contour_deviation_map,
    create_caliper_from_dxf_entity,
    deviation_error_to_rgb,
    hit_test_dxf_entity,
)
from .tolerance import (
    FeatureResult,
    MeasurementRecord,
    MeasurementStatus,
    ToleranceEvaluator,
    ToleranceSpecExt,
)

__all__ = [
    "DEFAULT_FEATURE_ROLES",
    "FlashAnalyzer",
    "ToleranceSpec",
    "WorkpieceResult",
    "MeasureItemResult",
    "save_task_recipe",
    "load_task_recipe",
    "YOLODefectInspector",
    "YOLODetection",
    "NGDimensionAnalyzer",
    "NGAnalysisResult",
    "MetrologyConfig",
    "MetrologyEngine",
    "CaliperMeasurementResult",
    "CaliperROI",
    "CaliperType",
    "EdgePolarity",
    "EdgeSelection",
    "FixturePose",
    "measure_caliper",
    "GeometryElement",
    "VirtualConstructType",
    "VirtualFeatureResult",
    "VirtualFeatureSpec",
    "resolve_virtual_features",
    "DatumConfig",
    "GDTFeatureSpec",
    "GDTMetricType",
    "GDTResult",
    "evaluate_gdt_specs",
    "DXFProgramProposal",
    "DeviationMapResult",
    "DeviationSample",
    "align_dxf_entities",
    "auto_align_dxf_to_contour",
    "compute_contour_deviation_map",
    "create_caliper_from_dxf_entity",
    "deviation_error_to_rgb",
    "hit_test_dxf_entity",
    "FeatureResult",
    "MeasurementRecord",
    "MeasurementStatus",
    "ToleranceEvaluator",
    "ToleranceSpecExt",
]

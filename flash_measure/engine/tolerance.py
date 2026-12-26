"""Tolerance management and OK / NG / ERROR evaluation."""

from dataclasses import dataclass, field
from enum import Enum
import math
from typing import Any, Dict, List, Optional


class MeasurementStatus(str, Enum):
    OK = "OK"
    NG = "NG"
    MEASURED = "MEASURED"
    UNCONFIGURED = "UNCONFIGURED"
    ERROR = "ERROR"
    CALIBRATION_REQUIRED = "CALIBRATION_REQUIRED"
    IMAGE_ERROR = "IMAGE_ERROR"


@dataclass
class ToleranceSpecExt:
    feature_name: str
    nominal_mm: float
    upper_deviation_mm: float
    lower_deviation_mm: float
    unit: str = "mm"

    @property
    def lsl(self) -> float:
        return self.nominal_mm + self.lower_deviation_mm

    @property
    def usl(self) -> float:
        return self.nominal_mm + self.upper_deviation_mm

    def is_valid(self) -> bool:
        return (
            math.isfinite(self.nominal_mm)
            and math.isfinite(self.upper_deviation_mm)
            and math.isfinite(self.lower_deviation_mm)
            and math.isfinite(self.lsl)
            and math.isfinite(self.usl)
            and self.lsl <= self.usl
        )

    def evaluate(self, measured_value: Optional[float]) -> MeasurementStatus:
        if measured_value is None or not math.isfinite(measured_value):
            return MeasurementStatus.ERROR
        if not self.is_valid():
            return MeasurementStatus.UNCONFIGURED
        return MeasurementStatus.OK if self.lsl <= measured_value <= self.usl else MeasurementStatus.NG


@dataclass
class FeatureResult:
    feature_name: str
    pixel_value: Optional[float]
    physical_value_mm: Optional[float]
    nominal_mm: Optional[float]
    upper_deviation_mm: Optional[float]
    lower_deviation_mm: Optional[float]
    lsl_mm: Optional[float]
    usl_mm: Optional[float]
    actual_deviation_mm: Optional[float]
    status: MeasurementStatus
    fit_residual_mm: Optional[float]
    unit: str = "mm"
    message: str = ""
    role: str = "required"


@dataclass
class MeasurementRecord:
    measurement_id: int
    timestamp: str
    camera_name: str
    part_type: str
    overall_status: MeasurementStatus
    elapsed_ms: float
    features: List[FeatureResult] = field(default_factory=list)
    error_message: str = ""
    overlay_data: Dict[str, Any] = field(default_factory=dict)


DEFAULT_RECT_TOLERANCES: Dict[str, ToleranceSpecExt] = {
    "length_mm": ToleranceSpecExt("length_mm", 60.00, 0.15, -0.15),
    "width_mm": ToleranceSpecExt("width_mm", 40.00, 0.15, -0.15),
    "hole_1_diameter_mm": ToleranceSpecExt("hole_1_diameter_mm", 8.00, 0.10, -0.10),
    "hole_2_diameter_mm": ToleranceSpecExt("hole_2_diameter_mm", 10.00, 0.10, -0.10),
    "hole_3_diameter_mm": ToleranceSpecExt("hole_3_diameter_mm", 6.00, 0.10, -0.10),
    "hole_1_2_distance_mm": ToleranceSpecExt("hole_1_2_distance_mm", float((30.0**2 + 2.0**2) ** 0.5), 0.15, -0.15),
}

DEFAULT_FLANGE_TOLERANCES: Dict[str, ToleranceSpecExt] = {
    "outer_diameter_mm": ToleranceSpecExt("outer_diameter_mm", 56.00, 0.15, -0.15),
    "inner_diameter_mm": ToleranceSpecExt("inner_diameter_mm", 24.00, 0.10, -0.10),
    "concentricity_mm": ToleranceSpecExt("concentricity_mm", 0.00, 0.15, 0.00),
    "mount_1_diameter_mm": ToleranceSpecExt("mount_1_diameter_mm", 6.00, 0.10, -0.10),
    "mount_2_diameter_mm": ToleranceSpecExt("mount_2_diameter_mm", 5.00, 0.10, -0.10),
    "mount_3_diameter_mm": ToleranceSpecExt("mount_3_diameter_mm", 7.00, 0.10, -0.10),
}


class ToleranceEvaluator:
    def __init__(
        self,
        specs: Optional[Dict[str, ToleranceSpecExt]] = None,
        feature_roles: Optional[Dict[str, str]] = None,
    ) -> None:
        self.specs = specs if specs is not None else {}
        self.feature_roles = dict(feature_roles) if feature_roles is not None else {}

    def evaluate_feature(
        self, feature_name: str, physical_value: Optional[float],
        pixel_value: Optional[float] = None, fit_residual_mm: Optional[float] = None, message: str = "",
    ) -> FeatureResult:
        role = self.feature_roles.get(feature_name, "required")
        if physical_value is None or not math.isfinite(physical_value):
            spec = self.specs.get(feature_name)
            if spec is not None and spec.is_valid():
                nom, udev, ldev, lsl_v, usl_v, unit = (
                    spec.nominal_mm, spec.upper_deviation_mm, spec.lower_deviation_mm,
                    spec.lsl, spec.usl, spec.unit,
                )
            else:
                nom, udev, ldev, lsl_v, usl_v, unit = None, None, None, None, None, "mm"
            return FeatureResult(
                feature_name=feature_name, pixel_value=pixel_value, physical_value_mm=None,
                nominal_mm=nom, upper_deviation_mm=udev, lower_deviation_mm=ldev,
                lsl_mm=lsl_v, usl_mm=usl_v, actual_deviation_mm=None,
                status=MeasurementStatus.ERROR, fit_residual_mm=fit_residual_mm,
                unit=unit, message=message, role=role,
            )

        spec = self.specs.get(feature_name)
        if spec is None or not spec.is_valid():
            reason = "未配置公差" if spec is None else "公差上下限无效"
            return FeatureResult(
                feature_name=feature_name, pixel_value=pixel_value, physical_value_mm=float(physical_value),
                nominal_mm=None, upper_deviation_mm=None, lower_deviation_mm=None,
                lsl_mm=None, usl_mm=None, actual_deviation_mm=None,
                status=MeasurementStatus.UNCONFIGURED, fit_residual_mm=fit_residual_mm,
                unit="mm", message=message or reason, role=role,
            )

        status = spec.evaluate(physical_value)
        dev = float(physical_value) - spec.nominal_mm
        return FeatureResult(
            feature_name=feature_name, pixel_value=pixel_value, physical_value_mm=float(physical_value),
            nominal_mm=spec.nominal_mm, upper_deviation_mm=spec.upper_deviation_mm,
            lower_deviation_mm=spec.lower_deviation_mm, lsl_mm=spec.lsl, usl_mm=spec.usl,
            actual_deviation_mm=dev, status=status, fit_residual_mm=fit_residual_mm,
            unit=spec.unit, message=message, role=role,
        )

    @staticmethod
    def aggregate_overall_status(features: List[FeatureResult]) -> MeasurementStatus:
        if not features:
            return MeasurementStatus.ERROR
        required = [f for f in features if f.role != "auxiliary"]
        if any(f.status == MeasurementStatus.ERROR for f in features):
            return MeasurementStatus.ERROR
        if any(f.status == MeasurementStatus.CALIBRATION_REQUIRED for f in features):
            return MeasurementStatus.CALIBRATION_REQUIRED
        if any(f.status == MeasurementStatus.IMAGE_ERROR for f in features):
            return MeasurementStatus.IMAGE_ERROR
        if not required:
            return MeasurementStatus.UNCONFIGURED
        if any(f.status == MeasurementStatus.NG for f in required):
            return MeasurementStatus.NG
        if any(f.status == MeasurementStatus.UNCONFIGURED for f in required):
            return MeasurementStatus.UNCONFIGURED
        if any(f.status == MeasurementStatus.MEASURED for f in required):
            return MeasurementStatus.MEASURED
        if all(f.status == MeasurementStatus.OK for f in required):
            return MeasurementStatus.OK
        return MeasurementStatus.UNCONFIGURED

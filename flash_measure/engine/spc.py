"""SPC 过程能力统计引擎：计算均值、样本标准差、极差、Cp、Cpk 及 ±3σ 控制限。"""

from dataclasses import dataclass
from typing import List, Optional, Sequence

import numpy as np


@dataclass(frozen=True)
class SPCMetrics:
    """Statistical Process Control metrics for one measured feature series."""

    count: int
    mean: float
    std: float
    range_val: float
    min_val: float
    max_val: float
    ucl: float
    lcl: float
    lsl: Optional[float] = None
    usl: Optional[float] = None
    cp: Optional[float] = None
    cpk: Optional[float] = None
    out_of_control_indices: List[int] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.out_of_control_indices is None:
            object.__setattr__(self, "out_of_control_indices", [])


def compute_spc_metrics(
    values: Sequence[float],
    lsl: Optional[float] = None,
    usl: Optional[float] = None,
) -> Optional[SPCMetrics]:
    """Compute SPC mean, sample std (ddof=1 when n>=2), UCL/LCL (±3σ), and Cp/Cpk."""
    clean = [float(v) for v in values if v is not None and np.isfinite(v)]
    if not clean:
        return None

    arr = np.asarray(clean, dtype=np.float64)
    n = len(arr)
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if n >= 2 else 0.0
    r_val = float(np.max(arr) - np.min(arr))
    ucl = mean + 3.0 * std
    lcl = mean - 3.0 * std

    cp: Optional[float] = None
    cpk: Optional[float] = None
    if lsl is not None and usl is not None and usl > lsl and std > 1e-12:
        cp = float((usl - lsl) / (6.0 * std))
        cpu = float((usl - mean) / (3.0 * std))
        cpl = float((mean - lsl) / (3.0 * std))
        cpk = float(min(cpu, cpl))

    ooc = [
        idx
        for idx, v in enumerate(clean)
        if (v > ucl or v < lcl) or (usl is not None and v > usl) or (lsl is not None and v < lsl)
    ]
    return SPCMetrics(
        count=n,
        mean=mean,
        std=std,
        range_val=r_val,
        min_val=float(np.min(arr)),
        max_val=float(np.max(arr)),
        ucl=ucl,
        lcl=lcl,
        lsl=lsl,
        usl=usl,
        cp=cp,
        cpk=cpk,
        out_of_control_indices=ooc,
    )

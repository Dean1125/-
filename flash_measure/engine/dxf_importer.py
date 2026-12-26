"""纯 Python 零依赖 ASCII DXF 工程图纸解析器：支持 LINE / CIRCLE / ARC / LWPOLYLINE。"""

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple


@dataclass(frozen=True)
class DXFEntity:
    """Normalized 2D CAD entity in physical mm coordinates."""

    kind: str  # "line" | "circle" | "arc" | "polyline"
    points: Tuple[Tuple[float, float], ...] = ()
    center: Tuple[float, float] = (0.0, 0.0)
    radius: float = 0.0
    start_angle_deg: float = 0.0
    end_angle_deg: float = 360.0
    closed: bool = False


def parse_dxf_file(path: str | Path) -> List[DXFEntity]:
    """Parse standard ASCII DXF ENTITIES section into normalized 2D DXFEntity objects."""
    lines = Path(path).read_text(encoding="utf-8", errors="ignore").splitlines()
    pairs: List[Tuple[int, str]] = []
    i = 0
    while i + 1 < len(lines):
        try:
            code = int(lines[i].strip())
        except ValueError:
            i += 2
            continue
        pairs.append((code, lines[i + 1].strip()))
        i += 2

    # Locate ENTITIES section
    in_entities = False
    entities: List[DXFEntity] = []
    cur_type: str = ""
    cur_data: Dict[int, List[str]] = {}

    def _flush() -> None:
        if not cur_type:
            return
        if cur_type == "LINE":
            x1 = float(cur_data.get(10, ["0"])[0])
            y1 = float(cur_data.get(20, ["0"])[0])
            x2 = float(cur_data.get(11, ["0"])[0])
            y2 = float(cur_data.get(21, ["0"])[0])
            entities.append(DXFEntity(kind="line", points=((x1, y1), (x2, y2))))
        elif cur_type == "CIRCLE":
            cx = float(cur_data.get(10, ["0"])[0])
            cy = float(cur_data.get(20, ["0"])[0])
            r = float(cur_data.get(40, ["0"])[0])
            if r > 0:
                entities.append(DXFEntity(kind="circle", center=(cx, cy), radius=r, closed=True))
        elif cur_type == "ARC":
            cx = float(cur_data.get(10, ["0"])[0])
            cy = float(cur_data.get(20, ["0"])[0])
            r = float(cur_data.get(40, ["0"])[0])
            a1 = float(cur_data.get(50, ["0"])[0])
            a2 = float(cur_data.get(51, ["360"])[0])
            if a2 < a1:
                a2 += 360.0
            steps = max(12, int(abs(a2 - a1) / 5.0))
            pts = tuple(
                (cx + r * math.cos(math.radians(a1 + (a2 - a1) * k / steps)),
                 cy + r * math.sin(math.radians(a1 + (a2 - a1) * k / steps)))
                for k in range(steps + 1)
            )
            if r > 0:
                entities.append(
                    DXFEntity(
                        kind="polyline",
                        points=pts,
                        center=(cx, cy),
                        radius=r,
                        start_angle_deg=a1,
                        end_angle_deg=a2,
                        closed=False,
                    )
                )
        elif cur_type == "LWPOLYLINE":
            xs = [float(v) for v in cur_data.get(10, [])]
            ys = [float(v) for v in cur_data.get(20, [])]
            flags = int(float(cur_data.get(70, ["0"])[0]))
            pts = tuple(zip(xs, ys))
            if len(pts) >= 2:
                entities.append(DXFEntity(kind="polyline", points=pts, closed=bool(flags & 1)))

    idx = 0
    while idx < len(pairs):
        code, val = pairs[idx]
        if code == 0 and val == "SECTION":
            if idx + 1 < len(pairs) and pairs[idx + 1] == (2, "ENTITIES"):
                in_entities = True
                idx += 2
                continue
        if in_entities:
            if code == 0 and val == "ENDSEC":
                _flush()
                break
            if code == 0:
                _flush()
                cur_type = val
                cur_data = {}
            else:
                cur_data.setdefault(code, []).append(val)
        idx += 1

    return entities

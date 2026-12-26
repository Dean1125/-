"""SPC 实时趋势图与 CPK 统计控件（纯 QPainter 绘制，无额外绘图库依赖）。"""

from typing import Dict, List, Optional, Tuple

from PyQt5.QtCore import QPointF, QRectF, Qt
from PyQt5.QtGui import QColor, QFont, QPainter, QPen
from PyQt5.QtWidgets import QComboBox, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from flash_measure.engine.spc import SPCMetrics, compute_spc_metrics


class _SPCTrendCanvas(QWidget):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._values: List[float] = []
        self._metrics: Optional[SPCMetrics] = None
        self._theme: str = "dark"
        self.setMinimumHeight(110)
        self.set_theme("dark")

    def set_theme(self, theme: str) -> None:
        self._theme = "light" if theme == "light" else "dark"
        if self._theme == "light":
            self.setStyleSheet("background-color: #ffffff; border: 1px solid #cbd5e1; border-radius: 4px;")
        else:
            self.setStyleSheet("background-color: #161b22; border: 1px solid #323d4d; border-radius: 4px;")
        self.update()

    def set_series(self, values: List[float], metrics: Optional[SPCMetrics]) -> None:
        self._values = list(values)
        self._metrics = metrics
        self.update()

    def paintEvent(self, event) -> None:  # type: ignore[override]
        super().paintEvent(event)
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        w, h = self.width(), self.height()
        is_light = self._theme == "light"
        p.fillRect(0, 0, w, h, QColor("#ffffff" if is_light else "#161b22"))
        if not self._values or self._metrics is None:
            p.setPen(QColor("#64748b" if is_light else "#94a3b8"))
            p.drawText(self.rect(), Qt.AlignCenter, "暂无 SPC 趋势样本（逐件触发或重复性测试后自动绘制）")
            return

        m = self._metrics
        vals = self._values[-60:]  # show recent 60 samples cleanly
        y_candidates = list(vals) + [m.ucl, m.lcl]
        if m.lsl is not None:
            y_candidates.append(m.lsl)
        if m.usl is not None:
            y_candidates.append(m.usl)
        ymin, ymax = min(y_candidates), max(y_candidates)
        pad_y = max(1e-4, (ymax - ymin) * 0.15)
        ymin -= pad_y
        ymax += pad_y

        margin_l, margin_r, margin_t, margin_b = 50.0, 12.0, 10.0, 14.0
        plot_w = max(10.0, w - margin_l - margin_r)
        plot_h = max(10.0, h - margin_t - margin_b)

        # Subtle gridlines
        p.setPen(QPen(QColor("#e2e8f0" if is_light else "#242e3b"), 1.0))
        for step in range(5):
            gy = margin_t + (step / 4.0) * plot_h
            p.drawLine(QPointF(margin_l, gy), QPointF(w - margin_r, gy))

        def map_y(v: float) -> float:
            return margin_t + (ymax - v) / max(1e-9, ymax - ymin) * plot_h

        def map_x(i: int) -> float:
            if len(vals) == 1:
                return margin_l + plot_w * 0.5
            return margin_l + (i / float(len(vals) - 1)) * plot_w

        # USL / LSL red dashed lines
        p.setFont(QFont("Consolas", 8))
        usl_col = QColor("#dc2626" if is_light else "#f87171")
        if m.usl is not None:
            yu = map_y(m.usl)
            p.setPen(QPen(usl_col, 1.2, Qt.DashLine))
            p.drawLine(QPointF(margin_l, yu), QPointF(w - margin_r, yu))
            p.drawText(QPointF(4, yu + 3), f"{m.usl:.2f}")
        if m.lsl is not None:
            yl = map_y(m.lsl)
            p.setPen(QPen(usl_col, 1.2, Qt.DashLine))
            p.drawLine(QPointF(margin_l, yl), QPointF(w - margin_r, yl))
            p.drawText(QPointF(4, yl + 3), f"{m.lsl:.2f}")

        # Mean green line + UCL/LCL amber dotted
        ym = map_y(m.mean)
        p.setPen(QPen(QColor("#16a34a" if is_light else "#4ade80"), 1.2))
        p.drawLine(QPointF(margin_l, ym), QPointF(w - margin_r, ym))
        p.drawText(QPointF(4, ym + 3), f"{m.mean:.2f}")

        for lim in (m.ucl, m.lcl):
            ylim = map_y(lim)
            p.setPen(QPen(QColor("#d97706" if is_light else "#fbbf24"), 1.0, Qt.DotLine))
            p.drawLine(QPointF(margin_l, ylim), QPointF(w - margin_r, ylim))

        # Polyline & points
        pts = [QPointF(map_x(i), map_y(v)) for i, v in enumerate(vals)]
        p.setPen(QPen(QColor("#2563eb" if is_light else "#38bdf8"), 1.8))
        for i in range(1, len(pts)):
            p.drawLine(pts[i - 1], pts[i])

        for pt, v in zip(pts, vals):
            bad = (m.usl is not None and v > m.usl) or (m.lsl is not None and v < m.lsl)
            p.setBrush(QColor(("#dc2626" if is_light else "#f87171") if bad else ("#16a34a" if is_light else "#4ade80")))
            p.setPen(Qt.NoPen)
            p.drawEllipse(pt, 3.2, 3.2)


class SPCTrendWidget(QWidget):
    """SPC 统计面板：自动按特征归集样本，实时计算 均值 / Std / Cp / Cpk 并绘制趋势图。"""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._series: Dict[str, List[float]] = {}
        self._bounds: Dict[str, Tuple[Optional[float], Optional[float]]] = {}

        lay = QVBoxLayout(self)
        lay.setContentsMargins(4, 4, 4, 4)
        lay.setSpacing(4)

        top = QHBoxLayout()
        top.addWidget(QLabel("监控特征:"))
        self.combo_feature = QComboBox()
        self.combo_feature.currentIndexChanged.connect(self._refresh)
        top.addWidget(self.combo_feature, stretch=1)
        self.btn_clear = QPushButton("清空")
        self.btn_clear.clicked.connect(self.clear)
        top.addWidget(self.btn_clear)
        lay.addLayout(top)

        self.canvas = _SPCTrendCanvas()
        lay.addWidget(self.canvas, stretch=1)

        self.lbl_stats = QLabel("N=0 | 均值=-- | Std=-- | Cp=-- | Cpk=--")
        self.lbl_stats.setStyleSheet("font-family: Consolas, 'Microsoft YaHei'; font-size: 11px; color: #38bdf8; font-weight: bold;")
        lay.addWidget(self.lbl_stats)

    def set_theme(self, theme: str) -> None:
        self.canvas.set_theme(theme)
        col = "#1d4ed8" if theme == "light" else "#38bdf8"
        self.lbl_stats.setStyleSheet(f"font-family: Consolas, 'Microsoft YaHei'; font-size: 11px; color: {col}; font-weight: bold;")

    def add_sample(
        self,
        feature_name: str,
        value: float,
        lsl: Optional[float] = None,
        usl: Optional[float] = None,
    ) -> None:
        if feature_name not in self._series:
            self._series[feature_name] = []
            self.combo_feature.blockSignals(True)
            self.combo_feature.addItem(feature_name)
            self.combo_feature.blockSignals(False)
        self._series[feature_name].append(float(value))
        if lsl is not None and usl is not None:
            self._bounds[feature_name] = (float(lsl), float(usl))
        self._refresh()

    def clear(self) -> None:
        self._series.clear()
        self._bounds.clear()
        self.combo_feature.blockSignals(True)
        self.combo_feature.clear()
        self.combo_feature.blockSignals(False)
        self._refresh()

    def _refresh(self) -> None:
        name = self.combo_feature.currentText()
        vals = self._series.get(name, [])
        lsl, usl = self._bounds.get(name, (None, None))
        metrics = compute_spc_metrics(vals, lsl=lsl, usl=usl)
        self.canvas.set_series(vals, metrics)
        if metrics is None:
            self.lbl_stats.setText("N=0 | 均值=-- | Std=-- | Cp=-- | Cpk=--")
        else:
            cp_s = f"{metrics.cp:.2f}" if metrics.cp is not None else "--"
            cpk_s = f"{metrics.cpk:.2f}" if metrics.cpk is not None else "--"
            self.lbl_stats.setText(
                f"N={metrics.count} | 均值={metrics.mean:.4f} | Std={metrics.std:.5f} | "
                f"极差={metrics.range_val:.4f} | Cp={cp_s} | Cpk={cpk_s}"
            )

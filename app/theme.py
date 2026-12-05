"""Fonts, icons and the Qt style sheet for the dashboard."""
from pathlib import Path

from PySide6.QtCore import QByteArray, QSize, Qt
from PySide6.QtGui import QFont, QFontDatabase, QIcon, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer

from src.charts import PALETTE, SENTIMENT_COLORS
from src.config import FONTS_DIR

ICONS_DIR = Path(__file__).resolve().parent / "assets" / "icons"
C = PALETTE


def load_fonts() -> QFont:
    for path in FONTS_DIR.glob("*.ttf"):
        QFontDatabase.addApplicationFont(str(path))
    font = QFont()
    font.setFamilies(["Figtree", "Noto Sans SC"])
    font.setPixelSize(14)
    font.setHintingPreference(QFont.PreferNoHinting)
    return font


def icon(name: str, color: str, size: int = 20) -> QIcon:
    svg = (ICONS_DIR / f"{name}.svg").read_text(encoding="utf-8").replace("currentColor", color)
    renderer = QSvgRenderer(QByteArray(svg.encode("utf-8")))
    result = QIcon()
    for scale in (1, 2):
        pix = QPixmap(QSize(size * scale, size * scale))
        pix.setDevicePixelRatio(scale)
        pix.fill(Qt.transparent)
        painter = QPainter(pix)
        renderer.render(painter)
        painter.end()
        result.addPixmap(pix)
    return result


STYLE = f"""
* {{ color: {C['ink']}; }}
QMainWindow, #page {{ background: {C['surface']}; }}
QScrollArea {{ border: none; background: {C['surface']}; }}
QScrollArea > QWidget > QWidget {{ background: {C['surface']}; }}

#sidebar {{ background: {C['lead']}; }}
#brand {{ color: white; font-size: 19px; font-weight: 700; }}
#brandSub {{ color: #C9CEF8; font-size: 13px; }}
#sidebar QPushButton {{
    color: white; background: transparent; border: none; border-radius: 8px;
    text-align: left; padding: 10px 12px; font-size: 14px; font-weight: 500;
}}
#sidebar QPushButton:hover {{ background: #3442E0; }}
#sidebar QPushButton:checked {{ background: white; color: {C['lead']}; font-weight: 600; }}
#sideNote {{ color: #C9CEF8; font-size: 12px; }}

#pageTitle {{ font-size: 30px; font-weight: 700; letter-spacing: -0.5px; }}
#pageLead {{ color: {C['muted']}; font-size: 15px; }}
#sectionTitle {{ font-size: 18px; font-weight: 600; }}
#sectionNote {{ color: {C['muted']}; font-size: 13px; }}
#bigNumber {{ font-size: 34px; font-weight: 700; letter-spacing: -0.5px; }}
#bigLabel {{ color: {C['muted']}; font-size: 13px; }}
#statCell {{ border-left: 1px solid {C['rule']}; }}
#statCellFirst {{ border: none; }}
#findings {{ background: {C['surface']}; border: none; }}
#panel {{ background: {C['faint']}; border-radius: 12px; }}
#body {{ font-size: 15px; line-height: 150%; }}
#muted {{ color: {C['muted']}; font-size: 13px; }}
#rule {{ background: {C['rule']}; max-height: 1px; min-height: 1px; }}

QLineEdit, QPlainTextEdit, QComboBox {{
    background: white; border: 1px solid #CDD1E0; border-radius: 8px; padding: 8px 10px;
    font-size: 15px; selection-background-color: {C['lead_wash']}; selection-color: {C['ink']};
}}
QLineEdit:focus, QPlainTextEdit:focus, QComboBox:focus {{ border: 1.5px solid {C['lead']}; }}
QComboBox {{ padding-right: 24px; min-height: 22px; }}
QComboBox::drop-down {{ border: none; width: 24px; }}
QComboBox QAbstractItemView {{ border: 1px solid {C['rule']}; selection-background-color: {C['lead_wash']}; }}

QPushButton#primary {{
    background: {C['lead']}; color: white; border: none; border-radius: 8px;
    padding: 10px 18px; font-size: 14px; font-weight: 600;
}}
QPushButton#primary:hover {{ background: #1B28B8; }}
QPushButton#primary:pressed {{ background: #141C7A; }}
QPushButton#ghost {{
    background: white; color: {C['lead']}; border: 1px solid #CDD1E0; border-radius: 8px;
    padding: 9px 14px; font-size: 14px; font-weight: 500;
}}
QPushButton#ghost:hover {{ border-color: {C['lead']}; }}

QPushButton#seg {{
    background: white; color: {C['muted']}; border: 1px solid #CDD1E0; padding: 7px 16px;
    font-size: 14px; font-weight: 500;
}}
QPushButton#seg:checked {{ background: {C['lead']}; color: white; border-color: {C['lead']}; }}
QPushButton#segLeft {{ border-top-left-radius: 8px; border-bottom-left-radius: 8px; }}

QTableView {{
    border: 1px solid {C['rule']}; border-radius: 10px; gridline-color: {C['rule']};
    font-size: 14px; selection-background-color: {C['lead_wash']}; selection-color: {C['ink']};
    alternate-background-color: {C['faint']};
}}
QHeaderView::section {{
    background: white; color: {C['muted']}; border: none; border-bottom: 1px solid {C['rule']};
    padding: 8px 6px; font-size: 13px; font-weight: 600;
}}
QScrollBar:vertical {{ background: transparent; width: 10px; margin: 2px; }}
QScrollBar::handle:vertical {{ background: #CDD1E0; border-radius: 4px; min-height: 30px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; width: 0; }}
QScrollBar:horizontal {{ background: transparent; height: 10px; margin: 2px; }}
QScrollBar::handle:horizontal {{ background: #CDD1E0; border-radius: 4px; min-width: 30px; }}
QToolTip {{ background: {C['ink']}; color: white; border: none; padding: 6px; font-size: 13px; }}
"""


def chip_style(label: str) -> str:
    """Style for a small sentiment chip."""
    color = SENTIMENT_COLORS.get(label, C["muted"])
    text = "white" if label != "Neutral" else C["ink"]
    return (f"background:{color}; color:{text}; border-radius:10px; padding:3px 10px;"
            f"font-size:13px; font-weight:600;")

"""Offline desktop dashboard: multilingual sentiment analysis of restaurant reviews.

Run from the project folder:  python -m app.main
"""
import sys

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QPainter, QPixmap
from PySide6.QtWidgets import (QApplication, QButtonGroup, QHBoxLayout, QLabel, QMainWindow,
                               QPushButton, QSplashScreen, QStackedWidget, QVBoxLayout, QWidget)

from app.backend import AppData
from app.findings import build_findings
from app.pages import DatasetPage, FindingsPage, ModelsPage, SentimentPage, TextPage
from app.theme import C, STYLE, icon, load_fonts

NAV = [
    ("database", "Dataset summary"),
    ("text-search", "Text analytics"),
    ("message-square-text", "Sentiment"),
    ("scale", "Model evaluation"),
    ("lightbulb", "Findings"),
]


class MainWindow(QMainWindow):
    def __init__(self, data):
        super().__init__()
        self.setWindowTitle("Review Sentiment: Spanish and Chinese")
        self.resize(1360, 860)
        self.setMinimumSize(1080, 680)

        root = QWidget()
        layout = QHBoxLayout(root)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self.setCentralWidget(root)

        side = QWidget()
        side.setObjectName("sidebar")
        side.setAttribute(Qt.WA_StyledBackground, True)
        side.setFixedWidth(248)
        sv = QVBoxLayout(side)
        sv.setContentsMargins(18, 26, 18, 22)
        sv.setSpacing(4)
        brand = QLabel("Review Sentiment")
        brand.setObjectName("brand")
        sub = QLabel("Spanish and Chinese\nrestaurant reviews")
        sub.setObjectName("brandSub")
        sv.addWidget(brand)
        sv.addWidget(sub)
        sv.addSpacing(26)

        self.stack = QStackedWidget()
        pages = [DatasetPage(data), TextPage(data), SentimentPage(data), ModelsPage(data),
                 FindingsPage(data, build_findings(data))]
        self.buttons = QButtonGroup(self)
        for i, ((icon_name, text), page) in enumerate(zip(NAV, pages)):
            self.stack.addWidget(page)
            b = QPushButton(f"  {text}")
            b.setCheckable(True)
            b.setCursor(Qt.PointingHandCursor)
            b.setIcon(icon(icon_name, "#FFFFFF"))
            b.setProperty("icon_name", icon_name)
            self.buttons.addButton(b, i)
            sv.addWidget(b)
        self.buttons.idClicked.connect(self.go)
        sv.addStretch(1)
        note = QLabel(f"{len(data.df):,} reviews · 4 models\nRunning offline from saved files")
        note.setObjectName("sideNote")
        sv.addWidget(note)

        layout.addWidget(side)
        layout.addWidget(self.stack, 1)
        self.go(0)

    def go(self, index):
        self.buttons.button(index).setChecked(True)
        for i, b in enumerate(self.buttons.buttons()):
            b.setIcon(icon(b.property("icon_name"), C["lead"] if i == index else "#FFFFFF"))
        self.stack.setCurrentIndex(index)


def splash_pixmap():
    pix = QPixmap(420, 160)
    pix.fill(QColor(C["lead"]))
    p = QPainter(pix)
    p.setPen(QColor("white"))
    f = p.font()
    f.setFamilies(["Figtree"])
    f.setPixelSize(22)
    f.setWeight(f.Weight.Bold)
    p.setFont(f)
    p.drawText(28, 70, "Review Sentiment")
    f.setPixelSize(14)
    f.setWeight(f.Weight.Normal)
    p.setFont(f)
    p.setPen(QColor("#C9CEF8"))
    p.drawText(28, 100, "Loading the dataset and the trained models…")
    p.end()
    return pix


def main():
    app = QApplication(sys.argv)
    app.setFont(load_fonts())
    app.setStyleSheet(STYLE)
    splash = QSplashScreen(splash_pixmap())
    splash.show()
    app.processEvents()
    data = AppData()
    window = MainWindow(data)
    window.show()
    splash.finish(window)
    sys.exit(app.exec())


if __name__ == "__main__":
    main()

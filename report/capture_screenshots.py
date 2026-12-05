"""Opens the dashboard without a display and saves a screenshot of every page.

    QT_QPA_PLATFORM=offscreen python -m report.capture_screenshots
"""
import sys
from pathlib import Path

from PySide6.QtWidgets import QApplication

from app.backend import AppData
from app.main import MainWindow
from app.theme import STYLE, load_fonts

OUT = Path(__file__).resolve().parent / "screenshots"
NAMES = ["1_dataset_summary", "2_text_analytics", "3_sentiment", "4_model_evaluation", "5_findings"]


def main():
    OUT.mkdir(exist_ok=True)
    app = QApplication(sys.argv)
    app.setFont(load_fonts())
    app.setStyleSheet(STYLE)
    window = MainWindow(AppData())
    window.resize(1440, 900)
    window.show()
    for i, name in enumerate(NAMES):
        window.go(i)
        for _ in range(5):
            app.processEvents()
        window.grab().save(str(OUT / f"{name}.png"))
        page = window.stack.currentWidget()
        if not hasattr(page, "widget"):
            doc = page.text.document()
            doc.setTextWidth(page.text.viewport().width())
            extra = int(doc.size().height()) - page.text.viewport().height()
            window.resize(1440, 900 + max(extra, 0) + 40)
            for _ in range(5):
                app.processEvents()
            page.grab().save(str(OUT / f"{name}_full.png"))
            window.resize(1440, 900)
            continue
        content = page.widget()
        width = page.viewport().width()
        layout = content.layout()
        height = layout.totalHeightForWidth(width) if layout.hasHeightForWidth() else -1
        content.resize(width, max(height, content.sizeHint().height(), content.minimumSizeHint().height()))
        app.processEvents()
        content.resize(width, max(content.height(), layout.totalMinimumSize().height()))
        app.processEvents()
        content.grab().save(str(OUT / f"{name}_full.png"))
    print(f"Saved {len(NAMES) * 2} screenshots to {OUT}")


if __name__ == "__main__":
    main()

# Blender-inspired dark theme: flat, compact, low-chroma grays, blue accent.
ACCENT = "#4772b3"
REC = "#d43f3f"
WIDE = "#e87d0d"
NARROW = "#4772b3"

QSS = """
* { font-family: 'DejaVu Sans', 'Inter', sans-serif; font-size: 11px; color: #d5d5d5; }
QMainWindow, QWidget { background: #232323; }
QFrame#panel { background: #2b2b2b; border: 1px solid #1a1a1a; border-radius: 4px; }
QFrame#tile  { background: #1d1d1d; border: 1px solid #171717; border-radius: 3px; }
QLabel#tileHdr { background: #2b2b2b; color: #c2c2c2; padding: 2px 6px;
                 border-top-left-radius: 3px; border-top-right-radius: 3px; }
QLabel#h1 { color: #eaeaea; font-size: 12px; font-weight: bold; }
QLabel#dim { color: #8a8a8a; }
QLabel#val { color: #e0e0e0; }

QTabWidget::pane { border: 1px solid #1a1a1a; background: #232323; top: -1px; }
QTabBar::tab { background: #1d1d1d; color: #9a9a9a; padding: 4px 14px;
               border: 1px solid #1a1a1a; border-bottom: none;
               border-top-left-radius: 4px; border-top-right-radius: 4px; }
QTabBar::tab:selected { background: #2b2b2b; color: #eaeaea; }
QTabBar::tab:hover { background: #303030; }

QPushButton { background: #3a3a3a; border: 1px solid #232323; border-radius: 3px;
              padding: 3px 10px; color: #dddddd; }
QPushButton:hover { background: #464646; }
QPushButton:pressed { background: #2f2f2f; }
QPushButton:disabled { background: #2a2a2a; color: #666; }
QPushButton#rec { background: #7a2727; border: 1px solid #5a1d1d; font-weight: bold; }
QPushButton#rec:hover { background: #963030; }
QPushButton#rec:checked { background: #d43f3f; color: #fff; }

QLineEdit, QSpinBox, QComboBox { background: #1d1d1d; border: 1px solid #383838;
              border-radius: 3px; padding: 2px 5px; selection-background-color: #4772b3; }
QLineEdit:focus, QSpinBox:focus, QComboBox:focus { border-color: #4772b3; }
QComboBox::drop-down { border: none; width: 14px; }
QComboBox QAbstractItemView { background: #2b2b2b; border: 1px solid #1a1a1a;
              selection-background-color: #4772b3; }
QSpinBox::up-button, QSpinBox::down-button { width: 12px; background: #333;
              border: none; }

QProgressBar { background: #1d1d1d; border: 1px solid #171717; border-radius: 2px;
               height: 6px; text-align: center; font-size: 9px; color: transparent; }
QProgressBar::chunk { background: #4772b3; border-radius: 2px; }
QProgressBar#hot::chunk { background: #c25b23; }

QStatusBar { background: #1d1d1d; border-top: 1px solid #161616; color: #9a9a9a; }
QStatusBar QLabel { color: #9a9a9a; }
QToolTip { background: #111; color: #ddd; border: 1px solid #333; }
QScrollBar:vertical { background: #232323; width: 8px; }
QScrollBar::handle:vertical { background: #3d3d3d; border-radius: 4px; min-height: 24px; }
QScrollBar::add-line, QScrollBar::sub-line { height: 0; }
QSplitter::handle { background: #1a1a1a; }
"""

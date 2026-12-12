"""Minimalist Cobalt Blue, Black, White, and Neutral Gray desktop theme."""

from __future__ import annotations

COBALT_BLUE = "#2563EB"
COBALT_HOVER = "#1D4ED8"
COBALT_TINT = "#172554"
BLACK_BG = "#09090B"
SURFACE_BG = "#111114"
CARD_BG = "#18181B"
BORDER_GRAY = "#27272A"
MUTED_GRAY = "#71717A"
TEXT_SECONDARY = "#A1A1AA"
TEXT_PRIMARY = "#FFFFFF"
DANGER_RED = "#DC2626"
DANGER_BG = "#450A0A"
SUCCESS_GREEN = "#16A34A"
WARNING_AMBER = "#D97706"


APP_STYLESHEET = f"""
QWidget {{
    background-color: {BLACK_BG};
    color: {TEXT_PRIMARY};
    font-family: -apple-system, "SF Pro Text", "Helvetica Neue", "Segoe UI", "Inter", sans-serif;
    font-size: 13px;
}}

QMainWindow {{
    background-color: {BLACK_BG};
}}

#Sidebar {{
    background-color: {SURFACE_BG};
    border-right: 1px solid {BORDER_GRAY};
}}

#TopBar {{
    background-color: {SURFACE_BG};
    border-bottom: 1px solid {BORDER_GRAY};
}}

#BrandTitle {{
    font-size: 16px;
    font-weight: 700;
    color: {TEXT_PRIMARY};
    letter-spacing: 0.4px;
}}

#BrandSub {{
    font-size: 11px;
    color: {MUTED_GRAY};
}}

QPushButton.nav-btn {{
    background-color: transparent;
    color: {TEXT_SECONDARY};
    border: none;
    border-radius: 8px;
    padding: 10px 14px;
    text-align: left;
    font-weight: 500;
}}

QPushButton.nav-btn:hover {{
    background-color: {CARD_BG};
    color: {TEXT_PRIMARY};
}}

QPushButton.nav-btn[active="true"] {{
    background-color: {COBALT_BLUE};
    color: {TEXT_PRIMARY};
    font-weight: 600;
}}

QPushButton.primary-btn {{
    background-color: {COBALT_BLUE};
    color: {TEXT_PRIMARY};
    border: none;
    border-radius: 7px;
    padding: 9px 16px;
    font-weight: 600;
}}

QPushButton.primary-btn:hover {{
    background-color: {COBALT_HOVER};
}}

QPushButton.primary-btn:disabled {{
    background-color: {BORDER_GRAY};
    color: {MUTED_GRAY};
}}

QPushButton.secondary-btn {{
    background-color: {CARD_BG};
    color: {TEXT_PRIMARY};
    border: 1px solid {BORDER_GRAY};
    border-radius: 7px;
    padding: 8px 14px;
    font-weight: 500;
}}

QPushButton.secondary-btn:hover {{
    border-color: {COBALT_BLUE};
    background-color: #1F1F23;
}}

QPushButton.danger-btn {{
    background-color: {DANGER_BG};
    color: #FCA5A5;
    border: 1px solid #7F1D1D;
    border-radius: 7px;
    padding: 8px 14px;
    font-weight: 600;
}}

QPushButton.danger-btn:hover {{
    background-color: {DANGER_RED};
    color: {TEXT_PRIMARY};
}}

QFrame.card {{
    background-color: {CARD_BG};
    border: 1px solid {BORDER_GRAY};
    border-radius: 10px;
}}

QFrame.metric-tile {{
    background-color: {CARD_BG};
    border: 1px solid {BORDER_GRAY};
    border-radius: 10px;
}}

QLabel.page-title {{
    font-size: 20px;
    font-weight: 700;
    color: {TEXT_PRIMARY};
    background-color: transparent;
}}

QLabel.page-subtitle {{
    font-size: 13px;
    color: {TEXT_SECONDARY};
    background-color: transparent;
}}

QLabel.section-title {{
    font-size: 14px;
    font-weight: 600;
    color: {TEXT_PRIMARY};
    background-color: transparent;
}}

QLabel.muted {{
    color: {TEXT_SECONDARY};
    background-color: transparent;
}}

QLabel.metric-label {{
    font-size: 11px;
    font-weight: 600;
    color: {MUTED_GRAY};
    text-transform: uppercase;
    letter-spacing: 0.6px;
    background-color: transparent;
}}

QLabel.metric-value {{
    font-size: 22px;
    font-weight: 700;
    color: {TEXT_PRIMARY};
    background-color: transparent;
}}

QLabel.pill {{
    border-radius: 11px;
    padding: 4px 10px;
    font-size: 11px;
    font-weight: 600;
}}

QLineEdit, QTextEdit, QSpinBox, QDoubleSpinBox, QComboBox {{
    background-color: {SURFACE_BG};
    color: {TEXT_PRIMARY};
    border: 1px solid {BORDER_GRAY};
    border-radius: 7px;
    padding: 8px 10px;
    selection-background-color: {COBALT_BLUE};
}}

QLineEdit:focus, QTextEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {{
    border: 1px solid {COBALT_BLUE};
}}

QTableWidget {{
    background-color: {CARD_BG};
    border: 1px solid {BORDER_GRAY};
    border-radius: 8px;
    gridline-color: {BORDER_GRAY};
    alternate-background-color: {SURFACE_BG};
}}

QHeaderView::section {{
    background-color: {SURFACE_BG};
    color: {TEXT_SECONDARY};
    border: none;
    border-bottom: 1px solid {BORDER_GRAY};
    padding: 8px 10px;
    font-weight: 600;
    font-size: 12px;
}}

QTableWidget::item {{
    padding: 6px 10px;
    border-bottom: 1px solid {BORDER_GRAY};
}}

QCheckBox {{
    spacing: 8px;
    background-color: transparent;
}}

QCheckBox::indicator {{
    width: 18px;
    height: 18px;
    border-radius: 4px;
    border: 1px solid #3F3F46;
    background-color: {SURFACE_BG};
}}

QCheckBox::indicator:checked {{
    background-color: {COBALT_BLUE};
    border-color: {COBALT_BLUE};
}}

QProgressBar {{
    background-color: {SURFACE_BG};
    border: 1px solid {BORDER_GRAY};
    border-radius: 6px;
    text-align: center;
    color: {TEXT_PRIMARY};
    height: 18px;
}}

QProgressBar::chunk {{
    background-color: {COBALT_BLUE};
    border-radius: 5px;
}}

QScrollArea {{
    border: none;
    background-color: transparent;
}}
"""

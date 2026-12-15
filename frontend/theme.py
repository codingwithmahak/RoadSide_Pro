"""Design tokens, SVG icon library, layout components, and Plotly styling for Roadside Pro."""

from __future__ import annotations

from typing import Dict, List, Optional

import plotly.graph_objects as go
import streamlit as st

# Deliberate Civic Telemetry & Traffic Operations Palette
PALETTE = {
    "bg_canvas": "#0B0F17",
    "bg_surface": "#121826",
    "bg_surface_alt": "#161E2E",
    "border_subtle": "#232D42",
    "text_primary": "#F1F5F9",
    "text_secondary": "#94A3B8",
    "text_muted": "#64748B",
    "accent": "#3B82F6",
    "accent_hover": "#2563EB",
}

SEVERITY_COLORS: Dict[str, str] = {
    "Slight": "#10B981",
    "Serious": "#F59E0B",
    "Fatal": "#EF4444",
}

RISK_TIER_COLORS: Dict[str, str] = {
    "Low": "#10B981",
    "Moderate": "#F59E0B",
    "High": "#F97316",
    "Critical": "#EF4444",
}

ACCENT_PRIMARY = "#3B82F6"
ACCENT_SECONDARY = "#64748B"

# Crisp 1.75px stroke SVG icons (replaces interface emojis)
_SVG_PATHS: Dict[str, str] = {
    "dashboard": '<rect x="3" y="3" width="7" height="9" rx="1"/><rect x="14" y="3" width="7" height="5" rx="1"/><rect x="14" y="12" width="7" height="9" rx="1"/><rect x="3" y="16" width="7" height="5" rx="1"/>',
    "search": '<circle cx="11" cy="11" r="8"/><path d="m21 21-4.3-4.3"/>',
    "activity": '<path d="M22 12h-4l-3 9L9 3l-3 9H2"/>',
    "map": '<polygon points="3 6 9 3 15 6 21 3 21 18 15 21 9 18 3 21"/><line x1="9" y1="3" x2="9" y2="18"/><line x1="15" y1="6" x2="15" y2="21"/>',
    "cpu": '<rect x="4" y="4" width="16" height="16" rx="2"/><rect x="9" y="9" width="6" height="6"/><path d="M15 2v2"/><path d="M15 20v2"/><path d="M2 15h2"/><path d="M2 9h2"/><path d="M20 15h2"/><path d="M20 9h2"/><path d="M9 2v2"/><path d="M9 20v2"/>',
    "trending": '<polyline points="22 7 13.5 15.5 8.5 10.5 2 17"/><polyline points="16 7 22 7 22 13"/>',
    "award": '<circle cx="12" cy="8" r="6"/><path d="M15.477 12.89 17 22l-5-3-5 3 1.523-9.11"/>',
    "database": '<ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M3 5v14c0 1.66 4 3 9 3s9-1.34 9-3V5"/><path d="M3 12c0 1.66 4 3 9 3s9-1.34 9-3"/>',
    "alert": '<path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3Z"/><path d="M12 9v4"/><path d="M12 17h.01"/>',
    "shield": '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10"/>',
    "filter": '<polygon points="22 3 2 3 10 12.46 10 19 14 21 14 12.46 22 3"/>',
    "upload": '<path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="17 8 12 3 7 8"/><line x1="12" y1="3" x2="12" y2="15"/>',
}


def svg_icon(name: str, size: int = 16, color: str = "currentColor") -> str:
    paths = _SVG_PATHS.get(name, _SVG_PATHS["activity"])
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" '
        f'viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="1.75" '
        f'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" '
        f'style="vertical-align: -2px; flex-shrink: 0;">{paths}</svg>'
    )


def inject_custom_css() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');

        :root {
            --bg-canvas: #0B0F17;
            --bg-surface: #121826;
            --bg-surface-alt: #161E2E;
            --border-subtle: #232D42;
            --border-focus: #3B82F6;
            --text-primary: #F1F5F9;
            --text-secondary: #94A3B8;
            --text-muted: #64748B;
            --accent-primary: #3B82F6;
            --accent-hover: #2563EB;
            --radius-sm: 4px;
            --radius-md: 8px;
            --radius-lg: 10px;
            --space-2: 8px;
            --space-3: 12px;
            --space-4: 16px;
            --space-5: 24px;
        }

        html, body, [class*="css"] {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
            color: var(--text-primary);
        }

        .stApp {
            background-color: var(--bg-canvas);
            color: var(--text-primary);
            overflow-x: hidden;
        }

        header[data-testid="stHeader"] {
            background-color: var(--bg-canvas) !important;
            border-bottom: 1px solid var(--border-subtle);
        }

        section[data-testid="stSidebar"] {
            background-color: var(--bg-surface);
            border-right: 1px solid var(--border-subtle);
        }

        section[data-testid="stSidebar"] label,
        section[data-testid="stSidebar"] p,
        .stMarkdown, .stMarkdown p, .stMarkdown li,
        div[data-testid="stWidgetLabel"] label {
            color: var(--text-primary) !important;
        }

        .block-container {
            padding: 3.75rem 2rem 2.5rem 2rem;
            max-width: 1360px;
        }

        /* Editorial Page Header */
        .rp-header {
            display: flex;
            flex-wrap: wrap;
            align-items: flex-start;
            justify-content: space-between;
            gap: 12px;
            padding-bottom: 16px;
            margin-bottom: 20px;
            border-bottom: 1px solid var(--border-subtle);
        }

        .rp-title {
            font-size: 1.375rem;
            font-weight: 600;
            color: var(--text-primary);
            margin: 0;
            letter-spacing: -0.015em;
            line-height: 1.3;
        }

        .rp-subtitle {
            font-size: 0.875rem;
            color: var(--text-secondary);
            margin: 4px 0 0 0;
            line-height: 1.45;
            max-width: 68ch;
        }

        .rp-tag {
            display: inline-flex;
            align-items: center;
            padding: 4px 10px;
            border-radius: var(--radius-sm);
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.75rem;
            font-weight: 500;
            background-color: var(--bg-surface-alt);
            color: var(--text-secondary);
            border: 1px solid var(--border-subtle);
            white-space: nowrap;
        }

        /* Structured Metric Strip (replaces repetitive floating cards) */
        .rp-metric-strip {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(175px, 1fr));
            gap: 1px;
            background-color: var(--border-subtle);
            border: 1px solid var(--border-subtle);
            border-radius: var(--radius-md);
            overflow: hidden;
            margin-bottom: 20px;
        }

        .rp-metric-cell {
            background-color: var(--bg-surface);
            padding: 14px 16px;
        }

        .rp-metric-label {
            font-size: 0.78rem;
            color: var(--text-secondary);
            font-weight: 500;
            margin-bottom: 6px;
        }

        .rp-metric-value {
            font-family: 'JetBrains Mono', 'Inter', monospace;
            font-variant-numeric: tabular-nums;
            font-size: 1.5rem;
            font-weight: 600;
            color: var(--text-primary);
            line-height: 1.2;
        }

        .rp-metric-delta {
            font-size: 0.76rem;
            margin-top: 5px;
            color: var(--text-muted);
        }

        /* Section Headings */
        .rp-section-heading {
            display: flex;
            align-items: center;
            gap: 8px;
            font-size: 0.975rem;
            font-weight: 600;
            color: var(--text-primary);
            margin: 16px 0 10px 0;
        }

        .rp-section-caption {
            font-size: 0.8125rem;
            color: var(--text-secondary);
            margin: -6px 0 12px 0;
        }

        /* Clean Surface Panel (used sparingly) */
        .rp-panel {
            background-color: var(--bg-surface);
            border: 1px solid var(--border-subtle);
            border-radius: var(--radius-md);
            padding: 16px 18px;
            margin-bottom: 16px;
        }

        /* Empty State */
        .rp-empty-state {
            background-color: var(--bg-surface);
            border: 1px dashed var(--border-subtle);
            border-radius: var(--radius-md);
            padding: 28px 20px;
            text-align: center;
            margin: 12px 0;
        }

        .rp-empty-title {
            font-size: 0.95rem;
            font-weight: 600;
            color: var(--text-primary);
            margin: 8px 0 4px 0;
        }

        .rp-empty-desc {
            font-size: 0.85rem;
            color: var(--text-secondary);
            max-width: 48ch;
            margin: 0 auto;
        }

        /* Purposeful Button Geometry & Accessible Focus */
        .stButton > button,
        .stDownloadButton > button {
            border-radius: 6px !important;
            font-weight: 500 !important;
            font-size: 0.875rem !important;
            min-height: 40px !important;
            padding: 0.45rem 0.95rem !important;
            transition: background-color 0.15s ease, border-color 0.15s ease !important;
        }

        .stButton > button[kind="primary"] {
            background-color: var(--accent-hover) !important;
            border: 1px solid var(--accent-primary) !important;
            color: #FFFFFF !important;
        }

        .stButton > button[kind="primary"]:hover {
            background-color: #1D4ED8 !important;
        }

        .stButton > button[kind="secondary"],
        .stDownloadButton > button {
            background-color: var(--bg-surface-alt) !important;
            border: 1px solid var(--border-subtle) !important;
            color: var(--text-primary) !important;
        }

        .stButton > button[kind="secondary"]:hover,
        .stDownloadButton > button:hover {
            border-color: #3B4C6B !important;
            background-color: #1D273B !important;
        }

        button:focus-visible,
        input:focus-visible,
        select:focus-visible {
            outline: 2px solid var(--border-focus) !important;
            outline-offset: 2px !important;
        }

        /* Responsive Mobile & Tablet Rules */
        @media (max-width: 768px) {
            .block-container {
                padding: 3.75rem 1rem 2rem 1rem !important;
            }
            .rp-title {
                font-size: 1.2rem;
            }
            .rp-metric-strip {
                grid-template-columns: repeat(2, 1fr);
            }
            .rp-metric-value {
                font-size: 1.25rem;
            }
            .stButton > button,
            .stDownloadButton > button {
                min-height: 44px !important;
                width: 100%;
            }
        }

        @media (max-width: 480px) {
            .rp-metric-strip {
                grid-template-columns: 1fr;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(title: str, subtitle: str, meta_text: Optional[str] = None) -> None:
    tag_html = f'<span class="rp-tag">{meta_text}</span>' if meta_text else ""
    st.markdown(
        f"""
        <header class="rp-header">
            <div>
                <h1 class="rp-title">{title}</h1>
                <p class="rp-subtitle">{subtitle}</p>
            </div>
            {tag_html}
        </header>
        """,
        unsafe_allow_html=True,
    )


def render_metric_strip(items: List[Dict[str, str]]) -> None:
    """Render a flat, structured metric strip with hairline dividers."""
    cells = []
    for item in items:
        delta_color = item.get("color", "#94A3B8")
        delta_text = item.get("delta", "")
        cells.append(
            f'<div class="rp-metric-cell">'
            f'<div class="rp-metric-label">{item["label"]}</div>'
            f'<div class="rp-metric-value">{item["value"]}</div>'
            f'<div class="rp-metric-delta" style="color: {delta_color};">{delta_text}</div>'
            f'</div>'
        )
    st.markdown(f'<div class="rp-metric-strip">{"".join(cells)}</div>', unsafe_allow_html=True)


def render_section_heading(title: str, icon_name: Optional[str] = None, caption: Optional[str] = None) -> None:
    icon_html = svg_icon(icon_name, size=16, color="#94A3B8") if icon_name else ""
    st.markdown(f'<div class="rp-section-heading">{icon_html}<span>{title}</span></div>', unsafe_allow_html=True)
    if caption:
        st.markdown(f'<p class="rp-section-caption">{caption}</p>', unsafe_allow_html=True)


def render_empty_state(title: str, description: str, icon_name: str = "search") -> None:
    icon_html = svg_icon(icon_name, size=24, color="#64748B")
    st.markdown(
        f"""
        <div class="rp-empty-state">
            {icon_html}
            <div class="rp-empty-title">{title}</div>
            <p class="rp-empty-desc">{description}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def style_plotly(fig: go.Figure, height: int = 360, title: Optional[str] = None) -> go.Figure:
    layout_kwargs = dict(
        template="plotly_dark",
        paper_bgcolor="#121826",
        plot_bgcolor="#121826",
        font=dict(family="Inter, sans-serif", color="#E2E8F0", size=12),
        height=height,
        margin=dict(l=28, r=20, t=44 if title else 22, b=28),
        legend=dict(
            bgcolor="rgba(18, 24, 38, 0.85)",
            bordercolor="#232D42",
            borderwidth=1,
            font=dict(size=11),
        ),
    )
    if title:
        layout_kwargs["title"] = dict(
            text=title,
            font=dict(size=13, color="#F1F5F9"),
            x=0.02,
            y=0.95,
        )
    fig.update_layout(**layout_kwargs)
    fig.update_xaxes(
        gridcolor="#1E293B",
        zerolinecolor="#232D42",
        tickfont=dict(color="#94A3B8", size=11),
        title_font=dict(color="#CBD5E1", size=12),
    )
    fig.update_yaxes(
        gridcolor="#1E293B",
        zerolinecolor="#232D42",
        tickfont=dict(color="#94A3B8", size=11),
        title_font=dict(color="#CBD5E1", size=12),
    )
    return fig

"""Institutional Vector Icon System for FolioVerdict.

Provides lightweight, crisp, inline Lucide-style SVGs with zero external CDN dependencies.
Guarantees fast initial rendering, perfect baseline alignment, and high data-ink clarity.
"""

from __future__ import annotations

import html

# Lucide-style vector paths with viewBox 0 0 24 24, stroke-width 1.85
SVG_PATHS: dict[str, str] = {
    # Opportunity Finder: broad market scan / radar
    "radar": (
        '<circle cx="12" cy="12" r="2" />'
        '<circle cx="12" cy="12" r="6" />'
        '<circle cx="12" cy="12" r="10" />'
        '<line x1="12" y1="12" x2="20" y2="7" />'
    ),
    # Opportunity Finder: chart crosshair and trade geometry
    "crosshair": (
        '<circle cx="12" cy="12" r="7" />'
        '<line x1="12" y1="2" x2="12" y2="7" />'
        '<line x1="12" y1="17" x2="12" y2="22" />'
        '<line x1="2" y1="12" x2="7" y2="12" />'
        '<line x1="17" y1="12" x2="22" y2="12" />'
    ),
    # Opportunity Finder: setup taxonomy / branch
    "git_branch": (
        '<line x1="6" y1="3" x2="6" y2="15" />'
        '<circle cx="18" cy="6" r="3" />'
        '<circle cx="6" cy="18" r="3" />'
        '<path d="M18 9a9 9 0 0 1-9 9" />'
    ),
    # Opportunity Finder: sector / issuer coverage
    "building_2": (
        '<path d="M6 22V2h12v20" />'
        '<path d="M2 22h20" />'
        '<path d="M9 6h2M13 6h2M9 10h2M13 10h2M9 14h2M13 14h2M9 18h2M13 18h2" />'
    ),
    # Brand logo: FolioVerdict geometric hexagonal folio seal & verdict mark
    "brand_logo": (
        '<polygon points="12 2 21 7 21 17 12 22 3 17 3 7" />'
        '<path d="M8.5 12.2l2.4 2.4 4.8-5.2" />'
    ),
    # Trophy for #1 Gold podium & winners
    "trophy": (
        '<path d="M6 9H4.5a2.5 2.5 0 0 1 0-5H6" />'
        '<path d="M18 9h1.5a2.5 2.5 0 0 0 0-5H18" />'
        '<path d="M4 22h16" />'
        '<path d="M10 14.66V17c0 .55-.45 1-1 1H8v4h8v-4h-1c-.55 0-1-.45-1-1v-2.34" />'
        '<path d="M6 4h12a2 2 0 0 1 2 2v3a6 6 0 0 1-6 6h-4a6 6 0 0 1-6-6V6a2 2 0 0 1 2-2z" />'
    ),
    # Medal with ribbon for #2 Silver and #3 Bronze podium
    "medal": (
        '<path d="M7.21 15 2.66 7.14a2 2 0 0 1 .13-2.2L4.4 2.8A2 2 0 0 1 6 2h12a2 2 0 0 1 1.6.8l1.6 2.14a2 2 0 0 1 .14 2.2L16.79 15" />'
        '<path d="M11 12 5.12 2.2" />'
        '<path d="m13 12 5.88-9.8" />'
        '<circle cx="12" cy="17" r="5" />'
    ),
    # Star filled (uses fill="currentColor")
    "star_filled": (
        '<polygon points="12 2 15.09 8.26 22 9.27 17 14.14 18.18 21.02 12 17.77 5.82 21.02 7 14.14 2 9.27 8.91 8.26 12 2" fill="currentColor" />'
    ),
    # Star empty / outline
    "star_empty": (
        '<polygon points="12 2 15.09 8.26 22 9.27 17 14.14 18.18 21.02 12 17.77 5.82 21.02 7 14.14 2 9.27 8.91 8.26 12 2" fill="none" />'
    ),
    # Positive trend
    "trending_up": (
        '<polyline points="22 7 13.5 15.5 8.5 10.5 2 17" />'
        '<polyline points="16 7 22 7 22 13" />'
    ),
    # Negative trend / drawdown
    "trending_down": (
        '<polyline points="22 17 13.5 8.5 8.5 13.5 2 7" />'
        '<polyline points="16 17 22 17 22 11" />'
    ),
    # SEBI Shield / verification
    "shield_check": (
        '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z" />'
        '<polyline points="9 12 11 14 15 10" />'
    ),
    # Warning / Star Trap alert
    "alert_triangle": (
        '<path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3Z" />'
        '<line x1="12" y1="9" x2="12" y2="13" />'
        '<line x1="12" y1="17" x2="12.01" y2="17" />'
    ),
    # Downside risk shield alert
    "shield_alert": (
        '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z" />'
        '<line x1="12" y1="8" x2="12" y2="12" />'
        '<line x1="12" y1="16" x2="12.01" y2="16" />'
    ),
    # Clock for horizons / duration
    "clock": (
        '<circle cx="12" cy="12" r="10" />'
        '<polyline points="12 6 12 12 16 14" />'
    ),
    # Zap for Intraday momentum
    "zap": (
        '<polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2" />'
    ),
    # Target for Short-Term swing targets
    "target": (
        '<circle cx="12" cy="12" r="10" />'
        '<circle cx="12" cy="12" r="6" />'
        '<circle cx="12" cy="12" r="2" />'
    ),
    # Layers for Long-Term multi-horizon quality
    "layers": (
        '<polygon points="12 2 2 7 12 12 22 7 12 2" />'
        '<polyline points="2 17 12 22 22 17" />'
        '<polyline points="2 12 12 17 22 12" />'
    ),
    # Wallet for SIP invested corpus
    "wallet": (
        '<path d="M21 12V7H5a2 2 0 0 1 0-4h14v4" />'
        '<path d="M3 5v14a2 2 0 0 0 2 2h16v-5" />'
        '<path d="M18 12a2 2 0 0 0 0 4h4v-4Z" />'
    ),
    # Percent for returns, tax rates, XIRR
    "percent": (
        '<line x1="19" y1="5" x2="5" y2="19" />'
        '<circle cx="6.5" cy="6.5" r="2.5" />'
        '<circle cx="17.5" cy="17.5" r="2.5" />'
    ),
    # Receipt for FIFO post-tax waterfall and ledgers
    "receipt": (
        '<path d="M4 2v20l2-1 2 1 2-1 2 1 2-1 2 1 2-1 2 1V2l-2 1-2-1-2 1-2-1-2 1-2-1-2 1-2-1Z" />'
        '<line x1="8" y1="8" x2="16" y2="8" />'
        '<line x1="8" y1="12" x2="16" y2="12" />'
        '<line x1="8" y1="16" x2="12" y2="16" />'
    ),
    # Check circle for success confirmations
    "check_circle": (
        '<path d="M22 11.08V12a10 10 0 1 1-5.93-9.14" />'
        '<polyline points="22 4 12 14.01 9 11.01" />'
    ),
    # Search for AMFI fund lookup & ticker scanner
    "search": (
        '<circle cx="11" cy="11" r="8" />'
        '<line x1="21" y1="21" x2="16.65" y2="16.65" />'
    ),
    # Refresh for live quote cache invalidation
    "refresh": (
        '<path d="M3 12a9 9 0 0 1 9-9 9.75 9.75 0 0 1 6.74 2.74L21 8" />'
        '<path d="M21 3v5h-5" />'
        '<path d="M21 12a9 9 0 0 1-9 9 9.75 9.75 0 0 1-6.74-2.74L3 16" />'
        '<path d="M8 16H3v5" />'
    ),
    # File text for PDF tear-sheets & disclosures
    "file_text": (
        '<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z" />'
        '<polyline points="14 2 14 8 20 8" />'
        '<line x1="16" y1="13" x2="8" y2="13" />'
        '<line x1="16" y1="17" x2="8" y2="17" />'
        '<polyline points="10 9 9 9 8 9" />'
    ),
    # Sparkles for institutional AI / quant insights
    "sparkles": (
        '<path d="m12 3-1.9 5.8a2 2 0 0 1-1.3 1.3L3 12l5.8 1.9a2 2 0 0 1 1.3 1.3L12 21l1.9-5.8a2 2 0 0 1 1.3-1.3L21 12l-5.8-1.9a2 2 0 0 1-1.3-1.3Z" />'
    ),
    # Gem / Diamond for Metals workspace header
    "gem": (
        '<path d="M6 3h12l4 6-10 13L2 9z" />'
        '<path d="M11 3l1 6h10" />'
        '<path d="M2 9h20" />'
        '<path d="M13 3l-1 6H2" />'
    ),
    # Scale / Balance for Gold-Silver Ratio
    "scale": (
        '<path d="m16 16 3-8 3 8c-.87.65-1.92 1-3 1s-2.13-.35-3-1Z" />'
        '<path d="m2 16 3-8 3 8c-.87.65-1.92 1-3 1s-2.13-.35-3-1Z" />'
        '<path d="M7 21h10" />'
        '<path d="M12 3v18" />'
        '<path d="M3 7h2c2 0 5-1 7-2 2 1 5 2 7 2h2" />'
    ),
    # Shield for Crash Hedge / Safe Haven analysis
    "shield": (
        '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z" />'
    ),
    # Pie Chart for Allocation Optimizer
    "pie_chart": (
        '<path d="M21.21 15.89A10 10 0 1 1 8 2.83" />'
        '<path d="M22 12A10 10 0 0 0 12 2v10z" />'
    ),
    # Upload cloud for broker statement ingestion
    "upload_cloud": (
        '<path d="M4 14.899A7 7 0 1 1 15.71 8h1.79a4.5 4.5 0 0 1 2.5 8.242" />'
        '<path d="M12 12v9" />'
        '<path d="m16 16-4-4-4 4" />'
    ),
    # Briefcase for portfolio & holdings
    "briefcase": (
        '<rect width="20" height="14" x="2" y="7" rx="2" ry="2" />'
        '<path d="M16 21V5a2 2 0 0 0-2-2h-4a2 2 0 0 0-2 2v16" />'
    ),
    # Stethoscope for portfolio health & diagnostic audit
    "stethoscope": (
        '<path d="M4.8 2.3A.3.3 0 1 0 5 2H4a2 2 0 0 0-2 2v5a6 6 0 0 0 6 6v0a6 6 0 0 0 6-6V4a2 2 0 0 0-2-2h-1a.2.2 0 1 0 .3.3" />'
        '<path d="M8 15v1a6 6 0 0 0 6 6v0a6 6 0 0 0 6-6v-4" />'
        '<circle cx="20" cy="10" r="2" />'
    ),
    # Activity pulse for telemetry
    "activity": (
        '<path d="M22 12h-4l-3 9L9 3l-3 9H2" />'
    ),
    # Sliders for allocation & risk rebalancing
    "sliders": (
        '<line x1="4" x2="4" y1="21" y2="14" />'
        '<line x1="4" x2="4" y1="10" y2="3" />'
        '<line x1="12" x2="12" y1="21" y2="12" />'
        '<line x1="12" x2="12" y1="8" y2="3" />'
        '<line x1="20" x2="20" y1="21" y2="16" />'
        '<line x1="20" x2="20" y1="12" y2="3" />'
        '<line x1="2" x2="6" y1="14" y2="14" />'
        '<line x1="10" x2="14" y1="8" y2="8" />'
        '<line x1="18" x2="22" y1="16" y2="16" />'
    ),
    # Arrow right-left for portfolio restructure & rebalance
    "arrow_right_left": (
        '<path d="m16 3 4 4-4 4" />'
        '<path d="M20 7H4" />'
        '<path d="m8 21-4-4 4-4" />'
        '<path d="M4 17h16" />'
    ),
}


def render_icon(
    name: str,
    size: int = 16,
    color: str = "currentColor",
    extra_class: str = "",
) -> str:
    """Render a clean, inline Lucide-style vector SVG with optical baseline alignment."""
    inner_path = SVG_PATHS.get(name, SVG_PATHS["sparkles"])
    class_str = f"fv-icon qs-icon {extra_class}".strip()
    return (
        f'<span class="{class_str}" style="display:inline-flex;align-items:center;vertical-align:middle;line-height:1;color:{html.escape(color)}">'
        f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="{html.escape(color)}" '
        f'stroke-width="1.85" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        f'{inner_path}'
        f'</svg>'
        f'</span>'
    )


def render_star_svgs(
    rating: int | float,
    max_stars: int = 5,
    size: int = 14,
    active_color: str = "#D4A853",
    empty_color: str = "#2A3242",
) -> str:
    """Render crisp institutional vector star ratings with filled gold and muted empty stars."""
    try:
        r_int = int(round(float(rating)))
    except (ValueError, TypeError):
        r_int = 0
    r_int = max(0, min(max_stars, r_int))

    star_elements = []
    # Filled stars
    for _ in range(r_int):
        star_elements.append(
            f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="{active_color}" stroke="{active_color}" '
            f'stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
            f'{SVG_PATHS["star_filled"]}'
            f'</svg>'
        )
    # Empty stars
    for _ in range(max_stars - r_int):
        star_elements.append(
            f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="{empty_color}" '
            f'stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
            f'{SVG_PATHS["star_empty"]}'
            f'</svg>'
        )

    stars_html = "".join(star_elements)
    return f'<span class="fv-star-group qs-star-group" style="display:inline-flex;align-items:center;gap:2px;vertical-align:middle;">{stars_html}</span>'

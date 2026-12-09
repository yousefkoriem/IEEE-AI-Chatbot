"""IEEE × CS × CIS blended Gradio theme — light & dark mode safe."""

import gradio as gr


class IEEETheme(gr.themes.Soft):
    """Custom theme blending IEEE, CS, and CIS brand colours.

    Palette:
        Primary   #00629B  IEEE Blue (master brand)
        Secondary #00B5E2  IEEE Cyan (CIS accent)
        Accent    #FFD100  IEEE Yellow (CIS tertiary)
    All background/text tokens are left as theme-managed so Gradio's
    built-in dark-mode handling works correctly.
    """

    def __init__(self):
        super().__init__(
            primary_hue=gr.themes.Color(
                c50="#E6F2F8",
                c100="#CCE5F1",
                c200="#99CBE3",
                c300="#66B1D5",
                c400="#3397C7",
                c500="#00629B",
                c600="#00527F",
                c700="#004163",
                c800="#003147",
                c900="#00202B",
                c950="#001018",
            ),
            secondary_hue=gr.themes.Color(
                c50="#E6F9FD",
                c100="#CCF3FB",
                c200="#99E7F7",
                c300="#66DBF3",
                c400="#33CFEF",
                c500="#00B5E2",
                c600="#0098BD",
                c700="#007A98",
                c800="#005D73",
                c900="#003F4E",
                c950="#002029",
            ),
            neutral_hue=gr.themes.Color(
                c50="#F7F9FC",
                c100="#EEF2F7",
                c200="#DDE5EF",
                c300="#CCD8E7",
                c400="#AABDD3",
                c500="#88A2BF",
                c600="#6687AB",
                c700="#506D8C",
                c800="#3A536D",
                c900="#24394E",
                c950="#1A1A2E",
            ),
            font=("Montserrat", "ui-sans-serif", "system-ui", "sans-serif"),
            font_mono=("JetBrains Mono", "ui-monospace", "monospace"),
        )

        # Only override colours that don't break dark mode
        self.set(
            button_primary_background_fill="#00629B",
            button_primary_background_fill_hover="#004163",
            button_primary_text_color="#FFFFFF",
            button_secondary_background_fill="#00B5E2",
            button_secondary_background_fill_hover="#0098BD",
            button_secondary_text_color="#FFFFFF",
            input_border_color="#CCE5F1",
            input_border_color_focus="#00629B",
        )


# ------------------------------------------------------------------
# Custom CSS — light + dark mode safe via CSS variables
# ------------------------------------------------------------------

CUSTOM_CSS = """
/* Google Font import */
@import url('https://fonts.googleapis.com/css2?family=Montserrat:wght@400;500;600;700&family=JetBrains+Mono&display=swap');

/* ── Chat bubble accents ─────────────────────────────────────────── */
/* Use border-only accents so background stays theme-managed */
.message-row.bot-row .bot {
    border-left: 3px solid #00B5E2 !important;
}
.message-row.user-row .user {
    border-left: 3px solid #00629B !important;
}

/* ── Status panel — explicit colours so it always reads correctly ── */
.ieee-status-panel {
    background: linear-gradient(160deg, #00629B 0%, #004163 100%);
    color: #FFFFFF !important;
    padding: 14px 16px;
    border-radius: 10px;
    font-size: 0.85rem;
    line-height: 1.6;
}
.ieee-status-panel h4 {
    margin: 0 0 8px;
    color: #FFD100 !important;
    font-size: 0.95rem;
}
.ieee-status-panel .si {
    margin: 3px 0;
    color: #FFFFFF !important;
}
.ieee-status-panel b {
    color: #CCF3FB !important;
}

/* ── Dark mode overrides ─────────────────────────────────────────── */
/* Prevent white-on-white in dark mode for standard elements */
.dark .prose,
.dark .prose p,
.dark .prose li,
.dark .prose h1,
.dark .prose h2,
.dark .prose h3 {
    color: var(--body-text-color) !important;
}

/* Examples table — ensure readable in both modes */
.dark .examples-table td,
.dark .examples-table th,
.dark table td,
.dark table th {
    color: var(--body-text-color) !important;
    background: var(--background-fill-secondary) !important;
    border-color: var(--border-color-primary) !important;
}
.examples-table td,
.examples-table th,
table td,
table th {
    color: var(--body-text-color);
    border-color: var(--border-color-primary);
}

/* ── Confidence badges ───────────────────────────────────────────── */
.conf-high   { background:#00629B; color:#fff; padding:2px 8px; border-radius:12px; font-size:.75rem; font-weight:600; }
.conf-medium { background:#FFD100; color:#1A1A2E; padding:2px 8px; border-radius:12px; font-size:.75rem; font-weight:600; }
.conf-low    { background:#E74C3C; color:#fff; padding:2px 8px; border-radius:12px; font-size:.75rem; font-weight:600; }

/* ── Suggestion chips ────────────────────────────────────────────── */
.suggestion-chip {
    display: inline-block;
    background: transparent;
    border: 1px solid #00B5E2;
    color: #00629B;
    padding: 5px 13px;
    border-radius: 20px;
    margin: 4px;
    cursor: pointer;
    font-size: .85rem;
    transition: all .2s;
}
.dark .suggestion-chip { color: #00B5E2; }
.suggestion-chip:hover { background:#00B5E2; color:#fff; border-color:#00B5E2; }
"""

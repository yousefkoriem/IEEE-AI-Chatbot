"""Gradio theme and CSS styling for the IEEE AI Chatbot UI."""

from __future__ import annotations

import gradio as gr

CSS = """
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap');

/* ── Root & Global (Forcing beautiful DARK mode) ── */
:root, .dark, .gradio-container, .gradio-container.dark {
    font-family: 'Outfit', -apple-system, BlinkMacSystemFont, sans-serif !important;

    /* Brand Colors */
    --ieee-blue: #0088D6; /* Brightened for dark mode */
    --ieee-blue-dark: #00629B;
    --cs-orange: #F89B48; /* Brightened for dark mode */
    --cs-orange-dark: #F58220;
    --gemini-violet: #A855F7; /* Brightened */
    --gemini-violet-dark: #8E2DE2;

    /* Base theme colors */
    --body-background-fill: #090E17 !important;
    --body-text-color: #F8FAFC !important;
    --body-text-color-subdued: #94A3B8 !important;
    --block-title-text-color: #F8FAFC !important;
    --block-label-text-color: #E2E8F0 !important;
    --block-info-text-color: #94A3B8 !important;

    /* Panels and Blocks */
    --background-fill-primary: rgba(30, 41, 59, 0.45) !important;
    --background-fill-secondary: rgba(15, 23, 42, 0.6) !important;
    --block-background-fill: rgba(30, 41, 59, 0.45) !important;
    
    /* Borders */
    --border-color-primary: rgba(255, 255, 255, 0.1) !important;
    --border-color-secondary: rgba(255, 255, 255, 0.05) !important;
    --block-border-color: rgba(255, 255, 255, 0.1) !important;
    
    /* Inputs */
    --input-background-fill: rgba(15, 23, 42, 0.7) !important;
    --input-background-fill-focus: rgba(30, 41, 59, 0.9) !important;
    --input-border-color: rgba(255, 255, 255, 0.15) !important;
    --input-border-color-focus: var(--ieee-blue) !important;
    --input-text-color: #F8FAFC !important;
    --input-text-color-focus: #FFFFFF !important;
    --input-placeholder-color: #64748B !important;
    
    /* Buttons */
    --button-primary-background-fill: linear-gradient(135deg, var(--ieee-blue-dark) 0%, var(--ieee-blue) 100%) !important;
    --button-primary-background-fill-hover: linear-gradient(135deg, var(--cs-orange-dark) 0%, var(--cs-orange) 100%) !important;
    --button-primary-text-color: #ffffff !important;
    --button-secondary-background-fill: rgba(255, 255, 255, 0.05) !important;
    --button-secondary-background-fill-hover: rgba(255, 255, 255, 0.1) !important;
    --button-secondary-text-color: #F8FAFC !important;
}

/* ── Overrides to Ensure Text is Visible in Dark Theme ── */
.gradio-container,
.gradio-container *,
.gradio-container .prose,
.gradio-container .prose *,
.gradio-container .tab-nav button,
.gradio-container .tabitem,
.gradio-container .form,
.gradio-container .form *,
.gradio-container .block,
.gradio-container .block *,
.gradio-container label,
.gradio-container span {
    color: var(--body-text-color) !important;
}

.gradio-container .header-logo,
.gradio-container .header-logo *,
.gradio-container .primary,
.gradio-container .primary *,
.gradio-container .send-btn,
.gradio-container .send-btn * {
    color: #ffffff !important;
}

/* Ensure SVG icons inside buttons remain visible */
.gradio-container button svg {
    fill: currentColor !important;
    color: inherit !important;
}

/* ── Page Background ───────────────────────────────────────────────── */
.gradio-container {
    background:
        radial-gradient(ellipse at 15% 15%, rgba(0, 136, 214, 0.10) 0%, transparent 50%),
        radial-gradient(ellipse at 85% 85%, rgba(168, 85, 247, 0.08) 0%, transparent 50%),
        radial-gradient(ellipse at 50% 50%, rgba(248, 155, 72, 0.05) 0%, transparent 60%),
        var(--body-background-fill) !important;
    min-height: 100vh !important;
    color: var(--body-text-color) !important;
}

/* ── Glass Panel Base ──────────────────────────────────────────────── */
.glass-card {
    background: rgba(30, 41, 59, 0.4) !important;
    backdrop-filter: blur(24px) !important;
    -webkit-backdrop-filter: blur(24px) !important;
    border: 1px solid rgba(255, 255, 255, 0.08) !important;
    border-radius: 16px !important;
    box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3), 0 2px 8px rgba(0, 0, 0, 0.1) !important;
    padding: 12px 20px !important;
}

/* ── HEADER ────────────────────────────────────────────────────────── */
.header-bar {
    display: flex !important;
    align-items: center !important;
    justify-content: space-between !important;
    gap: 16px !important;
    padding: 14px 24px !important;
    margin-bottom: 20px !important;
}

.header-logo {
    width: 44px !important;
    height: 44px !important;
    background: linear-gradient(135deg, var(--cs-orange), var(--cs-orange-dark)) !important;
    border-radius: 12px !important;
    display: flex !important;
    align-items: center !important;
    justify-content: center !important;
    font-size: 1.4rem !important;
    font-weight: 800 !important;
    flex-shrink: 0 !important;
}

.header-info {
    flex: 1 !important;
}

.header-title, .header-title * {
    font-size: 1.2rem !important;
    font-weight: 700 !important;
    color: var(--cs-orange) !important;
    margin-bottom: 2px !important;
}

.header-subtitle, .header-subtitle * {
    font-size: 0.82rem !important;
    color: var(--ieee-blue) !important;
}

.header-badge {
    font-size: 0.75rem !important;
    color: var(--cs-orange) !important;
    font-weight: 600 !important;
    white-space: nowrap !important;
}
/* ── Sidebar Container ─────────────────────────────────────────────── */
.sidebar-container {
    background: rgba(30, 41, 59, 0.4) !important;
    backdrop-filter: blur(28px) !important;
    -webkit-backdrop-filter: blur(28px) !important;
    border: 1px solid rgba(255, 255, 255, 0.08) !important;
    border-radius: 20px !important;
    padding: 18px !important;
    box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3) !important;
    height: 100% !important;
    max-width: 400px !important;
}

.control-header, .control-header * {
    font-size: 1.1rem !important;
    font-weight: 700 !important;
    color: var(--ieee-blue) !important;
    margin-bottom: 14px !important;
    letter-spacing: -0.3px !important;
}

/* ── TAB NAVIGATION ────────────────────────────────────────────────── */
.sidebar-tabs .tab-nav {
    display: flex !important;
    gap: 3px !important;
    background: rgba(0, 0, 0, 0.2) !important;
    border-radius: 12px !important;
    padding: 3px !important;
    margin-bottom: 16px !important;
    overflow-x: auto !important;
    -webkit-overflow-scrolling: touch !important;
}

.sidebar-tabs .tab-nav button {
    font-size: 0.78rem !important;
    padding: 7px 10px !important;
    border-radius: 8px !important;
    border: none !important;
    background: transparent !important;
    color: var(--body-text-color-subdued) !important;
    font-weight: 600 !important;
    transition: all 0.18s ease !important;
    flex: 1 0 auto !important;
    text-align: center !important;
    white-space: nowrap !important;
    min-width: 70px !important;
}

.sidebar-tabs .tab-nav button.selected {
    color: #ffffff !important;
    background: linear-gradient(135deg, var(--ieee-blue-dark) 0%, var(--gemini-violet-dark) 100%) !important;
    box-shadow: 0 2px 8px rgba(0, 0, 0, 0.3) !important;
}

.sidebar-tabs .tab-nav button:hover:not(.selected) {
    color: var(--ieee-blue) !important;
    background: rgba(255, 255, 255, 0.05) !important;
}

.sidebar-tabs .tabitem {
    background: transparent !important;
    border: none !important;
    padding: 0 !important;
}

/* ── Ingestion Groups ──────────────────────────────────────────────── */
.ingest-group {
    background: rgba(15, 23, 42, 0.4) !important;
    border: 1px solid rgba(255, 255, 255, 0.05) !important;
    border-radius: 12px !important;
    padding: 14px !important;
    margin-bottom: 12px !important;
    transition: all 0.2s ease !important;
}

.ingest-group:hover {
    background: rgba(15, 23, 42, 0.6) !important;
    border-color: rgba(255, 255, 255, 0.1) !important;
}

.ingest-group-title {
    font-size: 0.82rem !important;
    font-weight: 700 !important;
    color: var(--ieee-blue) !important;
    margin-bottom: 8px !important;
    text-transform: uppercase !important;
    letter-spacing: 0.5px !important;
}

/* ── File Upload Override ──────────────────────────────────────────── */
.upload-area {
    background: rgba(15, 23, 42, 0.5) !important;
    border: 2px dashed rgba(255, 255, 255, 0.15) !important;
    border-radius: 10px !important;
    transition: all 0.2s ease !important;
}

.upload-area:hover {
    background: rgba(30, 41, 59, 0.7) !important;
    border-color: var(--ieee-blue) !important;
}

/* ── Buttons ───────────────────────────────────────────────────────── */
.secondary-btn {
    background: linear-gradient(135deg, var(--cs-orange-dark) 0%, var(--cs-orange) 100%) !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
    font-size: 0.82rem !important;
    padding: 7px 14px !important;
    transition: all 0.15s ease !important;
    box-shadow: 0 2px 8px rgba(0, 0, 0, 0.3) !important;
}

.secondary-btn:hover {
    box-shadow: 0 4px 16px rgba(245, 130, 32, 0.4) !important;
    transform: translateY(-1px) !important;
}

.secondary-btn:active {
    transform: scale(0.97) !important;
}

/* ── Output Boxes ──────────────────────────────────────────────────── */
.output-box {
    background: rgba(15, 23, 42, 0.7) !important;
    border: 1px solid rgba(255, 255, 255, 0.08) !important;
    border-radius: 10px !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 0.80rem !important;
    color: #E2E8F0 !important;
    padding: 8px 12px !important;
}

/* ── Welcome Section ───────────────────────────────────────────────── */
.welcome-title, .welcome-title * {
    font-size: 1.8rem !important;
    font-weight: 900 !important;
    background: linear-gradient(135deg, var(--ieee-blue) 0%, var(--gemini-violet) 50%, var(--cs-orange) 100%) !important;
    -webkit-background-clip: text !important;
    background-clip: text !important;
    -webkit-text-fill-color: transparent !important;
    color: transparent !important;
    text-align: center !important;
    margin-top: 1rem !important;
    margin-bottom: 0.5rem !important;
    letter-spacing: -0.8px !important;
    line-height: 1.25 !important;
}

.welcome-subtitle {
    font-size: 1.05rem !important;
    color: var(--body-text-color-subdued) !important;
    text-align: center !important;
    margin-bottom: 1.5rem !important;
    font-weight: 400 !important;
    line-height: 1.6 !important;
}

/* ── Suggestion Cards ──────────────────────────────────────────────── */
.suggestion-card {
    border: none !important;
    background: transparent !important;
    box-shadow: none !important;
}

.suggestion-card, .suggestion-card button {
    background: rgba(30, 41, 59, 0.4) !important;
    border: 1px solid rgba(255, 255, 255, 0.1) !important;
    border-radius: 14px !important;
    padding: 14px 10px !important;
    text-align: center !important;
    cursor: pointer !important;
    transition: all 0.25s ease !important;
    font-size: 0.88rem !important;
    font-weight: 600 !important;
    color: var(--body-text-color) !important;
    box-shadow: 0 4px 12px rgba(0, 0, 0, 0.2) !important;
    min-height: 64px !important;
    display: flex !important;
    align-items: center !important;
    justify-content: center !important;
    backdrop-filter: blur(8px) !important;
}

.suggestion-card:hover, .suggestion-card button:hover {
    border-color: var(--cs-orange) !important;
    background: rgba(30, 41, 59, 0.8) !important;
    color: var(--cs-orange) !important;
}

/* ── Input Row ─────────────────────────────────────────────────────── */
.input-row {
    background: rgba(30, 41, 59, 0.6) !important;
    border-radius: 32px !important;
    padding: 6px 10px 6px 18px !important;
    border: 1px solid rgba(255, 255, 255, 0.1) !important;
    display: flex !important;
    align-items: center !important;
    box-shadow: 0 4px 12px rgba(0, 0, 0, 0.2) !important;
    margin-top: 10px !important;
    transition: all 0.2s ease !important;
    backdrop-filter: blur(8px) !important;
}

.input-row:focus-within {
    border-color: var(--ieee-blue) !important;
    background: rgba(30, 41, 59, 0.9) !important;
    box-shadow: 0 0 0 1px var(--ieee-blue), 0 4px 16px rgba(0, 0, 0, 0.4) !important;
}

.input-textbox {
    border: none !important;
    background: transparent !important;
    box-shadow: none !important;
    flex-grow: 1 !important;
}

.input-textbox textarea {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    font-size: 0.95rem !important;
    color: var(--body-text-color) !important;
}

/* ── Send Button ───────────────────────────────────────────────────── */
.send-btn {
    background: linear-gradient(135deg, var(--ieee-blue-dark) 0%, var(--ieee-blue) 100%) !important;
    color: white !important;
    border-radius: 50% !important;
    border: none !important;
    min-width: 42px !important;
    max-width: 42px !important;
    height: 42px !important;
    display: flex !important;
    align-items: center !important;
    justify-content: center !important;
    box-shadow: 0 4px 12px rgba(0, 0, 0, 0.3) !important;
    transition: all 0.15s ease !important;
    padding: 0 !important;
    font-size: 1.1rem !important;
    margin-left: 2px !important;
}

.send-btn:hover {
    background: linear-gradient(135deg, var(--cs-orange-dark) 0%, var(--cs-orange) 100%) !important;
    box-shadow: 0 6px 20px rgba(0, 0, 0, 0.5) !important;
    transform: scale(1.08) !important;
}

.send-btn:active {
    transform: scale(0.95) !important;
}

/* ── Feedback Row ──────────────────────────────────────────────────── */
.feedback-row {
    justify-content: center !important;
    gap: 10px !important;
    margin-top: 8px !important;
}

.feedback-btn {
    border-radius: 24px !important;
    font-size: 0.82rem !important;
    font-weight: 600 !important;
    padding: 6px 16px !important;
    background: rgba(255, 255, 255, 0.05) !important;
    border: 1px solid rgba(255, 255, 255, 0.1) !important;
    color: var(--body-text-color-subdued) !important;
    transition: all 0.2s ease !important;
    backdrop-filter: blur(8px) !important;
}

.feedback-btn:hover {
    background: rgba(255, 255, 255, 0.15) !important;
    border-color: var(--ieee-blue) !important;
    color: var(--ieee-blue) !important;
    transform: translateY(-1px) !important;
}

.clear-btn {
    border-radius: 24px !important;
    font-size: 0.82rem !important;
    font-weight: 600 !important;
    padding: 6px 16px !important;
    background: rgba(239, 68, 68, 0.1) !important;
    border: 1px solid rgba(239, 68, 68, 0.2) !important;
    color: #FCA5A5 !important;
    transition: all 0.2s ease !important;
    backdrop-filter: blur(8px) !important;
}

.clear-btn:hover {
    background: rgba(239, 68, 68, 0.2) !important;
    color: #FECACA !important;
}

/* ── Status / KB / Analytics ───────────────────────────────────────── */
.prose-custom {
    color: var(--body-text-color-subdued) !important;
    font-size: 0.88rem !important;
    line-height: 1.7 !important;
}

.prose-custom strong {
    color: var(--ieee-blue) !important;
}

/* ── Scrollbar ─────────────────────────────────────────────────────── */
.gradio-container ::-webkit-scrollbar {
    width: 5px;
}

.gradio-container ::-webkit-scrollbar-track {
    background: transparent;
}

.gradio-container ::-webkit-scrollbar-thumb {
    background: rgba(255, 255, 255, 0.1);
    border-radius: 3px;
}

.gradio-container ::-webkit-scrollbar-thumb:hover {
    background: rgba(255, 255, 255, 0.2);
}

/* ── Gradio Overrides ──────────────────────────────────────────────── */
.gradio-container .label-text,
.gradio-container .label-text span {
    color: var(--body-text-color) !important;
    font-weight: 500 !important;
}

.gradio-container input,
.gradio-container textarea {
    background: var(--input-background-fill) !important;
    border: 1px solid var(--input-border-color) !important;
    border-radius: 8px !important;
    color: var(--body-text-color) !important;
    font-family: 'Outfit', sans-serif !important;
}

.gradio-container input::placeholder,
.gradio-container textarea::placeholder {
    color: var(--input-placeholder-color) !important;
}

/* Tabs inside sidebar — ensure all 4 tabs are visible */
.sidebar-tabs {
    width: 100% !important;
}

/* ── Conversation Selector ──────────────────────────────────────────── */
.conv-selector label {
    font-size: 0.82rem !important;
    color: var(--body-text-color-subdued) !important;
}

.conv-selector .radio-item {
    padding: 8px 12px !important;
    border-radius: 8px !important;
    margin-bottom: 4px !important;
    transition: all 0.15s ease !important;
    font-size: 0.85rem !important;
    background: rgba(255,255,255,0.03) !important;
    border: 1px solid transparent !important;
}

.conv-selector .radio-item:hover {
    background: rgba(255,255,255,0.08) !important;
    border-color: rgba(255,255,255,0.1) !important;
}

.conv-selector .radio-item.selected {
    background: rgba(0,136,214,0.15) !important;
    border-color: var(--ieee-blue) !important;
}

/* ── Action Buttons ─────────────────────────────────────────────────── */
.action-btn {
    border-radius: 8px !important;
    font-size: 0.78rem !important;
    font-weight: 600 !important;
    padding: 4px 10px !important;
    background: rgba(255,255,255,0.05) !important;
    border: 1px solid rgba(255,255,255,0.08) !important;
    color: var(--body-text-color-subdued) !important;
    transition: all 0.15s ease !important;
}

.action-btn:hover {
    background: rgba(255,255,255,0.12) !important;
    border-color: var(--ieee-blue) !important;
    color: var(--ieee-blue) !important;
}

/* ── Confidence Badge in chat ───────────────────────────────────────── */
.conf-high { color: #22C55E; font-weight: 600; }
.conf-medium { color: #EAB308; font-weight: 600; }
.conf-low { color: #EF4444; font-weight: 600; }
.conf-web { color: var(--ieee-blue); font-weight: 600; }

/* ── Smaller buttons in feedback row ────────────────────────────────── */
.feedback-row .gr-button {
    font-size: 0.78rem !important;
    padding: 4px 10px !important;
}

/* ── Toast Notifications ────────────────────────────────────────────── */
#toast-container {
    position: fixed !important;
    top: 16px !important;
    right: 16px !important;
    z-index: 9999 !important;
    display: flex !important;
    flex-direction: column !important;
    gap: 8px !important;
    pointer-events: none !important;
}

.toast {
    padding: 12px 20px !important;
    border-radius: 12px !important;
    font-family: 'Outfit', sans-serif !important;
    font-size: 0.88rem !important;
    font-weight: 500 !important;
    color: #fff !important;
    backdrop-filter: blur(16px) !important;
    box-shadow: 0 4px 24px rgba(0,0,0,0.3) !important;
    pointer-events: auto !important;
    animation: toastIn 0.3s ease, toastOut 0.3s ease 2.7s forwards;
    max-width: 360px !important;
    border: 1px solid rgba(255,255,255,0.1) !important;
}

.toast-success { background: rgba(34,197,94,0.9) !important; }
.toast-error { background: rgba(239,68,68,0.9) !important; }
.toast-info { background: rgba(0,136,214,0.9) !important; }
.toast-warning { background: rgba(245,158,11,0.9) !important; }

@keyframes toastIn {
    from { opacity: 0; transform: translateX(40px); }
    to { opacity: 1; transform: translateX(0); }
}

@keyframes toastOut {
    from { opacity: 1; transform: translateX(0); }
    to { opacity: 0; transform: translateX(40px); }
}

/* ── Pill-style Radio Group ──────────────────────────────────────────── */
.pill-group .radio-group {
    display: flex !important;
    flex-direction: row !important;
    gap: 4px !important;
}
.pill-group label {
    border-radius: 20px !important;
    padding: 4px 16px !important;
    font-size: 0.82rem !important;
    background: rgba(255,255,255,0.05) !important;
    border: 1px solid rgba(255,255,255,0.08) !important;
    transition: all 0.15s ease !important;
}
.pill-group label.selected {
    background: var(--ieee-blue) !important;
    border-color: var(--ieee-blue) !important;
    color: #fff !important;
}

/* ── Loading Skeleton ────────────────────────────────────────────────── */
.skeleton-line {
    height: 14px;
    border-radius: 6px;
    background: linear-gradient(90deg, rgba(255,255,255,0.04) 25%, rgba(255,255,255,0.1) 50%, rgba(255,255,255,0.04) 75%);
    background-size: 200% 100%;
    animation: shimmer 1.5s ease-in-out infinite;
    margin-bottom: 8px;
}
.skeleton-line:nth-child(2) { width: 85%; }
.skeleton-line:nth-child(3) { width: 70%; }
.skeleton-line:last-child { width: 55%; }

@keyframes shimmer {
    0% { background-position: 200% 0; }
    100% { background-position: -200% 0; }
}

/* ── Responsive ──────────────────────────────────────────────────────── */
@media (max-width: 768px) {
    .gradio-container .tab-nav { font-size: 0.78rem !important; }
    .gradio-container .prose-custom { font-size: 0.82rem !important; }
}
"""

THEME = gr.themes.Default(
    primary_hue=gr.themes.colors.blue,
    neutral_hue=gr.themes.colors.slate,
    font=[gr.themes.GoogleFont("Outfit"), "ui-sans-serif", "system-ui", "sans-serif"],
    font_mono=[gr.themes.GoogleFont("JetBrains Mono"), "ui-monospace", "monospace"],
)


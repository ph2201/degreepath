import hmac
import math
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from html import escape

import streamlit as st

import planner as P
from checker import FULL_TIME, ORDER, PASS_ONE, PASS_TWO, chronological, history_courses, norm, prereq_met, quarter
from class_times import find_clashes, load_times
from ml.offering import OfferingModel, summarise
from ml.ranker import Ranker, fits, is_pick, recommend, render_ranked
from oasis import parse_oasis

MAJORS = {
    "cs": "Computer Science B.S.",
    "npb": "Neurobiology, Physiology, and Behavior B.S.",
    "ds": "Data Science B.S. or Statistics B.S. (Statistical Data Science track)",
}
MODELS = {
    "haiku-5.5": "Claude Haiku 5.5",
    "gemini-3-flash": "Gemini 3 Flash (free tier: 20 plans/day)",
}
REF_RE = re.compile(r"\[((?:REQ|POL)-\d+(?:\s*,\s*(?:REQ|POL)-\d+)*)\]")
EXAMPLE = """AP/IB/transfer credit: MAT 021A, MAT 021B
Fall 2025: ECS 036A, MAT 021C, UWP 001
Winter 2026: ECS 036B, ECS 020, MAT 022A
Fall 2026 (in progress): ECS 036C, STA 032"""
SORT_MODES = {
    "Readiness first": 0.15,
    "Balanced": 0.5,
    "Interests first": 0.85,
}
DEFAULT_CARDS = 4
WORKLOAD = {"Lighter": (2, 2), "Normal": (3, 1), "Heavier": (4, 0)}
WORKLOAD_LABELS = {
    "Lighter": "Lighter (2 major + 2 GE)",
    "Normal": "Normal (3 major + 1 GE)",
    "Heavier": "Heavier (4 major)",
}
BADGE_TONE = {
    "Scheduled": "green",
    "High": "green",
    "Medium": "amber",
    "Low": "red",
    "Not scheduled": "red",
    "No data": "gray",
}

STYLE = """<style>
:root {
  --dp-ink: #1d1d1f;
  --dp-muted: #59595e;
  --dp-accent: #0066cc;
  --dp-accent-dark: #0051a8;
  --dp-border: #d2d2d7;
  --dp-surface: #f5f5f7;
  --dp-bg: #ffffff;
  --dp-green: #17692c;
  --dp-green-bg: #eef9f1;
  --dp-green-border: #b4e2c1;
  --dp-amber: #9a3d00;
  --dp-amber-bg: #fff6e8;
  --dp-amber-border: #f0cb98;
  --dp-red: #b8141a;
  --dp-red-bg: #fff2f2;
  --dp-red-border: #f4b7ba;
  --dp-gray: #515156;
  --dp-gray-bg: #ededf0;
  --dp-gray-border: #d4d4d9;
}

::selection { background: rgba(0, 102, 204, 0.18); color: var(--dp-ink); }
input, textarea { caret-color: var(--dp-accent); }
a { text-underline-offset: 0.18em; }
html, body { scrollbar-color: var(--dp-border) transparent; }

h1 { letter-spacing: -0.025em; line-height: 1.08; text-wrap: balance; }
h2 {
  letter-spacing: -0.02em; line-height: 1.2; text-wrap: balance;
  margin-top: 1.75rem !important; margin-bottom: 0.4rem !important;
}
h3 { letter-spacing: -0.015em; line-height: 1.25; text-wrap: balance; }

[data-testid="stCaptionContainer"] {
  opacity: 1 !important;
  color: var(--dp-muted) !important;
  text-wrap: pretty;
}
[data-testid="stCaptionContainer"] p,
[data-testid="stMarkdownContainer"] p {
  text-wrap: pretty;
}
[data-testid="stCaptionContainer"] p {
  color: var(--dp-muted) !important;
}
[data-testid="stProgress"] p {
  color: var(--dp-ink) !important;
  text-wrap: pretty;
  font-variant-numeric: tabular-nums;
}

header[data-testid="stHeader"] {
  background: rgba(255, 255, 255, 0.78);
  backdrop-filter: blur(20px) saturate(180%);
  -webkit-backdrop-filter: blur(20px) saturate(180%);
}

/* Focus rings */
button:focus-visible,
a:focus-visible,
input:focus-visible,
textarea:focus-visible,
[tabindex]:focus-visible {
  outline: 2px solid var(--dp-accent) !important;
  outline-offset: 2px !important;
}

/* Phone-first touch targets & accessible pill/segmented active contrast */
[data-baseweb="tab"] {
  min-height: 44px !important;
  padding-inline: 0.85rem !important;
}
.stButton button,
.stDownloadButton button {
  min-height: 44px !important;
  transition: transform 100ms ease-out;
}
.stButton button:active,
.stDownloadButton button:active {
  transform: scale(0.98);
}

button[data-variant="pills"],
button[data-variant="segmented_control"] {
  min-height: 44px !important;
  padding: 0.45rem 0.9rem !important;
}
button[data-variant="pills"][aria-pressed="true"]:not(:disabled),
button[data-variant="pills"][data-selected="true"]:not(:disabled),
button[data-variant="segmented_control"][aria-checked="true"]:not(:disabled),
button[data-variant="segmented_control"][data-selected="true"]:not(:disabled) {
  background-color: var(--dp-accent) !important;
  border-color: var(--dp-accent) !important;
  color: #ffffff !important;
}
button[data-variant="pills"][aria-pressed="true"]:not(:disabled) *,
button[data-variant="pills"][data-selected="true"]:not(:disabled) *,
button[data-variant="segmented_control"][aria-checked="true"]:not(:disabled) *,
button[data-variant="segmented_control"][data-selected="true"]:not(:disabled) * {
  color: #ffffff !important;
}

/* Full-row 44px tap target for toggles */
[data-testid="stCheckbox"] label {
  min-height: 44px;
  width: 100%;
  display: flex;
  align-items: center;
  padding: 6px 0;
  cursor: pointer;
}

/* Multiselect chip remove icons, dropdown button & help tooltips >= 24px (WCAG 2.5.8) */
[data-tag] button {
  min-width: 24px !important;
  min-height: 24px !important;
  padding: 4px !important;
  display: inline-flex !important;
  align-items: center;
  justify-content: center;
}
[data-testid="stMultiSelect"] button[aria-label="Open"] {
  min-width: 32px !important;
  min-height: 32px !important;
}
[data-testid="stTooltipIcon"] button,
[data-testid="stTooltipHoverTarget"] button {
  min-width: 28px !important;
  min-height: 28px !important;
  display: inline-flex !important;
  align-items: center;
  justify-content: center;
}

/* Badges & legends */
.dp-badge {
  display: inline-flex;
  align-items: center;
  gap: 0.25rem;
  font-size: 0.78rem;
  font-weight: 600;
  line-height: 1.2;
  padding: 0.24rem 0.6rem;
  border-radius: 999px;
  border: 1px solid transparent;
  font-variant-numeric: tabular-nums;
  white-space: nowrap;
}
.dp-badge--green { color: var(--dp-green); background: var(--dp-green-bg); border-color: var(--dp-green-border); }
.dp-badge--amber { color: var(--dp-amber); background: var(--dp-amber-bg); border-color: var(--dp-amber-border); }
.dp-badge--red   { color: var(--dp-red);   background: var(--dp-red-bg);   border-color: var(--dp-red-border); }
.dp-badge--gray  { color: var(--dp-gray);  background: var(--dp-gray-bg);  border-color: var(--dp-gray-border); }

.dp-badges-row {
  display: flex;
  flex-wrap: wrap;
  gap: 0.35rem;
  margin: 0.45rem 0 0.25rem;
}
.dp-legend {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 0.4rem 0.65rem;
  font-size: 0.82rem;
  color: var(--dp-muted);
  margin: 0.25rem 0 0.75rem;
  text-wrap: pretty;
}

/* Elective card typography */
.dp-elective-head {
  display: flex;
  justify-content: space-between;
  align-items: baseline;
  gap: 0.5rem;
}
.dp-elective-code {
  font-weight: 700;
  font-size: 0.98rem;
  color: var(--dp-ink);
  font-variant-numeric: tabular-nums;
}
.dp-elective-units {
  font-size: 0.82rem;
  color: var(--dp-muted);
  font-variant-numeric: tabular-nums;
  white-space: nowrap;
}
.dp-elective-title {
  font-size: 0.95rem;
  color: var(--dp-ink);
  margin: 0.15rem 0 0.3rem;
  line-height: 1.3;
}
.dp-elective-req {
  font-size: 0.82rem;
  font-weight: 500;
  color: var(--dp-accent-dark);
  margin: 0 0 0.25rem;
}
.dp-elective-why {
  font-size: 0.84rem;
  color: var(--dp-muted);
  margin: 0 0 0.35rem;
  line-height: 1.38;
  text-wrap: pretty;
}

/* Clickable elective cards. Each card is a keyed container (class st-key-elcard_...) holding one toggle.
   The toggle's label is stretched over the card and made invisible, so clicking anywhere on the card flips
   it; the toggle keeps its "Add XXX to plan" label for screen readers and keyboard users. */
[class*="st-key-elcard_"] {
  position: relative;
  cursor: pointer;
  transition: background-color 0.15s ease, border-color 0.15s ease, box-shadow 0.15s ease;
}
[class*="st-key-elcard_"]:hover {
  border-color: var(--dp-accent);
}
[class*="st-key-elcard_"] [data-testid="stElementContainer"]:has([data-testid="stCheckbox"]) {
  position: static;
  margin-top: -1rem;
}
[class*="st-key-elcard_"] [data-testid="stCheckbox"] {
  position: absolute;
  inset: 0;
  margin: 0;
  z-index: 2;
}
[class*="st-key-elcard_"] [data-testid="stCheckbox"] label {
  position: absolute;
  inset: 0;
  opacity: 0;
  cursor: pointer;
}
[class*="st-key-elcard_"]:has(input:checked) {
  background: #eaf3fd;
  border-color: var(--dp-accent);
  box-shadow: 0 0 0 2px var(--dp-accent);
}
[class*="st-key-elcard_"]:has(input:focus-visible) {
  box-shadow: 0 0 0 3px rgba(0, 102, 204, 0.45);
}
.dp-pick-state {
  display: none;
  font-size: 0.82rem;
  font-weight: 700;
  color: var(--dp-accent-dark);
  margin-top: 0.35rem;
}
[class*="st-key-elcard_"]:has(input:checked) .dp-pick-state {
  display: block;
}

/* Sidebar step progress */
[data-testid="stSidebar"] { background: var(--dp-surface); border-right: 1px solid var(--dp-border); }
.dp-side { display: flex; flex-direction: column; gap: 1.1rem; }
.dp-side-title { font-size: 1.35rem; font-weight: 700; color: var(--dp-ink); }
.dp-side-major { font-size: 0.85rem; color: var(--dp-muted); margin-top: -0.9rem; }
.dp-side-steps { display: flex; flex-direction: column; gap: 0.25rem; }
.dp-side-step {
  display: flex; align-items: center; gap: 0.6rem; padding: 0.45rem 0.55rem;
  border-radius: 10px; text-decoration: none !important; color: var(--dp-ink) !important;
}
.dp-side-step:hover { background: var(--dp-gray-bg); }
.dp-side-mark {
  width: 1.55rem; height: 1.55rem; flex: none; border-radius: 50%;
  display: flex; align-items: center; justify-content: center;
  font-size: 0.8rem; font-weight: 700; border: 2px solid var(--dp-border); color: var(--dp-muted); background: var(--dp-bg);
}
.dp-side-label { font-size: 0.92rem; flex: 1; }
.dp-side-note { font-size: 0.72rem; color: var(--dp-muted); }
.dp-side-done .dp-side-mark { background: var(--dp-green); border-color: var(--dp-green); color: #fff; }
.dp-side-current { background: #eaf3fd; }
.dp-side-current .dp-side-mark { border-color: var(--dp-accent); color: var(--dp-accent-dark); }
.dp-side-current .dp-side-label { font-weight: 700; color: var(--dp-accent-dark); }
.dp-side-current .dp-side-note { color: var(--dp-accent-dark); font-weight: 700; }
.dp-side-todo .dp-side-label { color: var(--dp-muted); }
.dp-side-stat, .dp-side-picks { border-top: 1px solid var(--dp-border); padding-top: 0.9rem; }
.dp-side-stat-label { font-size: 0.82rem; font-weight: 700; color: var(--dp-ink); margin-bottom: 0.45rem; }
.dp-side-muted { font-size: 0.82rem; color: var(--dp-muted); }
.dp-side-track { height: 8px; border-radius: 4px; background: var(--dp-gray-bg); overflow: hidden; }
.dp-side-fill { height: 100%; background: var(--dp-accent); border-radius: 4px; }
.dp-side-chip {
  display: inline-block; margin: 0 0.35rem 0.35rem 0; padding: 0.15rem 0.55rem; border-radius: 999px;
  font-size: 0.78rem; font-weight: 700; background: #eaf3fd; color: var(--dp-accent-dark);
}

.dp-side-finished { border-top: 1px solid var(--dp-border); padding-top: 0.9rem; }
.dp-side-section {
  font-size: 0.72rem; font-weight: 700; letter-spacing: 0.04em; text-transform: uppercase;
  color: var(--dp-muted); margin: 0.85rem 0 0.35rem;
}
.dp-side-req { border-bottom: 1px solid var(--dp-gray-bg); }
.dp-side-req summary {
  display: flex; align-items: center; gap: 0.5rem; padding: 0.4rem 0.1rem;
  cursor: pointer; list-style: none; font-size: 0.86rem; font-weight: 700; color: var(--dp-ink);
}
.dp-side-req summary::-webkit-details-marker { display: none; }
.dp-side-req summary::before {
  content: ""; flex: none; width: 0.45rem; height: 0.45rem; margin: 0 0.3rem 0 0.1rem;
  border-right: 2px solid var(--dp-muted); border-bottom: 2px solid var(--dp-muted);
  transform: rotate(-45deg); transition: transform 0.15s ease;
}
.dp-side-req[open] summary::before { transform: rotate(45deg); margin-top: -0.2rem; }
.dp-side-req summary:hover::before { border-color: var(--dp-accent); }
.dp-side-req summary:hover .dp-side-req-name { color: var(--dp-accent-dark); }
.dp-side-req-name { flex: 1; }
.dp-side-req-count {
  font-size: 0.72rem; font-weight: 700; padding: 0.05rem 0.45rem; border-radius: 999px;
  background: var(--dp-gray-bg); color: var(--dp-gray);
}
.dp-side-req-done .dp-side-req-count { background: var(--dp-green-bg); color: var(--dp-green); }
.dp-side-courses { list-style: none; margin: 0 0 0.5rem; padding: 0 0 0 1.2rem; }
.dp-side-course { display: flex; align-items: flex-start; gap: 0.45rem; font-size: 0.82rem; line-height: 1.35; padding: 0.12rem 0; }
.dp-side-cmark {
  width: 1rem; height: 1rem; flex: none; margin-top: 0.1rem; border-radius: 50%;
  border: 1.5px solid var(--dp-border); font-size: 0.62rem; font-weight: 700;
  display: flex; align-items: center; justify-content: center;
}
.dp-side-course-done .dp-side-cmark { background: var(--dp-green); border-color: var(--dp-green); color: #fff; }
.dp-side-course-now .dp-side-cmark { border-color: var(--dp-accent); color: var(--dp-accent); }
.dp-side-course-done { color: var(--dp-ink); }
.dp-side-course-now { color: var(--dp-accent-dark); }
.dp-side-course-todo { color: var(--dp-muted); }
/* Keep the sidebar fully visible during reruns; show a loading line instead of fading it. */
[data-testid="stSidebar"] [data-stale="true"] { opacity: 1 !important; filter: none !important; }
.dp-side-loading { display: none; align-items: center; gap: 0.5rem; font-size: 0.8rem; color: var(--dp-muted); }
[data-stale="true"] .dp-side-loading { display: flex; }
.dp-side-spin { width: 0.8rem; height: 0.8rem; border: 2px solid var(--dp-line, #d0d7e2); border-top-color: var(--dp-accent); border-radius: 50%; animation: dp-spin 0.8s linear infinite; }
@keyframes dp-spin { to { transform: rotate(360deg); } }

/* Stacked phone-first requirements list (hairline rows, never nested cards) */
.dp-req-list {
  display: flex;
  flex-direction: column;
  margin: 0;
}
.dp-req-row {
  padding: 0.7rem 0.1rem;
  border-bottom: 1px solid var(--dp-surface);
}
.dp-req-row:last-child { border-bottom: none; padding-bottom: 0.2rem; }
.dp-req-row:first-child { padding-top: 0.2rem; }
.dp-req-top {
  display: flex;
  justify-content: space-between;
  align-items: flex-start;
  gap: 0.6rem;
}
.dp-req-name {
  font-weight: 600;
  font-size: 0.92rem;
  color: var(--dp-ink);
  line-height: 1.3;
}
.dp-req-detail {
  margin-top: 0.25rem;
  font-size: 0.84rem;
  color: var(--dp-muted);
  line-height: 1.4;
  max-width: 66ch;
  text-wrap: pretty;
  font-variant-numeric: tabular-nums;
}

/* Signature rule-check verdict panel */
.dp-verdict {
  border-radius: 0.85rem;
  padding: 1.05rem 1.15rem;
  border: 1px solid var(--dp-border);
  margin: 0.75rem 0 1rem;
}
.dp-verdict--pass { background: var(--dp-green-bg); border-color: var(--dp-green-border); }
.dp-verdict--fail { background: var(--dp-red-bg);   border-color: var(--dp-red-border); }
.dp-verdict-head {
  display: flex;
  align-items: center;
  gap: 0.5rem;
  font-weight: 700;
  font-size: 1.02rem;
  line-height: 1.25;
}
.dp-verdict-head::before {
  content: "";
  width: 20px;
  height: 20px;
  flex-shrink: 0;
  background-color: currentColor;
  -webkit-mask-size: contain;
  mask-size: contain;
  -webkit-mask-repeat: no-repeat;
  mask-repeat: no-repeat;
  -webkit-mask-position: center;
  mask-position: center;
}
.dp-verdict--pass .dp-verdict-head { color: var(--dp-green); }
.dp-verdict--pass .dp-verdict-head::before {
  -webkit-mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2.2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z'/%3E%3Cpath d='m9 12 2 2 4-4'/%3E%3C/svg%3E");
  mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2.2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z'/%3E%3Cpath d='m9 12 2 2 4-4'/%3E%3C/svg%3E");
}
.dp-verdict--fail .dp-verdict-head { color: var(--dp-red); }
.dp-verdict--fail .dp-verdict-head::before {
  -webkit-mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2.2' stroke-linecap='round' stroke-linejoin='round'%3E%3Ccircle cx='12' cy='12' r='10'/%3E%3Cline x1='12' y1='8' x2='12' y2='12'/%3E%3Cline x1='12' y1='16' x2='12.01' y2='16'/%3E%3C/svg%3E");
  mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2.2' stroke-linecap='round' stroke-linejoin='round'%3E%3Ccircle cx='12' cy='12' r='10'/%3E%3Cline x1='12' y1='8' x2='12' y2='12'/%3E%3Cline x1='12' y1='16' x2='12.01' y2='16'/%3E%3C/svg%3E");
}
.dp-verdict-checks {
  display: flex;
  flex-wrap: wrap;
  gap: 0.4rem;
  margin-top: 0.7rem;
}
.dp-check-pill {
  display: inline-flex;
  align-items: center;
  gap: 0.3rem;
  font-size: 0.8rem;
  font-weight: 600;
  padding: 0.25rem 0.6rem;
  border-radius: 999px;
  font-variant-numeric: tabular-nums;
}
.dp-check-pill::before {
  content: "";
  width: 13px;
  height: 13px;
  flex-shrink: 0;
  background-color: currentColor;
  -webkit-mask-size: contain;
  mask-size: contain;
  -webkit-mask-repeat: no-repeat;
  mask-repeat: no-repeat;
  -webkit-mask-position: center;
  mask-position: center;
}
.dp-check-pill--ok   { color: var(--dp-green); background: rgba(23, 105, 44, 0.09); }
.dp-check-pill--ok::before {
  -webkit-mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='3' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpolyline points='20 6 9 17 4 12'/%3E%3C/svg%3E");
  mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='3' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpolyline points='20 6 9 17 4 12'/%3E%3C/svg%3E");
}
.dp-check-pill--bad  { color: var(--dp-red);   background: rgba(184, 20, 26, 0.11); }
.dp-check-pill--bad::before {
  -webkit-mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='3' stroke-linecap='round' stroke-linejoin='round'%3E%3Cline x1='18' y1='6' x2='6' y2='18'/%3E%3Cline x1='6' y1='6' x2='18' y2='18'/%3E%3C/svg%3E");
  mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='3' stroke-linecap='round' stroke-linejoin='round'%3E%3Cline x1='18' y1='6' x2='6' y2='18'/%3E%3Cline x1='6' y1='6' x2='18' y2='18'/%3E%3C/svg%3E");
}
.dp-verdict-sub {
  margin-top: 0.65rem;
  font-size: 0.86rem;
  line-height: 1.4;
  text-wrap: pretty;
  font-variant-numeric: tabular-nums;
}
.dp-verdict--pass .dp-verdict-sub { color: var(--dp-green); }
.dp-verdict--fail .dp-verdict-sub { color: var(--dp-red); }
.dp-verdict-note {
  margin-top: 0.45rem;
  font-size: 0.82rem;
  line-height: 1.4;
  color: var(--dp-muted);
  text-wrap: pretty;
}
.dp-verdict-list {
  margin: 0.65rem 0 0;
  padding-left: 1.15rem;
  font-size: 0.88rem;
  line-height: 1.45;
  color: var(--dp-ink);
}

.dp-warn-box {
  border-radius: 0.75rem;
  padding: 0.85rem 1rem;
  border: 1px solid var(--dp-amber-border);
  background: var(--dp-amber-bg);
  color: var(--dp-amber);
  font-size: 0.88rem;
  line-height: 1.45;
  margin: 0 0 1rem;
}
.dp-warn-box strong { color: var(--dp-amber); }
.dp-warn-box ul { margin: 0.4rem 0 0; padding-left: 1.15rem; color: var(--dp-ink); }

/* Quarter plan cards (hairline-divided rows inside each quarter card — no nested cards) */
.dp-quarters {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(min(100%, 300px), 1fr));
  gap: 0.85rem;
  margin: 0.5rem 0 1rem;
}
.dp-qcard {
  border: 1px solid var(--dp-border);
  border-radius: 0.85rem;
  background: var(--dp-bg);
  padding: 0.95rem 1.05rem;
  display: flex;
  flex-direction: column;
}
.dp-qcard-head {
  display: flex;
  justify-content: space-between;
  align-items: baseline;
  gap: 0.5rem;
  padding-bottom: 0.6rem;
  border-bottom: 1px solid var(--dp-border);
}
.dp-qcard-head h3 {
  margin: 0 !important;
  font-size: 1.08rem;
  font-weight: 700;
  color: var(--dp-ink);
}
.dp-qcard-units {
  font-size: 0.84rem;
  font-weight: 600;
  color: var(--dp-muted);
  font-variant-numeric: tabular-nums;
  white-space: nowrap;
}
.dp-qcard-cap {
  font-size: 0.82rem;
  color: var(--dp-amber);
  padding: 0.45rem 0 0.15rem;
}
.dp-qcard-cap--err {
  color: var(--dp-red);
  font-weight: 600;
}
.dp-course-row {
  display: flex;
  flex-direction: column;
  gap: 0.2rem;
  padding: 0.7rem 0;
  border-bottom: 1px solid var(--dp-surface);
}
.dp-course-row:last-child { border-bottom: none; padding-bottom: 0.15rem; }
.dp-course-row--ge .dp-course-code {
  font-weight: 600;
  color: var(--dp-muted);
}
.dp-course-top {
  display: flex;
  justify-content: space-between;
  align-items: baseline;
  gap: 0.5rem;
}
.dp-course-code {
  font-weight: 700;
  font-size: 0.92rem;
  color: var(--dp-ink);
  font-variant-numeric: tabular-nums;
}
.dp-course-units {
  font-size: 0.8rem;
  color: var(--dp-muted);
  font-variant-numeric: tabular-nums;
  white-space: nowrap;
}
.dp-course-title {
  font-size: 0.88rem;
  color: var(--dp-ink);
  line-height: 1.3;
}
.dp-course-meta {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 0.35rem 0.5rem;
  margin-top: 0.15rem;
}
.dp-course-req {
  font-size: 0.8rem;
  color: var(--dp-muted);
  line-height: 1.3;
}
.dp-course-flag {
  font-size: 0.78rem;
  font-weight: 600;
  color: var(--dp-amber);
  margin-top: 0.1rem;
}
.dp-course-flag--err { color: var(--dp-red); }

.dp-after {
  border: 1px solid var(--dp-border);
  border-radius: 0.75rem;
  background: var(--dp-surface);
  padding: 0.85rem 1rem;
  margin: 0.25rem 0 0.9rem;
  font-size: 0.88rem;
  line-height: 1.45;
  color: var(--dp-ink);
  font-variant-numeric: tabular-nums;
}
.dp-after-muted {
  color: var(--dp-muted);
  margin-top: 0.25rem;
  text-wrap: pretty;
}

.dp-hint {
  font-size: 0.86rem;
  color: var(--dp-muted);
  margin: 0.15rem 0 0.4rem;
}

.dp-eval-list {
  display: flex;
  flex-direction: column;
  gap: 0.5rem;
  margin: 0.4rem 0 1rem;
}
.dp-eval-row {
  border: 1px solid var(--dp-border);
  border-radius: 0.65rem;
  padding: 0.7rem 0.9rem;
  background: var(--dp-bg);
}
.dp-eval-top {
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: baseline;
  gap: 0.35rem 0.75rem;
}
.dp-eval-name {
  font-weight: 600;
  font-size: 0.92rem;
  color: var(--dp-ink);
}
.dp-eval-stat {
  font-size: 0.84rem;
  font-weight: 600;
  color: var(--dp-accent-dark);
  font-variant-numeric: tabular-nums;
}
.dp-eval-desc {
  margin-top: 0.25rem;
  font-size: 0.84rem;
  color: var(--dp-muted);
  line-height: 1.42;
  text-wrap: pretty;
}

@media (prefers-reduced-motion: reduce) {
  .stButton button, .stDownloadButton button { transition: none; }
  .stButton button:active, .stDownloadButton button:active { transform: none; }
}
@media (prefers-reduced-transparency: reduce) {
  header[data-testid="stHeader"] {
    background: var(--dp-bg);
    backdrop-filter: none;
    -webkit-backdrop-filter: none;
  }
}
</style>"""

CHECKERS, EXAMPLES = {}, {}


@st.cache_resource(show_spinner="Loading the course catalog…")
def load():
    return P.load_checkers(), P.load_histories()


@st.cache_resource(show_spinner="Ranking courses for you…")
def load_ranker():
    """Course-ranking random forest, trained on anonymous histories using ml/params.json."""
    return Ranker.train(CHECKERS, EXAMPLES)


@st.cache_resource(show_spinner="Checking when courses are offered…")
def load_offering():
    """Course-offering random forest, trained on the Winter 2027 schedule (ml/offering.py)."""
    return OfferingModel.train(P.load_json(P.INDEX)["courses"])


@st.cache_resource(show_spinner="Matching courses to your interests…")
def load_matchers():
    return P.load_matchers(CHECKERS)


@st.cache_resource(show_spinner="Loading class times…")
def load_class_times():
    return load_times()


def load_keys():
    P.load_env()
    try:
        for k in (*P.API_KEYS.values(), "APP_PASSWORD"):
            if k in st.secrets:
                os.environ.setdefault(k, st.secrets[k])
    except FileNotFoundError:
        pass


def require_password():
    password = os.environ.get("APP_PASSWORD")
    if not password or st.session_state.get("unlocked"):
        return
    entered = st.text_input("Password", type="password", help="Ask the DegreePath team for the showcase password.")
    if entered and hmac.compare_digest(entered.encode(), password.encode()):
        st.session_state.unlocked = True
        st.rerun()
    if entered:
        st.error("That password didn't match.")
    st.stop()


def next_quarters(after, n=6):
    year, i = after
    out = []
    while len(out) < n:
        i += 1
        if i > 3:
            year, i = year + 1, 0
        if i != ORDER["Summer"]:
            out.append(f"{list(ORDER)[i]} {year}")
    return out


def parse_record(text):
    terms, bad = [], []
    for line in filter(str.strip, text.splitlines()):
        label, sep, codes = line.partition(":")
        if not sep or not (quarter(label) or "credit" in label.lower()):
            bad.append(line.strip())
            continue
        term = {
            "term": re.sub(r"\s*\(in progress\)", "", label, flags=re.I).strip(),
            "courses": [norm(c) for c in re.split(r"[,;]", codes) if c.strip()],
        }
        if "in progress" in label.lower():
            term["status"] = "in progress"
        terms.append(term)
    return terms, bad


def ge_mix(plan_terms, ge_units, quarters_left, workload):
    """How many major courses and GE slots each planned quarter gets, as {term: (major, ge)}."""
    ordered = sorted(plan_terms, key=lambda t: quarter(t) or (0, 0))
    major, ge = WORKLOAD[workload]
    if ge_units is None:
        return {t: (major, ge) for t in ordered}
    left = math.ceil(ge_units / 4)
    pace = math.ceil(left / max(quarters_left, 1))
    mix = {}
    for t in ordered:
        n = min(max(ge, pace), left, 2)
        mix[t] = (4 - n, n) if n else (3 if workload == "Lighter" else 4, 0)
        left -= n
    return mix


def example_label(chk, h):
    """Human-readable label for an anonymous example student."""
    done, cur = history_courses(h)
    res = chk.audit(done | cur, h.get("track"))
    met, total = sum(r.satisfied for r in res), len(res)
    parts = []
    if h.get("track"):
        track = h["track"].replace("Statistics B.S. (Statistical Data Science track)", "Stats (Data Science)")
        parts.append(track)
    prefix = "Transfer, " if h.get("transfer_student") else ""
    parts.append(f"{prefix}entered {h['entered']}" if h.get("entered") else "Example student")
    status = f"{met} of {total} reqs met" + (" (complete)" if met == total else "")
    return f"{' · '.join(parts)} — {status}"


def course_requirement_label(chk, code, track, missing_ids=None):
    """Plain-English requirement name(s) that `code` satisfies on `track`."""
    for ids in (missing_ids, None):
        fixed, picks = [], []
        for r in chk.requirements:
            check = chk._on_track(r["check"], track)
            if check is None:
                continue
            if ids is not None and r["id"] not in ids:
                continue
            if fits(check, code, track):
                (picks if is_pick(check, track) else fixed).append(r["name"])
        matched = fixed or picks
        if matched:
            return ", ".join(dict.fromkeys(matched))
    return "Additional elective / prerequisite"


def clean_elective_reason(r):
    if r.get("because"):
        return r["because"]
    parts = [p.strip() for p in (r.get("why") or "").split(";") if p.strip() and p.strip().lower() != "counts toward a missing elective"]
    return "; ".join(parts).capitalize() if parts else "Eligible based on your completed courses"


def format_units(raw):
    raw = str(raw or "").strip()
    if not raw:
        return "units TBD"
    if "-" in raw:
        return f"{raw.replace('-', '–')} units (varies)"
    return f"{raw} unit" if raw == "1" else f"{raw} units"


def humanize_missing(text):
    return re.sub(r"\s*\|\s*", " or ", text or "")


def humanize_refs(text, chk):
    """Replace internal [REQ-n] and [POL-n] IDs with plain names and strip raw JSON blocks."""
    cleaned = re.sub(r"```json\s*\{.*?\}\s*```", "", text, flags=re.S).strip()
    lookup = {r["id"]: r["name"] for r in chk.requirements}
    lookup.update({p["id"]: p["title"] for p in chk.data.get("policies", [])})

    def repl(match):
        ids = [i.strip() for i in match.group(1).split(",")]
        names = [lookup.get(i, i) for i in ids]
        return f"({', '.join(names)})"

    return REF_RE.sub(repl, cleaned)


def badge_html(text, label_key=None):
    tone = BADGE_TONE.get(label_key or text, "gray")
    return f'<span class="dp-badge dp-badge--{tone}">{escape(text)}</span>'


def offering_legend_html():
    return (
        '<div class="dp-legend">'
        '<span>Offering likelihood:</span>'
        f'{badge_html("Scheduled / High", "High")}'
        f'{badge_html("Medium", "Medium")}'
        f'{badge_html("Low / Not scheduled", "Low")}'
        f'{badge_html("No data (<3 quarters)", "No data")}'
        '</div>'
    )


def render_requirements_html(results):
    rows = []
    for r in results:
        status = badge_html("Done", "High") if r.satisfied else badge_html("Missing", "Medium")
        detail = ", ".join(r.used) if r.satisfied else humanize_missing(r.missing)
        rows.append(
            '<div class="dp-req-row">'
            '<div class="dp-req-top">'
            f'<span class="dp-req-name">{escape(r.name)}</span>'
            f'{status}'
            '</div>'
            f'<div class="dp-req-detail">{escape(detail)}</div>'
            '</div>'
        )
    return f'<div class="dp-req-list">{"".join(rows)}</div>'


def candidate_time_codes(chk, hist, ranked, chosen):
    """Scoped untaken course codes to include in the meeting-times prompt block."""
    done, current = history_courses(hist)
    taken = done | current
    codes = [r["code"] for r in (ranked or [])] + list(chosen or [])
    track = hist.get("track")
    missing_ids = {r.id for r in chk.audit(taken, track) if not r.satisfied}
    for r in chk.requirements:
        if r["id"] not in missing_ids:
            continue
        check = chk._on_track(r["check"], track)
        if check is None or is_pick(check, track):
            continue
        for c in r.get("courses") or ():
            nc = norm(c)
            if nc not in taken:
                codes.append(nc)
    if not ranked:
        for c in chk.data.get("courses") or ():
            nc = norm(c["code"])
            if nc not in taken:
                codes.append(nc)
    return list(dict.fromkeys(norm(c) for c in codes))


def evaluate_clashes(plan, times):
    """Run deterministic meeting-time clash check and count planned courses with published times."""
    res = find_clashes(plan, times)
    checked = 0
    total = 0
    for term, codes in plan.items():
        term_times = times.get(term, {})
        for code in dict.fromkeys(codes):
            total += 1
            if any(term_times.get(code, {}).values()):
                checked += 1
    return {
        "clashes": res["clashes"],
        "unchecked": res["unchecked"],
        "checked_courses": checked,
        "total_courses": total,
    }


def variant_label(name, term_count):
    if name == "Plan A":
        return "Plan A · Best fit"
    if name == "Plan B":
        return "Plan B · Alt electives"
    if name == "Plan C":
        return "Plan C · Alt mix" if term_count < 2 else "Plan C · Alt order"
    return name


def merge_alternative_results(existing_variants, alt_results, term_count):
    """Deduplicate completed alternative plans against existing variants. Returns (variants, errors, skipped_dups)."""
    merged = dict(existing_variants)
    seen_sigs = set()
    for entry in merged.values():
        sig = P.plan_signature(P.parse_plan(entry["reply"])) if entry.get("reply") else None
        if sig is not None:
            seen_sigs.add(sig)
    errors = []
    skipped_dups = 0
    for name, item in alt_results.items():
        if item.get("error") or not item.get("reply"):
            errors.append(f"{name}: {item.get('error') or 'no reply returned'}")
            continue
        sig = P.plan_signature(P.parse_plan(item["reply"]))
        if sig is not None and sig in seen_sigs:
            skipped_dups += 1
            continue
        if sig is not None:
            seen_sigs.add(sig)
        merged[name] = {
            "label": variant_label(name, term_count),
            "reply": item["reply"],
            "usage": item["usage"],
            "model": item["used_model"],
            "error": None,
        }
    return merged, errors, skipped_dups


def render_verdict_html(report, offering_summary, clash_info=None):
    clashes = (clash_info or {}).get("clashes") or []
    unchecked = (clash_info or {}).get("unchecked") or []
    checked_courses = (clash_info or {}).get("checked_courses", 0)
    passed = not report.problems and not clashes
    cls = "dp-verdict--pass" if passed else "dp-verdict--fail"
    if passed:
        title = (
            "Verified against 2026-27 catalog rules & class times"
            if checked_courses > 0
            else "Verified against 2026-27 catalog rules"
        )
    elif report.problems and clashes:
        title = (
            f"{len(report.problems)} rule problem{'' if len(report.problems) == 1 else 's'} & "
            f"{len(clashes)} time clash{'' if len(clashes) == 1 else 'es'} — review before enrolling"
        )
    elif clashes:
        title = f"{len(clashes)} class time clash{'' if len(clashes) == 1 else 'es'} found — review before enrolling"
    else:
        title = f"{len(report.problems)} rule problem{'' if len(report.problems) == 1 else 's'} found — review before enrolling"
    why_texts = [p.why for p in report.problems]
    checks = [
        ("Catalog courses", not any("not in catalog" in w for w in why_texts)),
        ("Prerequisites met", not any("prerequisites" in w for w in why_texts)),
        ("No repeats", not any("already taken" in w or "no credit" in w for w in why_texts)),
        ("Within 19-unit cap", not any("unit cap" in w for w in why_texts)),
        ("Requested quarters", not any(w.startswith("quarter ") for w in why_texts)),
    ]
    if clash_info is not None and (clashes or checked_courses > 0):
        checks.append(("No time clashes", not clashes))
    pills = "".join(
        f'<span class="dp-check-pill {"dp-check-pill--ok" if ok else "dp-check-pill--bad"}">'
        f'{escape(label)}</span>'
        for label, ok in checks
    )
    prob_list = ""
    all_issues = [str(p) for p in report.problems] + list(clashes)
    if all_issues:
        items = "".join(f"<li>{escape(issue)}</li>" for issue in all_issues)
        prob_list = f'<ul class="dp-verdict-list">{items}</ul>'
    sub = f'<div class="dp-verdict-sub"><strong>Offering confidence:</strong> {escape(offering_summary)}</div>' if offering_summary else ""
    times_note = ""
    if clash_info is not None:
        if unchecked:
            times_note = (
                '<div class="dp-verdict-note"><strong>Class times not checked:</strong> '
                f'{escape(" ".join(unchecked))} Confirm sections and GEs in Schedule Builder.</div>'
            )
        elif checked_courses > 0:
            times_note = (
                '<div class="dp-verdict-note">Class times checked against published UC Davis schedules '
                '(GE slots aren\'t checked).</div>'
            )
    parts = [
        f'<div class="dp-verdict {cls}">'
        f'<div class="dp-verdict-head"><span>{escape(title)}</span></div>'
        f'<div class="dp-verdict-checks">{pills}</div>'
        f'{prob_list}{sub}{times_note}'
        '</div>'
    ]
    if report.warnings:
        items = "".join(f"<li>{escape(str(w))} — check Schedule Builder before registering.</li>" for w in report.warnings)
        parts.append(
            '<div class="dp-warn-box">'
            '<strong>Offering warnings</strong>'
            f'<ul>{items}</ul>'
            '</div>'
        )
    return "".join(parts)


def build_plan_cards_data(chk, hist, plan, mix, offering, report, clash_info=None):
    """Structured per-quarter data for both quarter cards and the advisor download."""
    done, current = history_courses(hist)
    running_done = set(done | current)
    track = hist.get("track")
    before_missing = {r.id for r in chk.audit(running_done, track) if not r.satisfied}
    prob_map = {}
    for p in report.problems:
        if p.code:
            prob_map.setdefault((p.term, norm(p.code)), []).append(p.why)
    warn_map = {}
    for w in report.warnings:
        if w.code:
            warn_map.setdefault((w.term, norm(w.code)), []).append(w.why)
    all_clashes = (clash_info or {}).get("clashes") or []

    cards = []
    for term, raw_codes in chronological(plan):
        codes = [norm(c) for c in raw_codes]
        rows = []
        for code in codes:
            course = chk.courses.get(code)
            units_str = course["units"] if course else "?"
            title = course["title"] if course else "Not found in 2026-27 catalog"
            req_name = course_requirement_label(chk, code, track, before_missing) if course else "Unrecognized code"
            off_label = offering.predict(course or {"code": code}, term)["label"]
            met = prereq_met(course.get("prerequisites", ""), running_done, codes) if course else None
            flags = []
            for reason in prob_map.get((term, code), []):
                flags.append(("err", reason.capitalize()))
            if course and met is None and not prob_map.get((term, code)):
                flags.append(("warn", "Confirm non-course prerequisites in catalog"))
            for reason in warn_map.get((term, code), []):
                flags.append(("warn", "Not offered in this season recently — check Schedule Builder"))
            rows.append({
                "code": code,
                "title": title,
                "units_display": format_units(units_str),
                "req": req_name,
                "offering": off_label,
                "flags": flags,
            })
        ge_slots = (mix or {}).get(term, (0, 0))[1]
        total_units = report.term_units.get(term, 0.0)
        cap_note = None
        if total_units > PASS_TWO:
            cap_note = "Over the 19-unit registration cap"
        elif total_units > PASS_ONE:
            cap_note = "Over 17 units — add the last course in Pass Two"
        elif total_units < FULL_TIME:
            cap_note = "Under 12 units (minimum for full-time status)"
        term_clashes = [msg.removeprefix(f"{term}: ") for msg in all_clashes if msg.startswith(f"{term}:")]
        cards.append({
            "term": term,
            "rows": rows,
            "ge_slots": ge_slots,
            "total_units": total_units,
            "cap_note": cap_note,
            "clashes": term_clashes,
        })
        running_done |= set(codes)
    return cards


def render_quarter_cards_html(cards):
    blocks = []
    for q in cards:
        units_txt = f"{q['total_units']:g} units" + (" (est.)" if q["ge_slots"] else "")
        cap_html = f'<div class="dp-qcard-cap">{escape(q["cap_note"])}</div>' if q["cap_note"] else ""
        clash_html = "".join(
            f'<div class="dp-qcard-cap dp-qcard-cap--err">Time clash: {escape(msg)}</div>'
            for msg in q.get("clashes") or ()
        )
        row_html = []
        for c in q["rows"]:
            flag_html = "".join(
                f'<div class="dp-course-flag{" dp-course-flag--err" if kind == "err" else ""}">{escape(msg)}</div>'
                for kind, msg in c["flags"]
            )
            row_html.append(
                '<div class="dp-course-row">'
                '<div class="dp-course-top">'
                f'<span class="dp-course-code">{escape(c["code"])}</span>'
                f'<span class="dp-course-units">{escape(c["units_display"])}</span>'
                '</div>'
                f'<div class="dp-course-title">{escape(c["title"])}</div>'
                '<div class="dp-course-meta">'
                f'<span class="dp-course-req">{escape(c["req"])}</span>'
                f'{badge_html(c["offering"])}'
                '</div>'
                f'{flag_html}'
                '</div>'
            )
        for _ in range(q["ge_slots"]):
            row_html.append(
                '<div class="dp-course-row dp-course-row--ge">'
                '<div class="dp-course-top">'
                '<span class="dp-course-code">GE course (your choice)</span>'
                '<span class="dp-course-units">~4 units</span>'
                '</div>'
                '<div class="dp-course-req">General Education slot — pick any course that fills your remaining GEs</div>'
                '</div>'
            )
        blocks.append(
            '<section class="dp-qcard">'
            f'<div class="dp-qcard-head"><h3>{escape(q["term"])}</h3>'
            f'<span class="dp-qcard-units">{escape(units_txt)}</span></div>'
            f'{cap_html}{clash_html}'
            f'{"".join(row_html)}'
            '</section>'
        )
    return f'<div class="dp-quarters">{"".join(blocks)}</div>'


def build_advisor_export(major_name, hist, cards, report, offering_summary, clash_info=None, variant_label_txt=None):
    """Plain-text summary ready to save, print, or email to an academic advisor."""
    header = f"DegreePath Plan ({variant_label_txt}) — {major_name}" if variant_label_txt else f"DegreePath Plan — {major_name}"
    lines = [
        header,
        f"Generated {date.today().isoformat()} from the 2026-27 UC Davis General Catalog",
    ]
    if hist.get("track"):
        lines.append(f"Track: {hist['track']}")
    lines += [
        "",
        "IMPORTANT: DegreePath is a planning aid, not an official degree audit.",
        "Please confirm prerequisites, GE requirements, and course availability with your advisor.",
        "",
        "RULE CHECK",
        "----------",
    ]
    if not report.problems:
        lines.append("PASS — No rule problems found (every course is in the 2026-27 catalog, prerequisites met, no repeats, within 19-unit cap).")
    else:
        lines.append(f"PROBLEMS FOUND ({len(report.problems)}):")
        for p in report.problems:
            lines.append(f"  - {p}")
    if clash_info is not None:
        if clash_info.get("clashes"):
            lines.append(f"TIME CLASHES FOUND ({len(clash_info['clashes'])}):")
            for msg in clash_info["clashes"]:
                lines.append(f"  - {msg}")
        elif clash_info.get("checked_courses", 0) > 0:
            lines.append("CLASS TIMES: PASS — No meeting-time clashes found among checked courses.")
        for note in clash_info.get("unchecked") or ():
            lines.append(f"  Note: {note}")
    if report.warnings:
        lines.append("Offering warnings (check Schedule Builder):")
        for w in report.warnings:
            lines.append(f"  - {w}")
    if offering_summary:
        lines.append(f"Offering confidence: {offering_summary}")

    lines += ["", "PLANNED QUARTERS", "----------------"]
    for q in cards:
        u = f"{q['total_units']:g} units" + (" (est., includes GEs)" if q["ge_slots"] else "")
        lines.append(f"\n{q['term']} ({u})")
        if q["cap_note"]:
            lines.append(f"  Note: {q['cap_note']}")
        for msg in q.get("clashes") or ():
            lines.append(f"  ! Time clash: {msg}")
        for c in q["rows"]:
            lines.append(f"  * {c['code']} — {c['title']} ({c['units_display']})")
            lines.append(f"    Requirement: {c['req']} | Offering: {c['offering']}")
            for _, msg in c["flags"]:
                lines.append(f"    ! {msg}")
        for _ in range(q["ge_slots"]):
            lines.append("  * GE course (your choice) (~4 units)")

    after_met = sum(r.satisfied for r in report.results)
    still_missing = [f"{r.name}: {humanize_missing(r.missing)}" for r in report.results if not r.satisfied]
    lines += [
        "",
        "PROGRESS AFTER THIS PLAN",
        "------------------------",
        f"Major requirements covered: {after_met} of {len(report.results)}",
    ]
    if report.total_units is not None:
        lines.append(f"Projected total units: {report.total_units:g} of 180 needed (excluding unplanned GEs)")
    if still_missing:
        lines.append("Still remaining:")
        for item in still_missing:
            lines.append(f"  - {item}")
    else:
        lines.append("All major requirements covered.")

    if hist.get("terms"):
        lines += ["", "COURSE RECORD USED", "------------------", *P.term_lines(hist)]
    if hist.get("notes"):
        lines += ["Notes: " + "; ".join(hist["notes"])]
    return "\n".join(lines) + "\n"


def run_plan_job(job, system, prompt):
    """Background worker for streaming plan generation; touches no Streamlit APIs."""
    def on_event(kind, payload):
        if kind == "phase":
            job["phase"] = payload
        elif kind == "thinking":
            job["phase"] = "thinking"
            job["thinking_chars"] += len(payload)
        elif kind == "text":
            job["phase"] = "writing"
            job["text_chars"] += len(payload)
        elif kind == "fallback":
            job["fallback_from"] = job["used_model"]
            job["used_model"] = payload
            job["phase"] = "connecting"

    try:
        reply, usage, used = P.stream_ask_with_fallback(
            job["model"],
            system,
            [prompt],
            on_event=on_event,
            cancel_check=lambda: job["cancelled"],
        )
        if job["cancelled"]:
            job["phase"] = "cancelled"
        else:
            job["reply"] = reply
            job["usage"] = usage
            job["used_model"] = used
            job["phase"] = "done"
    except P.Cancelled:
        job["phase"] = "cancelled"
    except (RuntimeError, OSError, KeyError) as e:
        job["error"] = str(e)
        job["phase"] = "error"
    finally:
        job["done"] = True


def run_alt_jobs(alt_job, system, prompts):
    """Background worker for streaming Plan B and Plan C in parallel without using Gemini fallback quota."""
    def run_one(name, prompt):
        state = alt_job["variants"][name]

        def on_event(kind, payload):
            if kind == "phase":
                state["phase"] = payload
            elif kind == "thinking":
                state["phase"] = "thinking"
                state["thinking_chars"] += len(payload)
            elif kind == "text":
                state["phase"] = "writing"
                state["text_chars"] += len(payload)

        try:
            reply, usage, used = P.stream_ask_with_fallback(
                alt_job["model"],
                system,
                [prompt],
                on_event=on_event,
                cancel_check=lambda: alt_job["cancelled"],
                fallback=None,
            )
            if alt_job["cancelled"]:
                state["phase"] = "cancelled"
            else:
                state["reply"] = reply
                state["usage"] = usage
                state["used_model"] = used
                state["phase"] = "done"
        except P.Cancelled:
            state["phase"] = "cancelled"
        except (RuntimeError, OSError, KeyError) as e:
            state["error"] = str(e)
            state["phase"] = "error"
        finally:
            state["done"] = True

    try:
        if prompts:
            with ThreadPoolExecutor(len(prompts)) as pool:
                futs = [pool.submit(run_one, name, prompt) for name, prompt in prompts.items()]
                for fut in futs:
                    fut.result()
    finally:
        alt_job["done"] = True


def load_example(major):
    ex_id = st.session_state.get(f"example_{major}", "")
    h = EXAMPLES.get(ex_id)
    if h:
        text = "\n".join(P.term_lines(h))
        st.session_state.record = text
        st.session_state._example_record = text
        st.session_state._example_equivalents = dict(h.get("equivalents") or {})
        st.session_state.units = h.get("units_completed")
        if h.get("track"):
            st.session_state[f"track_{h['major']}"] = h["track"]


RECORD_FIELDS = ("record", "units", "notes", "_example_record", "_example_equivalents")


def switch_major():
    """Give each major its own record: stash the old major's inputs and bring back the new one's.

    Switching back restores what the student typed, so a mistaken tap in the Major menu loses nothing.
    """
    ss = st.session_state
    old, new = ss.get("_major"), ss.major_select
    if old and old != new:
        saved = {k: ss.get(k) for k in RECORD_FIELDS}
        saved["picks"] = {k: v for k, v in ss.items() if k.startswith(f"add_{old}_") and v}
        saved["example"] = ss.get(f"example_{old}", "")
        ss[f"_saved_{old}"] = saved
    clear_record(new)
    if saved := ss.pop(f"_saved_{new}", None):
        for k in RECORD_FIELDS:
            ss[k] = saved[k]
        ss.update(saved["picks"])
        ss[f"example_{new}"] = saved["example"]
    ss._major = new


def load_oasis():
    record, units = parse_oasis(st.session_state.get("oasis", ""))
    if not record:
        st.session_state.oasis_error = True
        return
    st.session_state.oasis_error = False
    st.session_state.record = record
    st.session_state._example_record = None
    st.session_state._example_equivalents = {}
    if units is not None:
        st.session_state.units = units


def clear_record(major):
    st.session_state.record = ""
    st.session_state.units = None
    st.session_state.notes = ""
    st.session_state[f"example_{major}"] = ""
    st.session_state._example_record = None
    st.session_state._example_equivalents = {}
    if old_alt := st.session_state.pop("alt_job", None):
        old_alt["cancelled"] = True
    st.session_state.pop("active_variant", None)
    st.session_state.pop("result", None)
    st.session_state.pop("plan_error", None)
    for k in list(st.session_state):
        if k.startswith(f"add_{major}_"):
            st.session_state[k] = False


def added(code, key):
    st.toast(f"{'Added' if st.session_state[key] else 'Removed'} {code}")


def offering_labels(chk, code, terms):
    course = chk.courses.get(code, {"code": code})
    return {t: load_offering().predict(course, t)["label"] for t in terms}


@st.fragment(run_every=0.5)
def render_plan_job_status():
    job = st.session_state.get("plan_job")
    if not job:
        return
    elapsed = int(time.time() - job["started"])
    if not job["done"]:
        with st.status(f"Building and checking your plan ({elapsed}s)…", expanded=True, state="running"):
            st.markdown("1. **Done** — Checked your courses and remaining requirements")
            if job["ranked_count"]:
                st.markdown(f"2. **Done** — Shortlisted {job['ranked_count']} eligible courses with offering likelihood")
            else:
                st.markdown("2. **Done** — Prepared catalog rules for your major")
            if job["fallback_from"]:
                st.caption(f"Primary planner didn't respond; switched to {MODELS[job['used_model']]}.")
            if job["phase"] == "writing":
                st.markdown(f"3. **In progress** — Drafting your quarter schedule ({job['text_chars']:,} chars)…")
            elif job["phase"] == "thinking":
                st.markdown(f"3. **In progress** — Checking prerequisites, offerings, and unit caps ({elapsed}s)…")
            else:
                st.markdown(f"3. **In progress** — Contacting planner ({elapsed}s)…")
            st.markdown("4. **Next** — Verify every course against 2026-27 catalog rules & class times")
            st.caption("Keep this tab open — this usually takes 40 to 90 seconds. Editing other fields won't cancel this run.")
            if st.button("Cancel", key=f"cancel_job_{job['id']}"):
                job["cancelled"] = True
                st.session_state.pop("plan_job", None)
                st.rerun(scope="app")
        return

    st.session_state.pop("plan_job", None)
    if job["phase"] == "cancelled":
        st.rerun(scope="app")
    elif job["phase"] == "error":
        st.session_state["plan_error"] = job["error"]
        st.rerun(scope="app")
    else:
        st.session_state.pop("plan_error", None)
        st.session_state.pop("active_variant", None)
        st.session_state["result"] = {
            "id": job["id"],
            "major": job["major"],
            "model": job["used_model"],
            "requested_model": job["model"],
            "hist": job["hist"],
            "terms": job["terms"],
            "mix": job["mix"],
            "input_sig": job["input_sig"],
            "extra": job.get("extra", ""),
            "times_text": job.get("times_text", ""),
            "reply": job["reply"],
            "usage": job["usage"],
            "variants": {
                "Plan A": {
                    "label": variant_label("Plan A", len(job["terms"])),
                    "reply": job["reply"],
                    "usage": job["usage"],
                    "model": job["used_model"],
                    "error": None,
                }
            },
            "alt_ran": False,
            "alt_errors": [],
            "alt_skipped_dups": 0,
        }
        st.rerun(scope="app")


@st.fragment(run_every=0.5)
def render_alt_job_status():
    alt_job = st.session_state.get("alt_job")
    if not alt_job:
        return
    elapsed = int(time.time() - alt_job["started"])
    if not alt_job["done"]:
        with st.status(f"Building 2 alternative plans ({elapsed}s)…", expanded=True, state="running"):
            for name, state in alt_job["variants"].items():
                label = variant_label(name, alt_job["term_count"])
                if state["phase"] == "done":
                    st.markdown(f"- **{label}** — Done")
                elif state["phase"] == "error":
                    st.markdown(f"- **{label}** — Failed")
                elif state["phase"] == "writing":
                    st.markdown(f"- **{label}** — Drafting schedule ({state['text_chars']:,} chars)…")
                elif state["phase"] == "thinking":
                    st.markdown(f"- **{label}** — Checking alternatives and rules ({elapsed}s)…")
                else:
                    st.markdown(f"- **{label}** — Contacting planner ({elapsed}s)…")
            st.caption("Both alternatives stream in parallel and reuse your cached catalog (~30 to 60 seconds).")
            if st.button("Cancel alternatives", key=f"cancel_alt_{alt_job['id']}"):
                alt_job["cancelled"] = True
                st.session_state.pop("alt_job", None)
                st.rerun(scope="app")
        return

    st.session_state.pop("alt_job", None)
    r = st.session_state.get("result")
    if not alt_job["cancelled"] and r and r.get("id") == alt_job["result_id"]:
        merged, errors, skipped = merge_alternative_results(r["variants"], alt_job["variants"], len(r["terms"]))
        r["variants"] = merged
        r["alt_errors"] = errors
        r["alt_skipped_dups"] = skipped
        r["alt_ran"] = True
    st.rerun(scope="app")


def _plural_missing(text):
    """Checker text like "2 more Track-Specific Depth Elective(s)" -> "2 more track-specific depth electives"."""
    def fix(m):
        n, noun = int(m.group(1)), m.group(2)
        return f"{n} more {noun}{'' if n == 1 else 's'}"
    return re.sub(r"(\d+) more ([^;]*?)\(s\)", fix, text)


def _describe_option(node):
    """Short label for one option of an "any", e.g. "PHY 007A–C" or "BIS 102 + BIS 103"."""
    if isinstance(node, str):
        return norm(node)
    parts = node.get("all") if isinstance(node, dict) else None
    if parts and all(isinstance(p, str) for p in parts):
        codes = [norm(p) for p in parts]
        stem = os.path.commonprefix(codes)
        if len(codes) > 2 and len(stem) >= len(codes[0]) - 1:
            return f"{codes[0]}–{codes[-1][len(stem):]}"
        return " + ".join(codes)
    return None


def requirement_slots(chk, node, done, current, track, result=None, elsewhere=frozenset()):
    """Flatten one requirement's check into (label, state) rows; state is "done", "now" or "todo".

    A single course is one row. "all" lists every part. "any" shows the option the student took, or one
    row naming the options. A pick list ("pick N from ...") shows the courses counted toward it plus one row
    per thing still missing, using the audit's own result when it is the whole requirement. `elsewhere` holds
    courses another requirement already counts, so a course is never shown under two requirements.
    """
    taken = (done | current) - elsewhere

    def state(code):
        return "done" if code in done else "now" if code in current else "todo"

    def again(n):
        return requirement_slots(chk, n, done, current, track, elsewhere=elsewhere)

    if node is None:
        return []
    if isinstance(node, str):
        code = norm(node)
        return [(code, state(code))]
    if "by_track" in node:
        return again(chk._on_track(node, track))
    if "all" in node:
        return [row for n in node["all"] for row in again(n)]
    if "any" in node:
        options = node["any"]
        for n in options:
            if chk._eval(n, taken, set(), track).satisfied:
                return again(n)
        if all(isinstance(n, str) for n in options):
            codes = [norm(n) for n in options]
            if len(codes) <= 3:
                label = codes[0] if len(codes) == 1 else ", ".join(codes[:-1]) + " or " + codes[-1]
            else:
                label = f"1 of {len(codes)} options, e.g. {codes[0]}"
            return [(label, "todo")]
        # Options that are themselves groups (an emphasis area, a course series): show the one with most progress
        evals = [(chk._eval(n, taken, set(), track), n) for n in options]
        best, node_best = max(evals, key=lambda e: len(e[0].used))
        if best.used:
            return again(node_best)
        labels = [_describe_option(n) for n in options]
        if len(options) <= 3 and all(labels):
            return [(" or ".join(labels), "todo")]
        return [(f"Choose 1 of {len(options)} options (see the catalog)", "todo")]
    outcome = result or chk._eval(node, taken, set(), track)
    rows = [(c, state(c)) for c in outcome.used]
    if not outcome.satisfied and outcome.missing:
        for part in _plural_missing(outcome.missing).split("; "):
            rows.append((part[0].upper() + part[1:], "todo"))
    return rows


def requirement_groups(chk, results, done, current, track):
    """[(section, [(name, satisfied, rows)])] in catalog order, for the sidebar's course list."""
    by_id = {r.id: r for r in results}
    sections = {}
    for req in chk.requirements:
        res = by_id.get(req["id"])
        if res is None:
            continue
        check = chk._on_track(req["check"], track)
        whole = res if isinstance(check, dict) and ("pick" in check or "pick_sets" in check) else None
        elsewhere = frozenset(c for r in results if r.id != res.id for c in r.used)
        rows = requirement_slots(chk, check, done, current, track, whole, elsewhere)
        name = re.sub(r"\s*\([^)]*only\)", "", res.name)
        sections.setdefault(req.get("section") or "Requirements", []).append((name, res.satisfied, rows))
    return list(sections.items())


def render_side_groups(groups):
    marks = {"done": "✓", "now": "◐", "todo": ""}
    out = ['<div class="dp-side-finished"><div class="dp-side-stat-label">Your requirements</div>']
    for section, reqs in groups:
        out.append(f'<div class="dp-side-section">{escape(section)}</div>')
        for name, satisfied, rows in reqs:
            have = sum(state == "done" for _, state in rows)
            items = "".join(
                f'<li class="dp-side-course dp-side-course-{state}"><span class="dp-side-cmark">{marks[state]}</span>'
                f"<span>{escape(label)}</span></li>"
                for label, state in rows
            )
            badge = "✓" if satisfied else f"{have}/{len(rows)}"
            out.append(
                f'<details class="dp-side-req{" dp-side-req-done" if satisfied else ""}">'
                f'<summary><span class="dp-side-req-name">{escape(name)}</span>'
                f'<span class="dp-side-req-count">{badge}</span></summary>'
                f'<ul class="dp-side-courses">{items}</ul></details>'
            )
    out.append("</div>")
    return "".join(out)


def render_sidebar(major_name, has_record, has_interests, chosen, met, total, groups, planning, planned):
    """Step list with live progress in the sidebar; each step links to its section."""
    steps = [
        ("record", "Your record", has_record, False),
        ("interests", "Your interests", has_interests, True),
        ("standing", "Where you stand", has_record, False),
        ("electives", "Recommended electives", bool(chosen), True),
        ("plan", "Your plan", planned, False),
    ]
    current = next((a for a, _, done, optional in steps if not done and not optional), None)
    rows = []
    for i, (anchor, label, done, optional) in enumerate(steps, 1):
        if done:
            state, mark, note = "done", "✓", ""
        elif anchor == current:
            state, mark, note = "current", str(i), "Building…" if planning and anchor == "plan" else "Next"
        else:
            state, mark, note = "todo", str(i), "Optional" if optional else ""
        rows.append(
            f'<a class="dp-side-step dp-side-{state}" href="#{anchor}">'
            f'<span class="dp-side-mark">{mark}</span>'
            f'<span class="dp-side-label">{escape(label)}</span>'
            + (f'<span class="dp-side-note">{note}</span>' if note else "")
            + "</a>"
        )
    pct = round(100 * met / total) if total else 0
    summary = (
        f'<div class="dp-side-stat"><div class="dp-side-stat-label">{met} of {total} major requirements met</div>'
        f'<div class="dp-side-track"><div class="dp-side-fill" style="width:{pct}%"></div></div></div>'
        if total else '<div class="dp-side-stat dp-side-muted">Add your courses to see your progress.</div>'
    )
    finished = render_side_groups(groups) if groups else ""
    picks = (
        f'<div class="dp-side-picks"><div class="dp-side-stat-label">Electives added ({len(chosen)})</div>'
        + "".join(f'<span class="dp-side-chip">{escape(c)}</span>' for c in chosen)
        + "</div>"
        if chosen else ""
    )
    with st.sidebar:
        st.html(
            '<div class="dp-side">'
            '<div class="dp-side-title">DegreePath</div>'
            f'<div class="dp-side-major">{escape(major_name)}</div>'
            f'<nav class="dp-side-steps" aria-label="Planning steps">{"".join(rows)}</nav>'
            f"{summary}{finished}{picks}"
            '<div class="dp-side-loading" role="status">'
            '<span class="dp-side-spin"></span>Loading met requirements…</div></div>'
        )


def main():
    global CHECKERS, EXAMPLES
    st.set_page_config(
        page_title="DegreePath",
        page_icon=":material/school:",
        layout="centered",
        initial_sidebar_state="auto",
    )
    st.html(STYLE)
    CHECKERS, EXAMPLES = load()
    load_keys()

    st.title("DegreePath", anchor=False)
    st.caption(
        "Plan your upcoming quarters at UC Davis using the 2026–27 General Catalog! "
        "Every generated plan is checked against catalog requirements before being presented to you. "
        "This tool is designed to assist with academic planning and does not replace an official degree audit. "
        "Please review your plan with an academic advisor."
    )
    require_password()

    tab_plan, tab_how = st.tabs(["Plan my quarters", "How it works"])

    # Defaults for judge/demo controls housed in Tab 2
    model = st.session_state.get("model_choice", "haiku-5.5")
    use_ranker = st.session_state.get("use_ranker", True)

    ranked = []
    chosen = []
    met, total = 0, 0
    req_groups = []
    major = "cs"

    with tab_plan:
        # ── Step 1: Your record ──────────────────────────────────────────────
        st.header("1. Your record", anchor="record")
        major = st.selectbox("Major", list(MAJORS), format_func=MAJORS.get, key="major_select", on_change=switch_major)
        st.session_state._major = major
        chk = CHECKERS[major]
        track = st.selectbox("Track", chk.tracks, key=f"track_{major}") if chk.tracks else None

        major_examples = [i for i, h in EXAMPLES.items() if h["major"] == major]
        ex_labels = {i: example_label(chk, EXAMPLES[i]) for i in major_examples}
        # Put students with remaining requirements first (most useful for demos)
        major_examples.sort(key=lambda i: ("(complete)" in ex_labels[i], i))
        st.selectbox(
            "Or try an example student",
            [""] + major_examples,
            format_func=lambda i: "Pick an anonymous UC Davis record…" if not i else ex_labels[i],
            key=f"example_{major}",
            on_change=load_example,
            args=(major,),
            help="Anonymous course histories collected for testing (no names, IDs, or grades).",
        )

        with st.expander("Paste from OASIS"):
            st.text_area(
                "On OASIS's Courses page, select all and copy the page (tap and hold → Select All on phone, or Cmd+A / Ctrl+A on desktop), then paste below",
                key="oasis",
                height=160,
                help="Read in this browser session only. Names, student IDs, and grades are dropped and nothing is saved.",
            )
            st.button("Fill in my courses from OASIS", on_click=load_oasis)
            if st.session_state.get("oasis_error"):
                st.warning("Couldn't find any course rows. Copy the whole Courses page from OASIS, grouped by term.")

        st.text_area(
            "Your courses, one quarter per line",
            key="record",
            height=190,
            placeholder="Sample:\n" + EXAMPLE,
            help='Write "(in progress)" after the current quarter. Course codes like ECS 36A or ECS 036A both work.',
        )
        if st.session_state.get("record", "").strip():
            st.button("Clear record", type="tertiary", on_click=clear_record, args=(major,))

        left, right = st.columns(2)
        units = left.number_input(
            "Units completed (optional)",
            min_value=0.0,
            value=None,
            step=1.0,
            format="%g",
            placeholder="e.g. 96",
            key="units",
            help="From your transcript or MyDegree on OASIS.",
        )
        notes = right.text_input(
            "Notes for the planner (optional)",
            placeholder="e.g. studying abroad Spring 2027",
            key="notes",
        )

        record_text = st.session_state.get("record", "")
        terms, bad = parse_record(record_text)
        if bad:
            st.warning("Couldn't read these lines (each needs a quarter, a colon, then the courses): " + "; ".join(bad))
        first = next((t["term"] for t in terms if quarter(t["term"])), "")
        equivalents = (
            dict(st.session_state.get("_example_equivalents") or {})
            if record_text and record_text == st.session_state.get("_example_record")
            else {}
        )
        hist = {
            "id": "you",
            "major": major,
            "track": track,
            "entered": first,
            "units_completed": units or None,
            "notes": [notes] if notes.strip() else [],
            "equivalents": equivalents,
            "terms": terms,
        }
        done, current = history_courses(hist)
        if unknown := sorted((done | current) - set(chk.courses)):
            st.warning(
                "Not in the 2026-27 catalog (may be a typo, transfer credit, or a retired course): "
                + ", ".join(unknown)
            )

        # Keep Step 5's `plan_terms` synced with the student's latest quarter before Step 4 reads it
        seen = [q for t in terms if (q := quarter(t["term"]))]
        choices = next_quarters(max(seen) if seen else (2026, ORDER["Fall"]))
        choices_sig = tuple(choices)
        if "plan_terms" not in st.session_state:
            st.session_state["plan_terms"] = choices[:2]
            st.session_state["_choices_sig"] = choices_sig
        elif st.session_state.get("_choices_sig") != choices_sig:
            valid = [t for t in st.session_state.get("plan_terms", []) if t in choices]
            st.session_state["plan_terms"] = valid or choices[:2]
            st.session_state["_choices_sig"] = choices_sig
        active_terms = [t for t in st.session_state.get("plan_terms", []) if t in choices]

        # ── Step 2: Your interests ───────────────────────────────────────────
        st.header("2. Your interests", anchor="interests")
        matcher = load_matchers()[major]
        picked = st.pills(
            "Pick a few topics (optional)",
            list(matcher.tiles),
            selection_mode="multi",
            key=f"tiles_{major}",
        )
        left, right = st.columns(2)
        goal = left.selectbox("After graduation (optional)", [""] + list(matcher.goals), key="goal")
        interests = right.text_input("Anything else you're into (optional)", placeholder="e.g. robotics, memory", key="interests")

        # ── Step 3: Where you stand ──────────────────────────────────────────
        st.header("3. Where you stand", anchor="standing")
        missing_ids = set()
        if terms:
            results = chk.audit(done | current, track)
            met = sum(r.satisfied for r in results)
            total = len(results)
            req_groups = requirement_groups(chk, results, done, current, track)
            missing_ids = {r.id for r in results if not r.satisfied}
            rem = len(results) - met
            st.progress(
                met / len(results),
                text=f"{met} of {len(results)} major requirements met (includes in-progress courses)",
            )
            st.caption("All major requirements covered." if rem == 0 else f"{rem} remaining — expand below for details.")
            with st.expander("See each requirement"):
                st.html(render_requirements_html(results))
        else:
            st.info("Add your courses in step 1 to see which requirements you've already met.")

        # ── Step 4: Recommended electives ────────────────────────────────────
        st.header("4. Recommended electives", anchor="electives")
        if not use_ranker:
            st.info("Elective ranking is turned off in the How it works tab.")
        elif not terms:
            st.info("Add your courses in step 1 to see electives you're eligible for.")
        elif not active_terms:
            st.info("Pick at least one quarter in step 5 to see offering likelihood on electives.")
        else:
            has_interests = bool(picked or goal or interests.strip())
            sort_mode = st.segmented_control(
                "Sort electives by",
                list(SORT_MODES),
                default="Balanced",
                required=True,
                key="sort_mode",
                disabled=not has_interests,
                help="Balance electives students usually take next against your chosen topics and goal.",
            )
            if not has_interests:
                st.caption("Pick a topic or post-graduation goal in step 2 to sort by your interests.")
            weight = SORT_MODES.get(sort_mode, 0.5) if has_interests else 0.0
            ranked, electives = recommend(
                load_ranker(), load_offering(), matcher, chk, hist, active_terms,
                picked, goal or None, interests, weight,
            )
            if not electives:
                st.info("You've already covered your major's elective requirements.")
            else:
                st.caption(
                    f"Eligible electives for your remaining requirements. Offering likelihood shown for "
                    f"{', '.join(active_terms)} (change quarters in step 5)."
                )
                st.html(offering_legend_html())
                st.markdown("**Click a course to add it to your plan.**")
                show_key = f"show_more_{major}"
                show_all = st.session_state.get(show_key, False)
                visible = electives[:12] if show_all else electives[:DEFAULT_CARDS]
                with st.grid(2, min_column_width=280, gap="small"):
                    for r in visible:
                        req_label = course_requirement_label(chk, r["code"], track, missing_ids)
                        reason = clean_elective_reason(r)
                        labels = offering_labels(chk, r["code"], active_terms)
                        badge_row = "".join(badge_html(f"{t}: {v}", v) for t, v in labels.items())
                        # The card itself is the control: the toggle below is stretched over the whole card and
                        # hidden (see "Clickable elective cards" in STYLE), so a click anywhere on the card adds or removes it.
                        with st.container(border=True, key=f"elcard_{major}_{r['code']}"):
                            st.html(
                                '<div class="dp-elective-head">'
                                f'<span class="dp-elective-code">{escape(r["code"])}</span>'
                                f'<span class="dp-elective-units">{escape(format_units(r["units"]))}</span>'
                                '</div>'
                                f'<div class="dp-elective-title">{escape(r["title"])}</div>'
                                f'<div class="dp-elective-req">Counts toward: {escape(req_label)}</div>'
                                f'<div class="dp-elective-why">{escape(reason)}</div>'
                                f'<div class="dp-badges-row">{badge_row}</div>'
                                '<div class="dp-pick-state">✓ Added to your plan</div>'
                            )
                            key = f"add_{major}_{r['code']}"
                            st.toggle(f"Add {r['code']} to plan", key=key, on_change=added, args=(r["code"], key))
                if len(electives) > DEFAULT_CARDS:
                    extra_n = min(len(electives), 12) - DEFAULT_CARDS
                    btn_label = "Show fewer electives" if show_all else f"Show {extra_n} more electives"
                    if st.button(btn_label, key=f"toggle_more_{major}"):
                        st.session_state[show_key] = not show_all
                        st.rerun()
                chosen = [r["code"] for r in electives if st.session_state.get(f"add_{major}_{r['code']}")]

        # ── Step 5: Your plan ────────────────────────────────────────────────
        st.header("5. Your plan", anchor="plan")
        plan_terms = sorted(st.multiselect("Quarters to plan", choices, key="plan_terms"), key=quarter)
        future = next_quarters(max(seen) if seen else (2026, ORDER["Fall"]), n=15)
        last_plan = max((future.index(t) for t in plan_terms if t in future), default=0)
        grad_choices = future[last_plan:]
        c1, c2, c3 = st.columns(3)
        ge_left = c1.number_input(
            "GE units still needed",
            min_value=0,
            value=None,
            step=1,
            placeholder="e.g. 24",
            key="ge_left",
            help="Check MyDegree on OASIS if you know it, or leave blank to use your workload choice.",
        )
        grad = c2.selectbox(
            "Expected graduation",
            grad_choices,
            index=min(max(5 - last_plan, 0), len(grad_choices) - 1),
            key="grad",
        )
        workload = c3.selectbox(
            "Workload",
            list(WORKLOAD),
            format_func=WORKLOAD_LABELS.get,
            index=1,
            key="workload",
            help="Sets how many major courses and GE slots go into each quarter.",
        )
        mix = ge_mix(plan_terms, ge_left, future.index(grad) + 1, workload)
        if ge_left and math.ceil(ge_left / 4) > 2 * (future.index(grad) + 1):
            st.warning(
                "Finishing your GEs by then would take more than 2 GE courses a quarter. The plan uses 2 per quarter; "
                "check with an advisor, or pick a later graduation quarter."
            )
        if chosen:
            st.caption(f"Including your picked electives: {', '.join(chosen)}.")

        input_sig = (
            major,
            track,
            tuple((t["term"], t.get("status"), tuple(t["courses"])) for t in terms),
            units,
            notes.strip(),
            tuple(plan_terms),
            tuple(chosen),
            ge_left,
            grad,
            workload,
        )

        # Live streaming progress mounts ABOVE the button so it stays on screen on phones
        if st.session_state.get("plan_job"):
            render_plan_job_status()

        if err := st.session_state.get("plan_error"):
            st.error("We couldn't build a plan right now — the planning service didn't respond. Try again in a moment.")
            with st.expander("Technical details"):
                st.code(err)

        def draw_sidebar():
            render_sidebar(
                major_name=MAJORS[major],
                has_record=bool(terms),
                has_interests=bool(picked or goal or interests.strip()),
                chosen=chosen,
                met=met,
                total=total,
                groups=req_groups,
                planning=bool(st.session_state.get("plan_job")),
                planned=bool((r := st.session_state.get("result")) and r["major"] == major),
            )

        job_running = bool(st.session_state.get("plan_job"))
        disabled_reason = None
        if not terms:
            disabled_reason = "Add your courses in step 1 to unlock planning."
        elif not plan_terms:
            disabled_reason = "Pick at least one quarter above to make a plan."
        if disabled_reason and not job_running:
            st.html(f'<p class="dp-hint">{escape(disabled_reason)}</p>')

        btn_text = "Building your plan…" if job_running else "Make my plan"
        if st.button(btn_text, type="primary", disabled=bool(disabled_reason) or job_running, width="stretch"):
            primary_key = P.API_KEYS[P.MODELS[model][0]]
            fallback_key = P.API_KEYS[P.MODELS[P.FALLBACK][0]]
            if not os.environ.get(primary_key) and not os.environ.get(fallback_key):
                st.error(
                    "DegreePath's planner isn't configured on this deployment yet. Please let the DegreePath team know."
                )
                draw_sidebar()
                st.stop()
            extra = render_ranked(ranked)
            if chosen:
                extra += f"\n\nCourses I've chosen to add: {', '.join(chosen)}."
            extra += (
                "\n\nCourse load for each quarter: "
                + "; ".join(
                    f"{t}: {m} major courses and {g} GE slot{'' if g == 1 else 's'}" for t, (m, g) in mix.items()
                )
                + "."
            )
            extra = extra.strip()
            times_text = P.times_block(
                candidate_time_codes(chk, hist, ranked, chosen), plan_terms, times=load_class_times()
            )
            prompt = P.plan_prompt({"cut": None, "terms": plan_terms}, P.render_history(hist), extra, times_text)
            if old_alt := st.session_state.pop("alt_job", None):
                old_alt["cancelled"] = True
            job = {
                "id": time.time_ns(),
                "major": major,
                "model": model,
                "hist": hist,
                "terms": list(plan_terms),
                "mix": dict(mix),
                "input_sig": input_sig,
                "extra": extra,
                "times_text": times_text,
                "ranked_count": len(ranked),
                "started": time.time(),
                "phase": "connecting",
                "used_model": model,
                "fallback_from": None,
                "text_chars": 0,
                "thinking_chars": 0,
                "cancelled": False,
                "reply": None,
                "usage": None,
                "error": None,
                "done": False,
            }
            st.session_state.pop("plan_error", None)
            st.session_state["plan_job"] = job
            threading.Thread(
                target=run_plan_job,
                args=(job, P.system_prompt(chk.data), prompt),
                daemon=True,
            ).start()
            st.rerun()

        # ── Plan result ──────────────────────────────────────────────────────
        if (r := st.session_state.get("result")) and r["major"] == major:
            chk_r = CHECKERS[r["major"]]
            variants = r.get("variants") or {
                "Plan A": {
                    "label": variant_label("Plan A", len(r["terms"])),
                    "reply": r["reply"],
                    "usage": r["usage"],
                    "model": r["model"],
                    "error": None,
                }
            }
            if r.get("input_sig") != input_sig:
                st.info("Your courses or settings changed since this plan was made. Tap **Make my plan** above to refresh it.")
            st.subheader(" and ".join(r["terms"]), anchor=False)
            if len(variants) > 1:
                if st.session_state.get("active_variant") not in variants:
                    st.session_state["active_variant"] = "Plan A"
                active_name = st.segmented_control(
                    "Compare plans",
                    list(variants),
                    format_func=lambda k: variants[k]["label"],
                    default="Plan A",
                    required=True,
                    key="active_variant",
                )
            else:
                active_name = "Plan A"
            active = variants.get(active_name) or next(iter(variants.values()))
            plan = P.parse_plan(active["reply"])
            if plan is None:
                st.warning("The planner's reply wasn't in a format the rule checker could verify. Try generating again.")
                st.markdown(humanize_refs(active["reply"], chk_r))
            else:
                ge_slots = {t: ge for t, (_, ge) in (r.get("mix") or {}).items()}
                report = chk_r.check_plan(r["hist"], plan, terms=r["terms"], ge_slots=ge_slots)
                clash_info = evaluate_clashes(plan, load_class_times())
                cards = build_plan_cards_data(chk_r, r["hist"], plan, r.get("mix"), load_offering(), report, clash_info)
                all_labels = [c["offering"] for q in cards for c in q["rows"]]
                offering_summary = summarise(all_labels)

                st.html(render_verdict_html(report, offering_summary, clash_info))
                st.html(offering_legend_html())
                st.html(render_quarter_cards_html(cards))

                after_met = sum(x.satisfied for x in report.results)
                still_missing = [f"{x.name} ({humanize_missing(x.missing)})" for x in report.results if not x.satisfied]
                proj_txt = (
                    f" · Projected total: {report.total_units:g} of 180 units"
                    if report.total_units is not None
                    else ""
                )
                rem_html = (
                    f'<div class="dp-after-muted">Still remaining: {escape("; ".join(still_missing))}</div>'
                    if still_missing
                    else '<div class="dp-after-muted">All major requirements covered by this plan.</div>'
                )
                st.html(
                    '<div class="dp-after">'
                    f'<strong>After this plan:</strong> {after_met} of {len(report.results)} major requirements covered'
                    f'{escape(proj_txt)}'
                    f'{rem_html}'
                    '</div>'
                )

                active_label = active["label"] if len(variants) > 1 else None
                slug = f"-{active_name.lower().replace(' ', '-')}" if len(variants) > 1 else ""
                export_txt = build_advisor_export(
                    MAJORS[r["major"]], r["hist"], cards, report, offering_summary, clash_info, active_label
                )
                st.download_button(
                    "Save plan for your advisor",
                    data=export_txt,
                    file_name=f"degreepath-{r['major']}{slug}-plan.txt",
                    mime="text/plain",
                    icon=":material/download:",
                    width="stretch",
                )
                st.caption("Plain-text file with your schedule, offering confidence, rule & class-time checks, and disclaimer.")

                if st.session_state.get("alt_job"):
                    render_alt_job_status()
                elif not r.get("alt_ran"):
                    fell_back = r["model"] == P.FALLBACK and r.get("requested_model", r["model"]) != P.FALLBACK
                    stale = r.get("input_sig") != input_sig
                    if st.button(
                        "Compare 2 alternative plans",
                        disabled=job_running or stale or fell_back,
                        width="stretch",
                    ):
                        plan_a = P.parse_plan(variants["Plan A"]["reply"])
                        alt_prompts = P.alternative_prompts(
                            {"cut": None, "terms": r["terms"]},
                            P.render_history(r["hist"]),
                            r.get("extra", ""),
                            r.get("times_text", ""),
                            plan_a=plan_a,
                        )
                        alt_job = {
                            "id": time.time_ns(),
                            "result_id": r.get("id"),
                            "model": r["model"],
                            "term_count": len(r["terms"]),
                            "started": time.time(),
                            "cancelled": False,
                            "done": False,
                            "variants": {
                                name: {
                                    "phase": "connecting",
                                    "text_chars": 0,
                                    "thinking_chars": 0,
                                    "reply": None,
                                    "usage": None,
                                    "used_model": r["model"],
                                    "error": None,
                                    "done": False,
                                }
                                for name in alt_prompts
                            },
                        }
                        st.session_state["alt_job"] = alt_job
                        threading.Thread(
                            target=run_alt_jobs,
                            args=(alt_job, P.system_prompt(chk_r.data), alt_prompts),
                            daemon=True,
                        ).start()
                        st.rerun()
                    if fell_back:
                        st.caption("Alternative plans are disabled while using the free-tier Gemini fallback (20 requests/day).")
                    elif stale:
                        st.caption("Refresh your main plan above before generating alternatives.")
                    else:
                        alt_desc = (
                            "Generates two different course mixes using your current inputs (~30 to 60s)."
                            if len(r["terms"]) < 2
                            else "Generates an alternate-electives option and an alternate-order option (~30 to 60s)."
                        )
                        st.caption(alt_desc)
                else:
                    if len(variants) == 1 and r.get("alt_skipped_dups"):
                        st.info(
                            "We tried two alternatives, and your required courses and prerequisites leave only one "
                            "valid schedule for these quarters."
                        )
                    elif r.get("alt_skipped_dups"):
                        st.caption(f"{r['alt_skipped_dups']} alternative matched another plan and was hidden.")
                    if r.get("alt_errors"):
                        st.warning("Couldn't generate all alternatives: " + "; ".join(r["alt_errors"]))

                with st.expander("Why this order & things to verify"):
                    st.markdown(humanize_refs(active["reply"], chk_r))
                with st.expander("Full rule check breakdown"):
                    st.markdown(report.markdown())
                    if clash_info["clashes"]:
                        st.markdown(
                            "### Class meeting-time clashes\n"
                            + "\n".join(f"- {m}" for m in clash_info["clashes"])
                        )
                    elif clash_info["checked_courses"] > 0:
                        st.markdown("### Class meeting times\nNo meeting-time clashes found among checked courses.")
                    if clash_info["unchecked"]:
                        st.markdown(
                            "**Unchecked:** " + " ".join(clash_info["unchecked"])
                        )

        draw_sidebar()

    # ── Tab 2: How it works (Showcase judges & architecture) ─────────────────
    with tab_how:
        st.header("How DegreePath works", anchor=False)
        st.markdown(
            "Every plan is checked against the **2026-27 UC Davis General Catalog** before a student sees it. "
            "Deterministic code and two small random forests narrow the catalog to real courses the student is eligible "
            "for; the language model only writes the schedule, and the rule checker verifies every course, prerequisite, "
            "and unit cap."
        )
        diagram = os.path.join(P.ROOT, "docs", "system-diagram.png")
        if os.path.exists(diagram):
            st.image(
                diagram,
                caption="DegreePath pipeline: deterministic rules (grey), ML models (blue), language model (orange).",
                alt="Flowchart of DegreePath: student courses enter the record parser and rule checker, eligible courses are scored by the ranking random forest, TF-IDF interest matcher, and offering random forest, then passed to Claude Haiku 5.5 and verified by the rule checker.",
                width="stretch",
            )

        st.subheader("System components & evaluation", anchor=False)
        st.html(
            '<div class="dp-eval-list">'
            '<div class="dp-eval-row">'
            '<div class="dp-eval-top"><span class="dp-eval-name">Rule checker &amp; record parser (checker.py, oasis.py)</span>'
            '<span class="dp-eval-stat">Deterministic · 2026-27 catalog</span></div>'
            '<div class="dp-eval-desc">Audits requirement trees, evaluates tri-state prerequisites, and flags unknown codes, repeats, and quarters over the 19-unit cap.</div>'
            '</div>'
            '<div class="dp-eval-row">'
            '<div class="dp-eval-top"><span class="dp-eval-name">Class meeting times &amp; clash checker (class_times.py)</span>'
            '<span class="dp-eval-stat">Deterministic · Winter &amp; Spring 2027</span></div>'
            '<div class="dp-eval-desc">Passes compact UC Davis Class Search meeting times into the planner and runs a backtracking section solver to verify no quarter has unavoidable overlaps.</div>'
            '</div>'
            '<div class="dp-eval-row">'
            '<div class="dp-eval-top"><span class="dp-eval-name">Course-ranking random forest (ml/ranker.py)</span>'
            '<span class="dp-eval-stat">0.73 Recall@10 (vs 0.56 rules, 0.42 popularity)</span></div>'
            '<div class="dp-eval-desc">15 features over 11 anonymous UC Davis histories (leave-one-student-out; 95% bootstrap gain +0.07 to +0.29).</div>'
            '</div>'
            '<div class="dp-eval-row">'
            '<div class="dp-eval-top"><span class="dp-eval-name">Interest matching (ml/interests.py)</span>'
            '<span class="dp-eval-stat">TF-IDF unigrams &amp; bigrams</span></div>'
            '<div class="dp-eval-desc">Scores elective titles and descriptions against selected topic tiles, post-graduation goal, and free text.</div>'
            '</div>'
            '<div class="dp-eval-row">'
            '<div class="dp-eval-top"><span class="dp-eval-name">Offering random forest (ml/offering.py)</span>'
            '<span class="dp-eval-stat">80.3% accuracy · 0.862 AUC (vs 71.2% rule)</span></div>'
            '<div class="dp-eval-desc">Predicts offering likelihood from Cattlelog history; the published Winter 2027 schedule overrides it where complete.</div>'
            '</div>'
            '<div class="dp-eval-row">'
            '<div class="dp-eval-top"><span class="dp-eval-name">Planner (planner.py · Claude Haiku 5.5)</span>'
            '<span class="dp-eval-stat">0 problems in 27 plans · 13.7/14 red-team · ~$0.01/plan</span></div>'
            '<div class="dp-eval-desc">Streams via SSE with ephemeral prompt caching; Gemini 3 Flash acts as the free-tier fallback (4 prerequisite errors across 15 scored plans).</div>'
            '</div>'
            '</div>'
        )

        st.subheader("Live pipeline inspection", anchor=False)
        if (r := st.session_state.get("result")) and r["major"] == major:
            variants_r = r.get("variants") or {
                "Plan A": {"label": "Plan A", "model": r["model"], "usage": r["usage"]}
            }
            for entry in variants_r.values():
                u = entry["usage"]
                if not u:
                    continue
                st.markdown(
                    f"**{entry['label']}:** {MODELS[entry['model']]} · **{u['seconds']:.0f}s** · "
                    f"est. **${P.cost(entry['model'], u):.3f}** "
                    f"(input {u.get('input', 0):,}, cache read {u.get('cache_read', 0):,}, output {u.get('output', 0):,} tokens)."
                )
        else:
            st.caption("Generate a plan in Plan my quarters to see model latency, token counts, and estimated cost here.")

        if ranked:
            with st.expander(f"Current shortlist sent to planner ({len(ranked)} courses)"):
                st.dataframe(
                    [
                        {
                            "Course": r["code"],
                            "Title": r["title"],
                            "Units": r["units"],
                            "Score": r["score"],
                            "Why": r["why"],
                            "Offering": r["offering"].removeprefix("offering: "),
                        }
                        for r in ranked
                    ],
                    hide_index=True,
                    width="stretch",
                )
        else:
            st.caption("Enter courses in Plan my quarters to inspect the live ranked shortlist.")

        st.subheader("Demo & model settings", anchor=False)
        st.selectbox("Planner model", list(MODELS), format_func=MODELS.get, key="model_choice")
        st.toggle(
            "Rank eligible courses with the random forest first",
            value=True,
            key="use_ranker",
            help="Turn off to compare plans without the random-forest shortlist.",
        )

        st.caption(
            "Built by AI Collective (AIC) at UC Davis using the 2026-27 UC Davis General Catalog and Cattlelog offering history."
        )


if __name__ == "__main__":
    main()

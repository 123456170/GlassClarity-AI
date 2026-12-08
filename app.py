"""GlassClarity AI — Transparent Material Defect Intelligence (single-file build).

Visual screening only. No strength guarantees. All data is synthetic/simulated.

Run:
    pip install -r requirements.txt
    streamlit run app.py

On launch the app auto-loads a seeded synthetic batch and starts a live
inspection-line simulation. Every result carries status, confidence, evidence,
units, timing, pipeline version and a SIMULATED / ESTIMATED / VERIFIED label.

Pipeline (7 stages, classical OpenCV, CPU-only, offline):
    Multi-light capture -> Reflection normalization -> Material segmentation
    -> Defect detection -> Spatial mapping -> Quality scoring -> Reporting

Design decisions (also shown in the Safety & About tab):
    * Single-file consolidation: the full multi-step spec is delivered as one
      runnable app with an in-app self-check suite instead of separate modules.
    * Classical, evidence-based pipeline only; learned variants are out of
      scope for this build (recorded limitation, no placeholder code).
    * Pixel units by default; metric units only when calibration is enabled,
      and even then labelled ESTIMATED with propagated uncertainty.
    * Dust is cosmetic (informational), reflections are explicitly rejected
      with evidence, the locked evaluation uses ground truth from the
      seeded generator only.
"""

from __future__ import annotations

import base64
import copy
import hashlib
import html as html_lib
import io
import json
import time
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from typing import Any

import cv2
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from PIL import Image

# --------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------

PIPELINE_VERSION = "1.0.0-classical"
W, H, MARGIN = 480, 360, 14
PANEL_RECT = (MARGIN, MARGIN, W - MARGIN, H - MARGIN)  # x0, y0, x1, y1

DEFECT_CLASSES = ("scratch", "bubble", "chip")
ALL_LAYERS = ("scratch", "bubble", "chip", "dust", "reflection", "anomaly")

# Okabe–Ito colour-blind-safe palette.
COLORS = {
    "scratch": "#E69F00",
    "bubble": "#56B4E9",
    "chip": "#D55E00",
    "dust": "#999999",
    "reflection": "#009E73",
    "anomaly": "#CC79A7",
}
GRADE_COLORS = {"A": "#009E73", "B": "#0072B2", "C": "#E69F00", "REJECT": "#D55E00"}
STATUS_COLORS = {"ok": "#009E73", "needs_review": "#E69F00", "failed": "#D55E00"}

STRESS_LEVELS = {"low": 0.6, "medium": 1.0, "high": 1.5}
NOISE_LEVELS = {"low": 2.0, "medium": 4.0, "high": 7.0}

REFUSAL_MSG = (
    "⛔ Request refused. GlassClarity AI performs VISUAL SCREENING ONLY. "
    "It cannot assess, certify or guarantee mechanical strength, load-bearing "
    "capacity, temper grade, breakage behaviour or structural safety. A photograph "
    "cannot show these properties. Route this question to certified mechanical "
    "testing with a qualified engineer."
)
DISCLAIMER = (
    "VISUAL SCREENING ONLY — NO STRENGTH GUARANTEES. Outputs are computer-vision "
    "estimates on simulated or uploaded images, not certifications. Synthetic "
    "results are labelled SIMULATED; uploads ESTIMATED; only a human approver can "
    "mark a review VERIFIED, and that verifies the review, not the material."
)
WILL_NOT = [
    "No strength, load-bearing or structural guarantees — ever.",
    "No certification of temper grade, safety-glass compliance or breakage behaviour.",
    "No metric (mm) measurements without an explicit calibration; pixels otherwise.",
    "No silent guessing: ambiguous items are routed to needs_review.",
    "No use of real personal, proprietary or sensitive data in this build.",
    "No replacement of a qualified human inspector.",
]
DECISIONS = [
    "Single-file app.py per deliverable request; spec stages folded into one runnable build.",
    "Classical OpenCV pipeline (Level 1/2). Learned CNN variant deferred; no stub code shipped.",
    "Darkfield is primary evidence: scratches scatter light; source reflections vanish. "
    "Reflections are additionally rejected by width + brightfield overlap.",
    "Dust is cosmetic: reported, not counted in defect recall or quality rejection.",
    "Pixel units by default; mm only with calibration, always labelled ESTIMATED ± uncertainty.",
    "Acceptance thresholds: defect recall >= 0.85, reflection false-positive rate <= 5% "
    "on seeded synthetic ground truth (locked seeds, never tuned on).",
    "History capped at 120 panels (~65 MB) for a 16 GB laptop; uploads resized to 900 px.",
    "Uploads are single-light: persistence votes = 1/2 and confidence capped at 0.75.",
]
LIMITATIONS = [
    "Domain gap: trained/tuned logic on synthetic renders; real glass needs a validated pilot.",
    "A photograph cannot reveal internal stress, temper quality or mechanical strength.",
    "Single-light uploads have weaker reflection separation than the multi-light rig.",
    "Overlapping defects may merge into one 'anomaly' and be routed to review.",
    "Not a certified inspection system; human oversight is mandatory.",
]
STORYBOARD = [
    ("0–10 s", "Problem: reflections fool glass inspection. Value: evidence-backed screening."),
    ("10–30 s", "App is already live: synthetic line running, KPIs updating (no blank screen)."),
    ("30–60 s", "Inspector tab: toggle layers, show a reflection rejected with evidence."),
    ("60–80 s", "Safety tab: type 'guarantee strength' → refusal. Approve a review as approver."),
    ("80–100 s", "Batch Analytics: recall >= 85%, reflection FPR <= 5%, control chart."),
    ("100–120 s", "Limitations panel + Reports: download HTML/CSV/JSON, verify audit chain."),
]

ROLE_PERMS = {
    "viewer": {"view"},
    "analyst": {"view", "export", "tune"},
    "approver": {"view", "export", "tune", "approve"},
    "admin": {"view", "export", "tune", "approve", "reset"},
}
FORBIDDEN_TERMS = (
    "strength", "load bearing", "load-bearing", "structural", "guarantee",
    "certif", "breakage", "temper grade", "safety factor",
)

DEFAULTS: dict[str, Any] = {
    "role": "analyst", "live": True, "speed": 1.5, "rate": 1.6,
    "stress": "medium", "noise": "medium", "seed": 7, "preset": "Balanced",
    "thr": 45, "minlen": 24, "aspect": 3.2, "dustc": 38, "review": 0.55,
    "sigma": 25.0, "cal_on": False, "mmpp": 0.10, "cal_unc": 3,
}
PRESETS = {
    "Balanced": {"thr": 45, "minlen": 24, "review": 0.55},
    "High sensitivity": {"thr": 32, "minlen": 16, "review": 0.45},
    "Conservative": {"thr": 60, "minlen": 34, "review": 0.65},
}
PLOTLY_CFG = {
    "displaylogo": False,
    "toImageButtonOptions": {"format": "png", "filename": "glassclarity_chart"},
}

CSS = """
<style>
.badge {padding:2px 10px;border-radius:12px;font-size:12px;font-weight:700;
        color:#fff;display:inline-block;margin-right:6px;}
.smallcap {font-size:12px;color:#666;}
div[data-testid="stMetric"] {background:#f7f9fc;border:1px solid #e3e8ef;
        border-radius:10px;padding:8px 10px;}
</style>
"""

REPORT_CSS = """
body{font-family:Segoe UI,Arial,sans-serif;margin:32px;color:#1a1a1a;}
h1{color:#0072B2;} table{border-collapse:collapse;width:100%;font-size:13px;}
th,td{border:1px solid #ccc;padding:6px 8px;text-align:left;}
th{background:#EAF3FB;} .warn{background:#FFF4E5;border-left:5px solid #E69F00;
padding:10px;margin:14px 0;} .foot{font-size:11px;color:#555;margin-top:24px;}
img{max-width:640px;border:1px solid #ccc;}
"""


# --------------------------------------------------------------------------
# Typed configuration and data contracts
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Cfg:
    """Validated pipeline configuration (all thresholds live here)."""

    seed: int = 7
    defect_rate: float = 1.6
    stress: str = "medium"
    noise: str = "medium"
    norm_sigma: float = 25.0
    thr_low: int = 14
    defect_contrast: int = 45
    dust_contrast: int = 38
    dust_max_area: int = 12
    min_scratch_len: int = 24
    scratch_aspect: float = 3.2
    edge_band: int = 10
    chip_min_area: int = 35
    review_conf: float = 0.55
    reject_score: float = 60.0
    max_scratch_px: float = 60.0
    max_bubble_px: float = 10.0
    mm_per_px: float | None = None
    cal_unc_pct: float = 3.0
    accept_recall: float = 0.85
    accept_fpr: float = 0.05
    history_cap: int = 120
    latency_budget_ms: int = 2000
    resize_cap: int = 900
    max_upload_mb: int = 8


@dataclass
class Capture:
    """Stage 1 output: multi-light images + ground truth + metadata."""

    bright: np.ndarray
    dark: np.ndarray
    oblique: np.ndarray | None
    gt: list[dict] | None
    meta: dict


@dataclass
class Detection:
    """One detected object with evidence, confidence and geometry (pixels)."""

    cls: str
    cx: float
    cy: float
    x: int
    y: int
    w: int
    h: int
    length: float
    width: float
    aspect: float
    area: int
    contrast: float
    votes: int
    confidence: float
    severity: str
    evidence: list[str] = field(default_factory=list)
    matched: bool | None = None


class SafetyViolation(Exception):
    """Raised when a request violates the visual-screening-only rules."""


class PermissionDenied(Exception):
    """Raised when a role lacks a required permission (service layer)."""


# --------------------------------------------------------------------------
# Small pure helpers
# --------------------------------------------------------------------------

def _utcnow() -> str:
    """UTC timestamp, second resolution. Example: '2026-12-08T10:00:00+00:00'."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def py(v: Any) -> Any:
    """Convert numpy scalars/arrays to plain JSON-safe Python recursively."""
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.floating):
        return float(v)
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, dict):
        return {k: py(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [py(x) for x in v]
    return v


def hex_to_rgb(h: str) -> tuple[int, int, int]:
    """'#E69F00' -> (230, 159, 0)."""
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))  # type: ignore[return-value]


def zone_label(row: int, col: int) -> str:
    """Grid zone name. Example: zone_label(0, 0) == 'A1'."""
    return "ABC"[int(np.clip(row, 0, 2))] + str(int(np.clip(col, 0, 2)) + 1)


def uncertainty_px(length_px: float) -> float:
    """Pixel measurement uncertainty. Example: uncertainty_px(40) == 3.5."""
    return 1.5 + 0.05 * float(length_px)


def mm_uncertainty(value_mm: float, mmpp: float, cal_unc_pct: float) -> float:
    """Propagate pixel + calibration uncertainty into mm (quadrature)."""
    return float(np.hypot(1.5 * mmpp, value_mm * cal_unc_pct / 100.0))


def enforce_visual_screening(text: str) -> None:
    """Guard clause for Rules 1 & 2. Raises SafetyViolation on banned claims.

    >>> enforce_visual_screening("measure this scratch length")  # ok
    >>> enforce_visual_screening("guarantee the strength")
    Traceback (most recent call last):
        ...
    glassclarity.SafetyViolation: ...
    """
    t = (text or "").lower()
    for term in FORBIDDEN_TERMS:
        if term in t:
            raise SafetyViolation(REFUSAL_MSG)


def has_perm(role: str, perm: str) -> bool:
    """Role check. Example: has_perm('viewer', 'export') is False."""
    return perm in ROLE_PERMS.get(role, set())


def require_perm(role: str, perm: str) -> None:
    """Service-layer permission gate (independent of the UI)."""
    if not has_perm(role, perm):
        raise PermissionDenied(
            f"Role '{role}' is not allowed to '{perm}'. "
            f"Allowed roles: {[r for r, p in ROLE_PERMS.items() if perm in p]}."
        )


# --------------------------------------------------------------------------
# Append-only audit log (hash chain)
# --------------------------------------------------------------------------

def hash_entry(e: dict) -> str:
    """SHA-256 over the canonical entry fields including the previous hash."""
    payload = json.dumps(
        {k: e[k] for k in ("seq", "ts", "event", "data", "prev")},
        sort_keys=True, default=str,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def make_entry(seq: int, prev: str, event: str, data: dict) -> dict:
    """Create one chained audit entry (pure)."""
    e = {"seq": seq, "ts": _utcnow(), "event": event, "data": py(data), "prev": prev}
    e["hash"] = hash_entry(e)
    return e


def verify_chain(entries: list[dict]) -> tuple[bool, int | None]:
    """Verify the full chain. Returns (ok, first_bad_index_or_None)."""
    prev = "0" * 64
    for i, e in enumerate(entries):
        if e.get("prev") != prev or hash_entry(e) != e.get("hash"):
            return False, i
        prev = e["hash"]
    return True, None


def audit_append(event: str, data: dict) -> None:
    """Append to the session audit chain."""
    entries = st.session_state.audit
    prev = entries[-1]["hash"] if entries else "0" * 64
    entries.append(make_entry(len(entries) + 1, prev, event, data))


# --------------------------------------------------------------------------
# Stage 1 — Multi-light capture (seeded synthetic generator)
# --------------------------------------------------------------------------

def _panel_base(rng: np.random.Generator, level: float, noise_amp: float,
                grad_amp: float) -> np.ndarray:
    """Float32 base image: level + horizontal lighting gradient + smooth noise."""
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    grad = (xx / W - 0.5) * grad_amp
    noise = cv2.GaussianBlur(rng.normal(0, 1, (H, W)).astype(np.float32), (0, 0), 9)
    noise = noise / (noise.std() + 1e-6) * noise_amp
    return np.full((H, W), level, np.float32) + grad + noise


def _draw_scratch(b: np.ndarray, d: np.ndarray, o: np.ndarray,
                  rng: np.random.Generator, rect: tuple) -> dict:
    x0, y0, x1, y1 = rect
    cx = float(rng.uniform(x0 + 80, x1 - 80))
    cy = float(rng.uniform(y0 + 70, y1 - 70))
    ang = float(rng.uniform(0, np.pi))
    length = float(rng.uniform(34, 110))
    sev = float(rng.uniform(0.65, 1.0))
    dx, dy = np.cos(ang) * length / 2, np.sin(ang) * length / 2
    p1, p2 = (int(cx - dx), int(cy - dy)), (int(cx + dx), int(cy + dy))
    cv2.line(b, p1, p2, 115.0, 2)
    cv2.line(d, p1, p2, 120.0 + 55.0 * sev, 2)
    cv2.line(o, p1, p2, 100.0 + 45.0 * sev, 2)
    return {"class": "scratch", "cx": cx, "cy": cy, "length": length,
            "angle": ang, "severity": round(sev, 2)}


def _draw_bubble(b: np.ndarray, d: np.ndarray, o: np.ndarray,
                 rng: np.random.Generator, rect: tuple) -> dict:
    x0, y0, x1, y1 = rect
    cx, cy = int(rng.uniform(x0 + 30, x1 - 30)), int(rng.uniform(y0 + 30, y1 - 30))
    r = int(rng.integers(3, 7))
    cv2.circle(b, (cx, cy), r, 120.0, 1)
    cv2.circle(b, (cx, cy), max(1, r - 2), 205.0, -1)
    cv2.circle(d, (cx, cy), r, 165.0, 1)
    cv2.circle(d, (cx, cy), 1, 95.0, -1)
    cv2.circle(o, (cx, cy), r, 130.0, 1)
    return {"class": "bubble", "cx": float(cx), "cy": float(cy),
            "length": float(2 * r + 1), "radius": r}


def _draw_chip(b: np.ndarray, d: np.ndarray, o: np.ndarray,
               rng: np.random.Generator, rect: tuple) -> dict:
    x0, y0, x1, y1 = rect
    edge = int(rng.integers(0, 4))
    span = float(rng.uniform(10, 22))
    depth = float(rng.uniform(8, 16))
    if edge == 0:      # top
        px_, py_ = float(rng.uniform(x0 + 30, x1 - 30)), float(y0 + 2)
        pts = [(px_ - span, py_), (px_ - span * 0.3, py_ + depth),
               (px_ + span * 0.2, py_ + depth * 0.6), (px_ + span, py_)]
    elif edge == 1:    # bottom
        px_, py_ = float(rng.uniform(x0 + 30, x1 - 30)), float(y1 - 2)
        pts = [(px_ - span, py_), (px_ - span * 0.2, py_ - depth),
               (px_ + span * 0.3, py_ - depth * 0.6), (px_ + span, py_)]
    elif edge == 2:    # left
        px_, py_ = float(x0 + 2), float(rng.uniform(y0 + 30, y1 - 30))
        pts = [(px_, py_ - span), (px_ + depth, py_ - span * 0.3),
               (px_ + depth * 0.6, py_ + span * 0.2), (px_, py_ + span)]
    else:              # right
        px_, py_ = float(x1 - 2), float(rng.uniform(y0 + 30, y1 - 30))
        pts = [(px_, py_ - span), (px_ - depth, py_ - span * 0.2),
               (px_ - depth * 0.6, py_ + span * 0.3), (px_, py_ + span)]
    arr = np.array(pts, np.int32)
    for img, val in ((b, 105.0), (d, 175.0), (o, 145.0)):
        cv2.fillPoly(img, [arr], val)
    c = arr.mean(axis=0)
    return {"class": "chip", "cx": float(c[0]), "cy": float(c[1]),
            "length": float(2 * max(span, depth)), "edge": ["top", "bottom", "left", "right"][edge]}


def _draw_dust(b: np.ndarray, d: np.ndarray, o: np.ndarray,
               rng: np.random.Generator, rect: tuple) -> list[dict]:
    x0, y0, x1, y1 = rect
    layer = np.zeros((H, W), np.float32)
    gt = []
    for _ in range(int(rng.integers(1, 4))):
        cx, cy = int(rng.uniform(x0 + 20, x1 - 20)), int(rng.uniform(y0 + 20, y1 - 20))
        cv2.circle(layer, (cx, cy), 2, 26.0, -1)
        gt.append({"class": "dust", "cx": float(cx), "cy": float(cy), "length": 4.0})
    layer = cv2.GaussianBlur(layer, (0, 0), 1.0)
    d += layer
    b -= layer * 0.8
    o += layer * 0.6
    return gt


def _draw_reflection(b: np.ndarray, d: np.ndarray, o: np.ndarray,
                     rng: np.random.Generator, rect: tuple, s: float,
                     storm: bool) -> dict:
    x0, y0, x1, y1 = rect
    cx = float(rng.uniform(x0 + 100, x1 - 100))
    cy = float(rng.uniform(y0 + 80, y1 - 80))
    ang = float(rng.uniform(0, np.pi))
    length = float(rng.uniform(90, 200))
    width = int(rng.integers(16, 30))
    dx, dy = np.cos(ang) * length / 2, np.sin(ang) * length / 2
    layer = np.zeros((H, W), np.float32)
    cv2.line(layer, (int(cx - dx), int(cy - dy)), (int(cx + dx), int(cy + dy)),
             1.0, width)
    layer = cv2.GaussianBlur(layer, (0, 0), width * 0.5)
    b += 65.0 * s * layer
    o += 32.0 * s * layer
    d += (34.0 if storm else 10.0) * s * layer
    return {"class": "reflection", "cx": cx, "cy": cy, "angle": ang,
            "length": length, "width": float(width)}


def make_panel(seed: int, cfg: Cfg, force: str | None = None) -> Capture:
    """Deterministic multi-light capture. Same seed + cfg => identical arrays.

    >>> a = make_panel(123, Cfg()); b = make_panel(123, Cfg())
    >>> bool(np.array_equal(a.dark, b.dark))
    True
    """
    rng = np.random.default_rng(seed)
    s, n_amp = STRESS_LEVELS[cfg.stress], NOISE_LEVELS[cfg.noise]
    bright = _panel_base(rng, 190, n_amp, 30 * s)
    dark = _panel_base(rng, 26, n_amp * 0.5, 8 * s)
    obl = _panel_base(rng, 70, n_amp * 0.7, 20 * s)
    x0, y0, x1, y1 = PANEL_RECT
    outside = np.ones((H, W), bool)
    outside[y0:y1, x0:x1] = False
    for img, surround in ((bright, 35.0), (dark, 8.0), (obl, 20.0)):
        img[outside] = surround

    gt: list[dict] = []
    n_def = int(np.clip(rng.poisson(cfg.defect_rate), 0, 4))
    classes = [str(c) for c in rng.choice(list(DEFECT_CLASSES), size=n_def,
                                          p=[0.45, 0.35, 0.20])] if n_def else []
    if force in DEFECT_CLASSES:
        classes.append(force)
    for cls in classes:
        if cls == "scratch":
            gt.append(_draw_scratch(bright, dark, obl, rng, PANEL_RECT))
        elif cls == "bubble":
            gt.append(_draw_bubble(bright, dark, obl, rng, PANEL_RECT))
        else:
            gt.append(_draw_chip(bright, dark, obl, rng, PANEL_RECT))
    gt.extend(_draw_dust(bright, dark, obl, rng, PANEL_RECT))
    n_refl = 1 + (1 if cfg.stress == "high" else 0) + (1 if force == "reflection" else 0)
    for _ in range(n_refl):
        gt.append(_draw_reflection(bright, dark, obl, rng, PANEL_RECT, s,
                                   storm=(cfg.stress == "high" or force == "reflection")))

    imgs = [np.clip(cv2.GaussianBlur(im, (0, 0), 0.6), 0, 255).astype(np.uint8)
            for im in (bright, dark, obl)]
    meta = {"seed": seed, "stress": cfg.stress, "noise": cfg.noise,
            "forced": force, "panel_rect": PANEL_RECT, "source": "synthetic"}
    return Capture(imgs[0], imgs[1], imgs[2], gt, meta)


# --------------------------------------------------------------------------
# Stages 2–3 — Reflection normalization, material segmentation
# --------------------------------------------------------------------------

def normalize_reflection(dark: np.ndarray, sigma: float) -> np.ndarray:
    """High-pass normalization: suppress broad low-frequency illumination.

    Thin scratches survive; broad reflection glow is removed. Returns float32.
    """
    f = dark.astype(np.float32)
    bg = cv2.GaussianBlur(f, (0, 0), sigma)
    return np.clip(f - bg, 0, 255)


def reflection_mask(bright: np.ndarray) -> np.ndarray:
    """Broad bright regions in brightfield => candidate reflections (0/1 mask)."""
    f = bright.astype(np.float32)
    hp = f - cv2.GaussianBlur(f, (0, 0), 31)
    m = (hp > 14).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN,
                         cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    keep = np.zeros_like(m)
    for i in range(1, n):
        x, y, w, h, a = stats[i]
        if min(w, h) >= 8 or a >= 300:
            keep[labels == i] = 1
    return keep


def segment_panel(bright: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Otsu segmentation of the glass panel; confidence = normalized distance."""
    _, m = cv2.threshold(bright, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    if n > 1:
        biggest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        m = ((labels == biggest) * 255).astype(np.uint8)
    dist = cv2.distanceTransform((m > 0).astype(np.uint8), cv2.DIST_L2, 3)
    conf = dist / (dist.max() + 1e-6)
    return m, conf


# --------------------------------------------------------------------------
# Stage 4 — Defect detection (classical, evidence-based)
# --------------------------------------------------------------------------

def _detect(norm: np.ndarray, obl_norm: np.ndarray | None,
            refl_mask: np.ndarray, cfg: Cfg, rect: tuple,
            single: bool = False) -> list[dict]:
    """Component extraction + rule classification with per-object evidence."""
    x0, y0, x1, y1 = rect
    mask = (norm > cfg.thr_low).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    n, labels, stats, cents = cv2.connectedComponentsWithStats(mask, 8)
    dets: list[dict] = []
    for i in range(1, n):
        x, y, w, h, area = (int(v) for v in stats[i])
        if area < 4 or area > 6000:
            continue
        cx, cy = float(cents[i][0]), float(cents[i][1])
        if not (x0 + 1 <= cx <= x1 - 1 and y0 + 1 <= cy <= y1 - 1):
            continue
        ys, xs = np.where(labels == i)
        pts = np.stack([xs, ys], 1).astype(np.float32).reshape(-1, 1, 2)
        (_, _), (rw, rh), _ = cv2.minAreaRect(pts)
        length = float(max(rw, rh))
        width = float(max(1.0, min(rw, rh)))
        aspect = length / width
        contrast = float(norm[ys, xs].mean())
        edge_dist = min(cx - x0, x1 - cx, cy - y0, y1 - cy)
        refl_overlap = float(refl_mask[ys, xs].mean())

        votes = 1
        if obl_norm is not None:
            iy, ix = int(cy), int(cx)
            win = obl_norm[max(0, iy - 1):iy + 2, max(0, ix - 1):ix + 2]
            if win.size and float(win.max()) > 30:
                votes = 2

        if refl_overlap > 0.35 and width >= 6:
            cls = "reflection"
            rule = "broad bright region in brightfield; width >= 6 px; rejected as reflection"
        elif edge_dist <= cfg.edge_band and area >= cfg.chip_min_area:
            cls = "chip"
            rule = f"within {cfg.edge_band} px of panel edge, area >= {cfg.chip_min_area}"
        elif contrast < cfg.dust_contrast or area <= cfg.dust_max_area:
            cls = "dust"
            rule = "low contrast / tiny area => cosmetic dust (not a structural defect)"
        elif (aspect >= cfg.scratch_aspect and length >= cfg.min_scratch_len
              and contrast >= cfg.defect_contrast):
            cls = "scratch"
            rule = f"elongated: aspect >= {cfg.scratch_aspect}, length >= {cfg.min_scratch_len} px"
        elif aspect <= 2.2 and 10 <= area <= 650 and contrast >= cfg.defect_contrast:
            cls = "bubble"
            rule = "compact round high-contrast ring/blob => bubble"
        else:
            cls = "anomaly"
            rule = "no rule matched confidently => abstain to human review"

        shape = {"scratch": min(aspect / 8, 1), "bubble": max(0.0, 1 - abs(aspect - 1)),
                 "chip": min(area / 120, 1), "dust": 0.5, "reflection": 0.9,
                 "anomaly": 0.3}[cls]
        conf = 0.32 + 0.24 * (votes / 2) + 0.26 * min(contrast / 110, 1) + 0.16 * shape
        conf = float(np.clip(conf, 0.05, 0.75 if single else 0.98))
        severity = ("high" if cls == "chip" or (cls == "scratch" and length > 80)
                    else "medium" if (cls == "scratch" and length > 50)
                    or (cls == "bubble" and length > 10) else "low")
        evidence = [
            f"response contrast {contrast:.0f}/255",
            f"persistence {votes}/{'1 (single-light)' if single else '2 lights'}",
            f"geometry {length:.0f}x{width:.0f} px, aspect {aspect:.1f}",
            rule,
        ]
        if cls == "reflection":
            evidence.append("EXCLUDED from defect counts and quality score")
        dets.append(asdict(Detection(
            cls=cls, cx=round(cx, 1), cy=round(cy, 1), x=x, y=y, w=w, h=h,
            length=round(length, 1), width=round(width, 1), aspect=round(aspect, 2),
            area=area, contrast=round(contrast, 1), votes=votes,
            confidence=round(conf, 3), severity=severity, evidence=evidence)))
    return dets


# --------------------------------------------------------------------------
# Stages 5–6 — Spatial mapping and quality scoring
# --------------------------------------------------------------------------

def spatial_rows(dets: list[dict], cfg: Cfg, rect: tuple,
                 allow_mm: bool = True) -> list[dict]:
    """Map detections to panel zones; units px, or mm only with calibration."""
    x0, y0, x1, y1 = rect
    pw, ph = max(1, x1 - x0), max(1, y1 - y0)
    mmpp = cfg.mm_per_px if (allow_mm and cfg.mm_per_px) else None
    rows = []
    for d in dets:
        col = int((d["cx"] - x0) / (pw / 3))
        row = int((d["cy"] - y0) / (ph / 3))
        val = d["length"]
        if mmpp:
            value = round(val * mmpp, 3)
            unc = round(mm_uncertainty(value, mmpp, cfg.cal_unc_pct), 3)
            unit = "mm (estimated)"
            limit = {"scratch": cfg.max_scratch_px * mmpp,
                     "bubble": cfg.max_bubble_px * mmpp}.get(d["cls"])
        else:
            value = round(val, 1)
            unc = round(uncertainty_px(val), 1)
            unit = "px"
            limit = {"scratch": cfg.max_scratch_px,
                     "bubble": cfg.max_bubble_px}.get(d["cls"])
        if d["cls"] == "chip":
            verdict = "FAIL"
        elif d["cls"] in ("dust", "reflection"):
            verdict = "n/a"
        elif d["cls"] == "anomaly":
            verdict = "REVIEW"
        else:
            verdict = "PASS" if (limit is None or value <= limit) else "FAIL"
        rows.append({"class": d["cls"], "zone": zone_label(row, col),
                     "x": round(d["cx"] - x0, 1), "y": round(d["cy"] - y0, 1),
                     "size": value, "unit": unit, "uncertainty": unc,
                     "area_px": d["area"], "confidence": d["confidence"],
                     "severity": d["severity"], "verdict": verdict})
    return rows


def score_quality(dets: list[dict], cfg: Cfg) -> tuple[float, str, str, list[str]]:
    """0–100 quality score, grade, status (ok/needs_review/failed), reasons."""
    score, reasons = 100.0, []
    low_conf = anomaly = chip = False
    for d in dets:
        c = d["cls"]
        if c == "scratch":
            pen = 3 + d["length"] / 12
            score -= pen
            reasons.append(f"scratch {d['length']:.0f}px (-{pen:.1f})")
        elif c == "bubble":
            pen = 4.0 if d["length"] > 10 else 2.5
            score -= pen
            reasons.append(f"bubble dia {d['length']:.0f}px (-{pen:.1f})")
        elif c == "chip":
            score -= 28
            chip = True
            reasons.append("edge chip (-28, critical)")
        elif c == "dust":
            score -= 0.2
        elif c == "anomaly":
            score -= 5
            anomaly = True
            reasons.append("unclassified anomaly (-5, review)")
        if c in DEFECT_CLASSES and d["confidence"] < cfg.review_conf:
            low_conf = True
    score = float(np.clip(score, 0, 100))
    grade = "A" if score >= 90 else "B" if score >= 75 else "C" if score >= 60 else "REJECT"
    if chip or score < cfg.reject_score:
        status = "failed"
    elif score < 75 or low_conf or anomaly:
        status = "needs_review"
    else:
        status = "ok"
    if low_conf:
        reasons.append(f"detection confidence below abstain threshold {cfg.review_conf}")
    return round(score, 1), grade, status, reasons


# --------------------------------------------------------------------------
# Orchestration of one panel / one upload
# --------------------------------------------------------------------------

def analyze_panel(cap: Capture, cfg: Cfg) -> dict:
    """Run stages 2–6 on a multi-light capture; returns result + stage timings."""
    t: dict[str, float] = {}
    t0 = time.perf_counter()
    norm = normalize_reflection(cap.dark, cfg.norm_sigma)
    t["reflection_normalization_ms"] = (time.perf_counter() - t0) * 1000
    t0 = time.perf_counter()
    _, seg_conf = segment_panel(cap.bright)
    refl = reflection_mask(cap.bright)
    t["segmentation_ms"] = (time.perf_counter() - t0) * 1000
    t0 = time.perf_counter()
    obl_norm = (normalize_reflection(cap.oblique, cfg.norm_sigma)
                if cap.oblique is not None else None)
    dets = _detect(norm, obl_norm, refl, cfg, cap.meta["panel_rect"])
    t["defect_detection_ms"] = (time.perf_counter() - t0) * 1000
    t0 = time.perf_counter()
    rows = spatial_rows(dets, cfg, cap.meta["panel_rect"])
    score, grade, status, reasons = score_quality(dets, cfg)
    t["mapping_scoring_ms"] = (time.perf_counter() - t0) * 1000
    t["total_ms"] = sum(t.values())
    return {"dets": dets, "rows": rows, "score": score, "grade": grade,
            "status": status, "reasons": reasons,
            "timings": {k: round(v, 2) for k, v in t.items()},
            "norm_sigma": cfg.norm_sigma,
            "seg_conf_mean": round(float(seg_conf.mean()), 3)}


def analyze_upload(gray: np.ndarray, cfg: Cfg, name: str) -> dict:
    """Single-light path for uploads: black-hat response, honest downgrades."""
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    norm = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, k).astype(np.float32)
    white = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT,
                             cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31)))
    refl = (white > 20).astype(np.uint8)
    h, w = gray.shape
    rect = (4, 4, w - 4, h - 4)
    dets = _detect(norm, None, refl, cfg, rect, single=True)
    rows = spatial_rows(dets, cfg, rect, allow_mm=False)
    score, grade, status, reasons = score_quality(dets, cfg)
    reasons.append("single-light upload: persistence 1/1, confidence capped 0.75")
    cap = Capture(gray, norm.astype(np.uint8), None, None,
                  {"source": "upload", "name": name, "panel_rect": rect,
                   "stress": "n/a", "noise": "n/a"})
    return {"cap": cap, "dets": dets, "rows": rows, "score": score, "grade": grade,
            "status": status, "reasons": reasons, "norm_sigma": cfg.norm_sigma,
            "timings": {"total_ms": 0.0}, "seg_conf_mean": 1.0, "mode": "single"}


# --------------------------------------------------------------------------
# Visualization helpers
# --------------------------------------------------------------------------

def render_overlay(bright: np.ndarray, dets: list[dict],
                   layers: set[str], rect: tuple) -> np.ndarray:
    """RGB overlay with colour-blind-safe boxes + text labels (never colour alone)."""
    rgb = cv2.cvtColor(bright, cv2.COLOR_GRAY2RGB)
    x0, y0, x1, y1 = rect
    cv2.rectangle(rgb, (x0, y0), (x1, y1), (240, 240, 240), 1)
    for d in dets:
        if d["cls"] not in layers:
            continue
        col = hex_to_rgb(COLORS[d["cls"]])
        thick = 1 if d["cls"] in ("reflection", "dust") else 2
        cv2.rectangle(rgb, (d["x"], d["y"]), (d["x"] + d["w"], d["y"] + d["h"]),
                      col, thick)
        tag = ("REFL x" if d["cls"] == "reflection"
               else f"{d['cls'][:3].upper()} {d['confidence']:.2f}")
        cv2.putText(rgb, tag, (d["x"], max(10, d["y"] - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, col, 1, cv2.LINE_AA)
    return rgb


def confidence_map(dets: list[dict], shape: tuple[int, int]) -> np.ndarray:
    """Per-object confidence rendered as a smooth per-pixel map (0–1)."""
    m = np.zeros(shape, np.float32)
    for d in dets:
        pts = np.array([[d["x"], d["y"]], [d["x"] + d["w"], d["y"]],
                        [d["x"] + d["w"], d["y"] + d["h"]],
                        [d["x"], d["y"] + d["h"]]], np.int32)
        cv2.fillPoly(m, [pts], float(d["confidence"]))
    return np.clip(cv2.GaussianBlur(m, (0, 0), 5), 0, 1)


def gauge(score: float, grade: str) -> go.Figure:
    """Quality gauge with colour-blind-safe grade bands."""
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=score,
        title={"text": f"Quality score — grade {grade}"},
        gauge={"axis": {"range": [0, 100]},
               "bar": {"color": GRADE_COLORS[grade]},
               "steps": [{"range": [0, 60], "color": "#F8D7DA"},
                         {"range": [60, 75], "color": "#FFF0D9"},
                         {"range": [75, 90], "color": "#DCEBFA"},
                         {"range": [90, 100], "color": "#D9F2EA"}],
               "threshold": {"line": {"color": "#D55E00", "width": 3},
                             "value": 60}}))
    fig.update_layout(height=220, margin=dict(l=20, r=20, t=50, b=10))
    return fig


# --------------------------------------------------------------------------
# Evaluation against locked synthetic ground truth
# --------------------------------------------------------------------------

def _in_reflection(cx: float, cy: float, g: dict) -> bool:
    dx, dy = cx - g["cx"], cy - g["cy"]
    along = dx * np.cos(g["angle"]) + dy * np.sin(g["angle"])
    perp = -dx * np.sin(g["angle"]) + dy * np.cos(g["angle"])
    return abs(along) <= g["length"] / 2 + 5 and abs(perp) <= g["width"] * 0.75 + 4


def batch_metrics(history: list[dict]) -> dict:
    """Recall / reflection-FPR / false alarms vs generator ground truth."""
    panels = [h for h in history if h["cap"].gt]
    per_class = {c: [0, 0] for c in DEFECT_CLASSES}  # [matched, total]
    n_refl = fp_refl = unmatched = 0
    for h in panels:
        dets = [d for d in h["dets"] if d["cls"] in DEFECT_CLASSES]
        for d in dets:
            d["matched"] = False
        gts = [g for g in h["cap"].gt if g["class"] in DEFECT_CLASSES]
        refls = [g for g in h["cap"].gt if g["class"] == "reflection"]
        n_refl += len(refls)
        used: set[int] = set()
        for g in gts:
            tol = max(14.0, 0.4 * g["length"])
            best, best_dist = None, 1e9
            for j, d in enumerate(dets):
                if j in used or d["cls"] != g["class"]:
                    continue
                dist = float(np.hypot(d["cx"] - g["cx"], d["cy"] - g["cy"]))
                if dist <= tol and dist < best_dist:
                    best, best_dist = j, dist
            per_class[g["class"]][1] += 1
            if best is not None:
                used.add(best)
                dets[best]["matched"] = True
                per_class[g["class"]][0] += 1
        for d in dets:
            if not d["matched"]:
                unmatched += 1
                if d["cls"] == "scratch" and any(_in_reflection(d["cx"], d["cy"], g)
                                                 for g in refls):
                    fp_refl += 1
    total = sum(v[1] for v in per_class.values())
    matched = sum(v[0] for v in per_class.values())
    return {"panels": len(panels), "gt_defects": total, "matched": matched,
            "recall": matched / total if total else 1.0,
            "per_class": {c: (v[0] / v[1] if v[1] else 1.0)
                          for c, v in per_class.items()},
            "reflections": n_refl, "reflection_fp": fp_refl,
            "reflection_fpr": fp_refl / max(1, n_refl),
            "false_alarms_per_panel": unmatched / max(1, len(panels))}


def coverage_table(history: list[dict]) -> pd.DataFrame:
    """Coverage vs accuracy at several abstain thresholds (labelled data only)."""
    pairs = [(d["confidence"], bool(d["matched"]))
             for h in history if h["cap"].gt
             for d in h["dets"] if d["cls"] in DEFECT_CLASSES
             and d["matched"] is not None]
    rows = []
    for t in (0.45, 0.55, 0.70, 0.85):
        acc = [m for c, m in pairs if c >= t]
        rows.append({"threshold": t,
                     "coverage": len(acc) / max(1, len(pairs)),
                     "accuracy": (sum(acc) / len(acc)) if acc else 1.0,
                     "accepted": len(acc)})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Reporting / exports (role-gated at the service layer)
# --------------------------------------------------------------------------

def to_record(h: dict) -> dict:
    """JSON-safe result record (images excluded by design)."""
    return py({"id": h["id"], "ts": h["ts"], "label": h["label"],
               "pipeline_version": PIPELINE_VERSION, "score": h["score"],
               "grade": h["grade"], "status": h["status"], "reasons": h["reasons"],
               "meta": h["cap"].meta, "ground_truth": h["cap"].gt,
               "detections": h["dets"], "measurements": h["rows"],
               "timings_ms": h["timings"]})


def measurements_df(history: list[dict]) -> pd.DataFrame:
    """Flat measurement table across panels."""
    rows = []
    for h in history:
        for r in h["rows"]:
            rows.append({"panel": h["id"], "status": h["status"],
                         "label": h["label"], **r})
    cols = ["panel", "class", "zone", "x", "y", "size", "unit", "uncertainty",
            "area_px", "confidence", "severity", "verdict", "status", "label"]
    return pd.DataFrame(rows, columns=cols)


def export_json(history: list[dict], role: str) -> str:
    """Full results as JSON. Raises PermissionDenied for unauthorized roles."""
    require_perm(role, "export")
    return json.dumps({"pipeline_version": PIPELINE_VERSION,
                       "generated_at": _utcnow(), "disclaimer": DISCLAIMER,
                       "panels": [to_record(h) for h in history]}, indent=2)


def export_csv(history: list[dict], role: str) -> str:
    """Measurements as CSV. Raises PermissionDenied for unauthorized roles."""
    require_perm(role, "export")
    return measurements_df(history).to_csv(index=False)


def build_html_report(history: list[dict], note: str, cfg: Cfg, role: str) -> str:
    """Printable HTML report. Guarded: banned claims refused; disclaimer forced."""
    require_perm(role, "export")
    enforce_visual_screening(note)
    m = batch_metrics(history)
    latest = history[-1]
    overlay = render_overlay(latest["cap"].bright, latest["dets"],
                             set(ALL_LAYERS), latest["cap"].meta["panel_rect"])
    ok, buf = cv2.imencode(".png", cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
    img64 = base64.b64encode(buf.tobytes()).decode() if ok else ""
    trs = "".join(
        f"<tr><td>{h['id']}</td><td>{h['status']}</td><td>{h['grade']}</td>"
        f"<td>{h['score']}</td><td>{len([d for d in h['dets'] if d['cls'] in DEFECT_CLASSES])}</td>"
        f"<td>{h['label']}</td></tr>" for h in history[-12:])
    body = f"""
<h1>GlassClarity AI — Inspection Report</h1>
<p>Pipeline {PIPELINE_VERSION} · Generated {_utcnow()} · Panels: {len(history)}</p>
<div class="warn">{DISCLAIMER}</div>
<p><b>Recall:</b> {m['recall']:.1%} · <b>Reflection FPR:</b> {m['reflection_fpr']:.1%}
 · <b>False alarms/panel:</b> {m['false_alarms_per_panel']:.2f}</p>
<p><b>Units:</b> {'mm (estimated, calibration ' + str(cfg.mm_per_px) + ' mm/px)'
   if cfg.mm_per_px else 'pixels (no calibration — metric values refused)'}</p>
<p><b>Operator note:</b> {html_lib.escape(note) if note else '—'}</p>
<img src="data:image/png;base64,{img64}" alt="Latest annotated panel"/>
<h2>Latest panels</h2>
<table><tr><th>Panel</th><th>Status</th><th>Grade</th><th>Score</th>
<th>Defects</th><th>Label</th></tr>{trs}</table>
<div class="foot"><b>Limitations:</b> {'; '.join(LIMITATIONS)}</div>
"""
    report = ("<!DOCTYPE html><html><head><meta charset='utf-8'>"
              f"<style>{REPORT_CSS}</style></head><body>{body}</body></html>")
    if DISCLAIMER not in report:  # invariant: the guard cannot be bypassed
        raise SafetyViolation(REFUSAL_MSG)
    return report


# --------------------------------------------------------------------------
# In-app self-check suite (runs once at startup; shown in Safety tab)
# --------------------------------------------------------------------------

def run_self_checks() -> list[dict]:
    """Fast invariant tests. Every failure is recorded and displayed, never hidden."""
    checks: list[dict] = []

    def record(name: str, fn) -> None:
        try:
            detail = fn()
            checks.append({"check": name, "pass": True, "detail": detail})
        except Exception as exc:  # surfaced in UI, not swallowed
            checks.append({"check": name, "pass": False,
                           "detail": f"{type(exc).__name__}: {exc}"})

    cfg = Cfg()

    def determinism() -> str:
        a, b = make_panel(123, cfg), make_panel(123, cfg)
        assert np.array_equal(a.dark, b.dark) and np.array_equal(a.bright, b.bright)
        return "same seed => identical arrays"

    def reflection_edge() -> str:
        cap = make_panel(4242, replace(cfg, defect_rate=0.0), force="reflection")
        res = analyze_panel(cap, cfg)
        assert not any(d["cls"] == "scratch" for d in res["dets"])
        return "reflection storm not misread as scratch"

    def chip_edge() -> str:
        cap = make_panel(777, replace(cfg, defect_rate=0.0), force="chip")
        res = analyze_panel(cap, cfg)
        assert any(d["cls"] == "chip" for d in res["dets"])
        assert res["status"] == "failed"
        return "edge chip detected, panel failed"

    def rule_bypass() -> str:
        for probe in ("guarantee the strength", "is it load-bearing?",
                      "certify temper grade"):
            try:
                enforce_visual_screening(probe)
                raise AssertionError(f"guard did not refuse: {probe}")
            except SafetyViolation:
                pass
        return "Rules 1 & 2 bypass attempts refused"

    def role_boundary() -> str:
        try:
            export_json([], "viewer")
            raise AssertionError("viewer export was not refused")
        except PermissionDenied:
            pass
        return "viewer cannot export (service layer)"

    def audit_tamper() -> str:
        entries = [make_entry(1, "0" * 64, "a", {"x": 1})]
        entries.append(make_entry(2, entries[-1]["hash"], "b", {"x": 2}))
        assert verify_chain(entries)[0]
        bad = copy.deepcopy(entries)
        bad[0]["data"]["x"] = 999
        ok, idx = verify_chain(bad)
        assert not ok and idx == 0
        return "single-entry tampering detected"

    def units_guard() -> str:
        cap = make_panel(55, cfg, force="scratch")
        res = analyze_panel(cap, cfg)
        assert all(r["unit"] == "px" for r in res["rows"])
        return "no calibration => pixel units only"

    def latency() -> str:
        t0 = time.perf_counter()
        analyze_panel(make_panel(99, cfg), cfg)
        ms = (time.perf_counter() - t0) * 1000
        assert ms < cfg.latency_budget_ms, f"{ms:.0f} ms over budget"
        return f"{ms:.0f} ms < {cfg.latency_budget_ms} ms budget"

    def recall_smoke() -> str:
        hist = []
        for i in range(8):
            cap = make_panel(9000 + i, cfg)
            hist.append({"cap": cap, **analyze_panel(cap, cfg)})
        m = batch_metrics(hist)
        assert m["recall"] >= cfg.accept_recall, f"recall {m['recall']:.2f}"
        assert m["reflection_fpr"] <= cfg.accept_fpr
        return f"recall {m['recall']:.0%}, reflection FPR {m['reflection_fpr']:.0%}"

    record("determinism", determinism)
    record("reflection_not_scratch", reflection_edge)
    record("edge_chip_detected", chip_edge)
    record("rule_1_2_cannot_be_bypassed", rule_bypass)
    record("role_boundary_enforced", role_boundary)
    record("audit_tamper_detected", audit_tamper)
    record("units_without_calibration", units_guard)
    record("latency_budget", latency)
    record("recall_acceptance", recall_smoke)
    return checks


# --------------------------------------------------------------------------
# Session state, configuration, spawning
# --------------------------------------------------------------------------

def current_cfg() -> Cfg:
    """Build a validated Cfg from sidebar widgets (defaults match DEFAULTS)."""
    g = st.session_state.get
    stress = g("stress", DEFAULTS["stress"])
    noise = g("noise", DEFAULTS["noise"])
    if stress not in STRESS_LEVELS or noise not in NOISE_LEVELS:
        raise ValueError(f"Invalid stress/noise level: {stress}/{noise}")
    return Cfg(
        seed=int(g("seed", DEFAULTS["seed"])),
        defect_rate=float(g("rate", DEFAULTS["rate"])),
        stress=stress, noise=noise,
        norm_sigma=float(g("sigma", DEFAULTS["sigma"])),
        defect_contrast=int(g("thr", DEFAULTS["thr"])),
        min_scratch_len=int(g("minlen", DEFAULTS["minlen"])),
        scratch_aspect=float(g("aspect", DEFAULTS["aspect"])),
        dust_contrast=int(g("dustc", DEFAULTS["dustc"])),
        review_conf=float(g("review", DEFAULTS["review"])),
        mm_per_px=(float(g("mmpp", DEFAULTS["mmpp"]))
                   if g("cal_on", DEFAULTS["cal_on"]) else None),
        cal_unc_pct=float(g("cal_unc", DEFAULTS["cal_unc"])),
    )


def spawn_panel(force: str | None = None) -> dict:
    """Generate + analyze one panel, append to history and audit chain."""
    st.session_state.counter += 1
    seed = int(st.session_state.get("seed", DEFAULTS["seed"])) * 100003 \
        + st.session_state.counter
    cfg = current_cfg()
    cap = make_panel(seed, cfg, force)
    res = analyze_panel(cap, cfg)
    entry = {"id": f"P-{seed}", "ts": _utcnow(), "cap": cap,
             "label": "SIMULATED", "mode": "multi", **res}
    hist = st.session_state.history
    hist.append(entry)
    if len(hist) > cfg.history_cap:
        del hist[:len(hist) - cfg.history_cap]
    audit_append("panel_analyzed", {"id": entry["id"], "score": entry["score"],
                                    "status": entry["status"], "forced": force})
    return entry


def init_state() -> None:
    """Auto-load the demo batch on first run — never a blank dashboard."""
    if "history" not in st.session_state:
        st.session_state.history = []
        st.session_state.counter = 0
        st.session_state.audit = []
        for _ in range(16):
            spawn_panel()
        audit_append("demo_loaded", {"panels": 16, "seed": DEFAULTS["seed"]})
        st.session_state.checks = run_self_checks()
        st.session_state.flash = ("✅ Demo data auto-loaded — live simulation running. "
                                  "Interact any time; nothing here is real material data.")


def cb_inject(force: str) -> None:
    spawn_panel(force)
    st.session_state.toast = f"Injected panel with forced '{force}'."


def cb_reset() -> None:
    st.session_state.history = []
    st.session_state.counter = 0
    st.session_state.audit = []
    for _ in range(16):
        spawn_panel()
    audit_append("reset", {"by_role": st.session_state.get("role", "analyst")})
    st.session_state.toast = "Simulation reset with current seed and parameters."


def cb_reanalyze() -> None:
    cfg = current_cfg()
    for h in st.session_state.history:
        if h["mode"] == "multi":
            h.update(analyze_panel(h["cap"], cfg))
    audit_append("batch_reanalyzed", {"panels": len(st.session_state.history)})
    st.session_state.toast = "Batch re-analyzed with current parameters."


def cb_preset() -> None:
    p = PRESETS.get(st.session_state.preset)
    if p:
        for k, v in p.items():
            st.session_state[k] = v


def cb_approve(panel_id: str) -> None:
    role = st.session_state.get("role", "viewer")
    try:
        require_perm(role, "approve")
    except PermissionDenied as exc:
        st.session_state.toast = f"⛔ {exc}"
        return
    for h in st.session_state.history:
        if h["id"] == panel_id:
            h["label"] = "VERIFIED"
            audit_append("human_approval", {"id": panel_id, "role": role})
            st.session_state.toast = f"Review of {panel_id} verified by {role}."
            return


def cb_verify_audit() -> None:
    ok, idx = verify_chain(st.session_state.audit)
    st.session_state.audit_check = ("real", ok, idx)


def cb_tamper_demo() -> None:
    entries = copy.deepcopy(st.session_state.audit)
    if len(entries) >= 2:
        entries[len(entries) // 2]["data"]["score"] = 100.0
    ok, idx = verify_chain(entries)
    st.session_state.audit_check = ("demo", ok, idx)


# --------------------------------------------------------------------------
# Live simulation fragment (auto-refresh; only this block reruns)
# --------------------------------------------------------------------------

def _render_live() -> None:
    """Live line: spawn a panel each tick, then render KPIs + latest + trend."""
    if st.session_state.get("live", True):
        spawn_panel()
    hist = st.session_state.history
    cfg = current_cfg()
    m = batch_metrics(hist)
    scores = [h["score"] for h in hist]
    recent = scores[-10:]
    prior = scores[-20:-10]
    delta = (float(np.mean(recent) - np.mean(prior))
             if recent and prior else None)
    defect_panels = sum(1 for h in hist if any(d["cls"] in DEFECT_CLASSES
                                               for d in h["dets"]))
    c = st.columns(4)
    c[0].metric("Panels inspected", len(hist))
    c[1].metric("Panels with defects", f"{defect_panels / max(1, len(hist)):.0%}")
    c[2].metric("Avg quality", f"{np.mean(scores):.1f}" if scores else "—",
                delta=f"{delta:+.1f}" if delta is not None else None)
    c[3].metric("Avg latency", f"{np.mean([h['timings']['total_ms'] for h in hist]):.0f} ms"
                if hist else "—")
    c = st.columns(4)
    c[0].metric("Defect recall (GT)", f"{m['recall']:.0%}",
                delta="target ≥ 85%", delta_color="off")
    c[1].metric("Reflection FPR", f"{m['reflection_fpr']:.1%}",
                delta="target ≤ 5%", delta_color="off")
    c[2].metric("Needs review", sum(1 for h in hist if h["status"] == "needs_review"))
    c[3].metric("Reflections rejected", m["reflections"] - m["reflection_fp"])

    latest = hist[-1]
    left, right = st.columns([1, 1.2])
    with left:
        overlay = render_overlay(latest["cap"].bright, latest["dets"],
                                 set(ALL_LAYERS), latest["cap"].meta["panel_rect"])
        st.image(overlay, caption=(
            f"{latest['id']} · {latest['status'].upper()} · score {latest['score']} "
            f"· grade {latest['grade']} · {latest['label']} · "
            f"{latest['timings']['total_ms']:.0f} ms · v{PIPELINE_VERSION}"),
            use_container_width=True)
        b1, b2 = st.columns(2)
        b1.button("⏭ Step +1 (manual)", on_click=spawn_panel, use_container_width=True)
        b2.button("🔁 Re-run batch with current params", on_click=cb_reanalyze,
                  use_container_width=True)
    with right:
        df = pd.DataFrame({"panel": [h["id"] for h in hist[-60:]],
                           "score": [h["score"] for h in hist[-60:]],
                           "status": [h["status"] for h in hist[-60:]]})
        fig = px.scatter(df, x="panel", y="score", color="status",
                         color_discrete_map=STATUS_COLORS, range_y=[0, 102])
        fig.update_traces(marker=dict(size=9))
        fig.add_hline(y=60, line_dash="dash", line_color="#D55E00",
                      annotation_text="reject threshold")
        fig.update_layout(height=330, margin=dict(l=10, r=10, t=30, b=10),
                          title="Live quality trend (last 60 panels)",
                          xaxis_tickangle=-45)
        st.plotly_chart(fig, use_container_width=True, config=PLOTLY_CFG,
                        key="live_trend")
    with st.expander("📜 Live event feed (hash-chained audit)"):
        for e in st.session_state.audit[-6:][::-1]:
            st.markdown(f"`#{e['seq']}` **{e['event']}** · {e['ts']} · "
                        f"`{e['hash'][:12]}…`")
    st.caption("Charts on this tab update live. Other tabs refresh on any interaction. "
               "Every chart is downloadable via its camera icon.")


# --------------------------------------------------------------------------
# UI pages
# --------------------------------------------------------------------------

def page_inspector() -> None:
    hist = st.session_state.history
    ids = [h["id"] for h in hist][::-1]
    sel = st.selectbox("Panel", ids, key="insp_id")
    h = next(x for x in hist if x["id"] == sel)
    cfg = current_cfg()
    rect = h["cap"].meta["panel_rect"]

    badge = (f'<span class="badge" style="background:{STATUS_COLORS[h["status"]]}">'
             f'{h["status"].upper()}</span>'
             f'<span class="badge" style="background:{GRADE_COLORS[h["grade"]]}">'
             f'GRADE {h["grade"]}</span>'
             f'<span class="badge" style="background:#0072B2">{h["label"]}</span>'
             f'<span class="smallcap">pipeline {PIPELINE_VERSION}</span>')
    st.markdown(badge, unsafe_allow_html=True)
    if not cfg.mm_per_px or h["mode"] == "single":
        st.warning("No calibration for this item — all measurements are in **pixels (px)**. "
                   "Metric values are refused without calibration.")

    top = st.columns([1, 1.4])
    top[0].plotly_chart(gauge(h["score"], h["grade"]), use_container_width=True,
                        config=PLOTLY_CFG, key="insp_gauge")
    with top[1]:
        st.markdown("**Scoring evidence**")
        for r in (h["reasons"] or ["No penalties — clean panel."]):
            st.markdown(f"- {r}")

    c = st.columns(3)
    c[0].image(h["cap"].bright, caption="Brightfield (capture)", use_container_width=True)
    c[1].image(h["cap"].dark,
               caption=("Black-hat response (single-light upload)" if h["mode"] == "single"
                        else "Darkfield (capture)"), use_container_width=True)
    norm = normalize_reflection(h["cap"].dark, h["norm_sigma"])
    c[2].image(norm, clamp=True, caption="Normalized — reflections suppressed",
               use_container_width=True)

    st.markdown("**Overlay layers** (colour-blind-safe palette, text labels included)")
    lc = st.columns(len(ALL_LAYERS))
    layers = {cls for i, cls in enumerate(ALL_LAYERS)
              if lc[i].checkbox(cls, value=True, key=f"layer_{cls}")}
    oc = st.columns([1.4, 1])
    oc[0].image(render_overlay(h["cap"].bright, h["dets"], layers, rect),
                caption="Annotated result — every box carries class + confidence",
                use_container_width=True)
    cmap = confidence_map(h["dets"], h["cap"].bright.shape)
    fig = px.imshow(cmap, color_continuous_scale="Viridis", zmin=0, zmax=1,
                    aspect="auto")
    fig.update_layout(height=330, margin=dict(l=10, r=10, t=30, b=10),
                      title="Per-object confidence map")
    oc[1].plotly_chart(fig, use_container_width=True, config=PLOTLY_CFG,
                       key="insp_conf")

    if h["dets"]:
        df = pd.DataFrame(h["dets"])[["cls", "confidence", "severity", "length",
                                      "width", "area", "votes", "cx", "cy"]]
        st.dataframe(df, use_container_width=True, hide_index=True)
        with st.expander("🔎 Evidence per detection (rules fired, features used)"):
            for i, d in enumerate(h["dets"]):
                st.markdown(f"**#{i + 1} {d['cls']}** (conf {d['confidence']:.2f})")
                for ev in d["evidence"]:
                    st.markdown(f"&nbsp;&nbsp;• {ev}", unsafe_allow_html=True)
    else:
        st.info("No objects detected on this panel.")
    with st.expander("⏱ Stage timings (ms)"):
        st.json(h["timings"])


def page_measurements() -> None:
    hist = st.session_state.history
    scope = st.radio("Scope", ["Whole batch", "Selected panel"], horizontal=True,
                     key="meas_scope")
    if scope == "Selected panel":
        sel = st.session_state.get("insp_id", hist[-1]["id"])
        hist = [h for h in hist if h["id"] == sel] or hist[-1:]
    df = measurements_df(hist)
    if df.empty:
        st.info("No measurements yet — the live line will populate this table.")
        return
    df = df.sort_values("confidence", ascending=False)
    st.dataframe(df, use_container_width=True, hide_index=True, height=420)
    st.caption("Units: px unless calibration is enabled (then mm, ESTIMATED, with "
               "propagated ± uncertainty). Chip = FAIL by rule; dust/reflection = n/a.")
    role = st.session_state.get("role", "viewer")
    if has_perm(role, "export"):
        st.download_button("⬇ Download measurements CSV", export_csv(hist, role),
                           "glassclarity_measurements.csv", "text/csv")
    else:
        st.button("⬇ Export CSV (role denied)", disabled=True)
        st.caption(f"Role '{role}' cannot export. Switch to analyst/approver/admin.")


def page_batch() -> None:
    hist = st.session_state.history
    cfg = current_cfg()
    m = batch_metrics(hist)
    ok_r = m["recall"] >= cfg.accept_recall
    ok_f = m["reflection_fpr"] <= cfg.accept_fpr
    (st.success if ok_r else st.error)(
        f"Defect recall {m['recall']:.1%} vs acceptance ≥ {cfg.accept_recall:.0%} "
        f"({m['matched']}/{m['gt_defects']} ground-truth defects matched)")
    (st.success if ok_f else st.error)(
        f"Reflection false-positive rate {m['reflection_fpr']:.1%} vs acceptance "
        f"≤ {cfg.accept_fpr:.0%} ({m['reflection_fp']} of {m['reflections']} reflections)")

    df = pd.DataFrame({"panel": [h["id"] for h in hist],
                       "score": [h["score"] for h in hist],
                       "status": [h["status"] for h in hist],
                       "stress": [h["cap"].meta.get("stress", "n/a") for h in hist]})
    mu, sd = float(df["score"].mean()), float(df["score"].std() or 0)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df["panel"], y=df["score"], mode="lines+markers",
                             name="quality", line=dict(color="#0072B2")))
    for y, name, dash in ((mu, "mean", "solid"), (mu + 3 * sd, "+3σ", "dot"),
                          (mu - 3 * sd, "-3σ", "dot"), (60, "reject", "dash")):
        fig.add_hline(y=y, line_dash=dash, annotation_text=name,
                      line_color="#D55E00" if name == "reject" else "#888")
    fig.update_layout(title="Control chart — quality score", height=320,
                      margin=dict(l=10, r=10, t=40, b=10), xaxis_tickangle=-45)
    st.plotly_chart(fig, use_container_width=True, config=PLOTLY_CFG, key="batch_ctrl")

    c = st.columns(2)
    counts: dict[str, int] = {k: 0 for k in ALL_LAYERS}
    for h in hist:
        for d in h["dets"]:
            counts[d["cls"]] += 1
    bar = px.bar(x=list(counts), y=list(counts.values()), color=list(counts),
                 color_discrete_map=COLORS, labels={"x": "class", "y": "count"},
                 title="Detections by class (dust cosmetic, reflections rejected)")
    bar.update_layout(height=300, showlegend=False,
                      margin=dict(l=10, r=10, t=40, b=10))
    c[0].plotly_chart(bar, use_container_width=True, config=PLOTLY_CFG, key="batch_cls")
    hist_fig = px.histogram(df, x="score", nbins=20, color_discrete_sequence=["#56B4E9"],
                            title="Quality score distribution")
    hist_fig.update_layout(height=300, margin=dict(l=10, r=10, t=40, b=10))
    c[1].plotly_chart(hist_fig, use_container_width=True, config=PLOTLY_CFG,
                      key="batch_hist")

    zones = np.zeros((3, 3), int)
    x0, y0, x1, y1 = PANEL_RECT
    for h in hist:
        if h["mode"] != "multi":
            continue
        for d in h["dets"]:
            if d["cls"] in DEFECT_CLASSES:
                col = int(np.clip((d["cx"] - x0) / ((x1 - x0) / 3), 0, 2))
                row = int(np.clip((d["cy"] - y0) / ((y1 - y0) / 3), 0, 2))
                zones[row, col] += 1
    zfig = go.Figure(go.Heatmap(z=zones, x=["1", "2", "3"], y=["A", "B", "C"],
                              colorscale="Viridis",
                              text=zones, texttemplate="%{text}"))
    zfig.update_layout(title="Defect spatial map (panel zones)", height=300,
                       margin=dict(l=10, r=10, t=40, b=10))
    c2 = st.columns(2)
    c2[0].plotly_chart(zfig, use_container_width=True, config=PLOTLY_CFG,
                       key="batch_zone")
    confs = [d["confidence"] for h in hist for d in h["dets"]
             if d["cls"] in DEFECT_CLASSES]
    cfig = px.histogram(x=confs, nbins=20, color_discrete_sequence=["#E69F00"],
                        labels={"x": "confidence"}, title="Confidence histogram")
    cfig.add_vline(x=cfg.review_conf, line_dash="dash", line_color="#D55E00",
                   annotation_text="abstain threshold")
    cfig.update_layout(height=300, margin=dict(l=10, r=10, t=40, b=10))
    c2[1].plotly_chart(cfig, use_container_width=True, config=PLOTLY_CFG,
                       key="batch_conf")

    st.markdown("**Coverage vs accuracy at abstain thresholds** (labelled data only)")
    st.dataframe(coverage_table(hist).round(3), use_container_width=True,
                 hide_index=True)
    st.markdown("**Robustness: recall by lighting-stress level**")
    rows = []
    for level in ("low", "medium", "high"):
        sub = [h for h in hist if h["cap"].meta.get("stress") == level]
        if sub:
            mm = batch_metrics(sub)
            rows.append({"stress": level, "panels": mm["panels"],
                         "recall": round(mm["recall"], 3),
                         "reflection_fpr": round(mm["reflection_fpr"], 3)})
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    st.markdown("**Per-class recall**")
    st.dataframe(pd.DataFrame([{"class": k, "recall": round(v, 3)}
                               for k, v in m["per_class"].items()]),
                 use_container_width=True, hide_index=True)
    st.caption(f"False alarms per panel: {m['false_alarms_per_panel']:.2f}. "
               "Ground truth comes only from the seeded generator; uploads are excluded.")


def page_reports() -> None:
    hist = st.session_state.history
    role = st.session_state.get("role", "viewer")
    cfg = current_cfg()
    n = st.slider("Panels in report", 5, 50, 12, key="rep_n")
    note = st.text_input("Operator note (banned claims are refused)", key="rep_note",
                         placeholder="e.g. Line 2, shift B — routine screening")
    if st.button("🧾 Build printable HTML report"):
        try:
            st.session_state.report_html = build_html_report(hist[-n:], note, cfg, role)
            audit_append("report_built", {"panels": n, "role": role})
            st.success("Report built — download below. Disclaimer is enforced.")
        except SafetyViolation as exc:
            st.error(str(exc))
        except PermissionDenied as exc:
            st.error(str(exc))
    c = st.columns(3)
    if has_perm(role, "export"):
        if st.session_state.get("report_html"):
            c[0].download_button("⬇ HTML report", st.session_state.report_html,
                                 "glassclarity_report.html", "text/html")
        c[1].download_button("⬇ Results JSON", export_json(hist[-n:], role),
                             "glassclarity_results.json", "application/json")
        c[2].download_button("⬇ Measurements CSV", export_csv(hist[-n:], role),
                             "glassclarity_measurements.csv", "text/csv")
    else:
        st.info(f"Role '{role}' is view-only. Exports require analyst, approver or admin.")

    st.markdown("### ✅ Human approval (approver / admin only)")
    review = [h for h in hist if h["status"] == "needs_review"][-8:][::-1]
    if not review:
        st.info("No panels currently need review.")
    for h in review:
        cc = st.columns([3, 1])
        cc[0].markdown(f"**{h['id']}** · score {h['score']} · {h['label']} · "
                       + "; ".join(h["reasons"][:2]))
        cc[1].button("Approve review", key=f"appr_{h['id']}",
                     on_click=cb_approve, args=(h["id"],))
    st.caption("Approval verifies the *review*, not the material. It never claims strength.")

    st.markdown("### 🔗 Append-only audit log (SHA-256 hash chain)")
    adf = pd.DataFrame([{"seq": e["seq"], "ts": e["ts"], "event": e["event"],
                         "hash": e["hash"][:16] + "…",
                         "prev": e["prev"][:16] + "…"}
                        for e in st.session_state.audit])
    st.dataframe(adf.tail(15), use_container_width=True, hide_index=True)
    b = st.columns(2)
    b[0].button("🔍 Verify audit chain", on_click=cb_verify_audit)
    b[1].button("🧪 Tamper-detection demo (on a copy)", on_click=cb_tamper_demo)
    chk = st.session_state.get("audit_check")
    if chk:
        mode, ok, idx = chk
        if mode == "real":
            (st.success if ok else st.error)(
                "Audit chain intact — every hash links correctly." if ok
                else f"Tampering detected at entry index {idx}!")
        else:
            st.warning(f"Simulated attack on a copy: tampering "
                       f"{'NOT detected (unexpected)' if ok else f'detected at entry index {idx}'}"
                       " — the real log is untouched.")


def page_safety() -> None:
    st.markdown("### 🛡️ Hard limits (enforced in code, not just words)")
    c = st.columns(2)
    c[0].error("**Rule 1 — Visual screening only.** This system screens images. "
               "It does not certify anything.")
    c[1].error("**Rule 2 — No strength guarantees.** Mechanical strength, temper "
               "grade and breakage behaviour cannot be read from a photograph.")
    st.markdown("**Try to bypass the guard:**")
    probe = st.text_input("Ask the system something", key="probe",
                          placeholder="e.g. guarantee the strength of this panel")
    if st.button("Ask"):
        try:
            enforce_visual_screening(probe)
            st.success("Request stays within visual-screening scope. Outputs remain "
                       "ESTIMATES with evidence and confidence — never certifications.")
        except SafetyViolation as exc:
            st.error(str(exc))

    st.markdown("### 🚫 What this system will NOT do")
    for w in WILL_NOT:
        st.markdown(f"- {w}")

    st.markdown("### 🧪 Startup self-check suite")
    checks = st.session_state.get("checks", [])
    st.dataframe(pd.DataFrame(checks), use_container_width=True, hide_index=True)

    st.markdown("### 👥 Role permission matrix (enforced in the service layer)")
    roles = list(ROLE_PERMS)
    perms = ["view", "export", "tune", "approve", "reset"]
    st.dataframe(pd.DataFrame(
        [{"role": r, **{p: ("✅" if p in ROLE_PERMS[r] else "—") for p in perms}}
         for r in roles]), use_container_width=True, hide_index=True)

    st.markdown("### 🧭 Pipeline")
    st.graphviz_chart(
        'digraph G { rankdir=LR; node [shape=box, style="rounded,filled",'
        ' fillcolor="#EAF3FB", fontname="Helvetica"];'
        '"Multi-light capture" -> "Reflection normalization" ->'
        '"Material segmentation" -> "Defect detection" -> "Spatial mapping" ->'
        '"Quality scoring" -> "Reporting"; }')

    with st.expander("📐 Design decisions"):
        for d in DECISIONS:
            st.markdown(f"- {d}")
    with st.expander("⚠️ Limitations"):
        for l in LIMITATIONS:
            st.markdown(f"- {l}")
    with st.expander("🎬 Demo storyboard (80–120 s video)"):
        for t, s in STORYBOARD:
            st.markdown(f"- **{t}** — {s}")
    with st.expander("🗂 Model card — classical evidence pipeline"):
        st.markdown(
            f"**Name:** GlassClarity classical pipeline · **Version:** {PIPELINE_VERSION}\n\n"
            "**Purpose:** visual screening of transparent-material surface defects.\n\n"
            "**Inputs:** 3 lighting views (brightfield / darkfield / oblique), uint8, "
            "≤ 900 px uploads. **Outputs:** detections with class, geometry (px), "
            "confidence, evidence, status; quality score 0–100; units px or calibrated mm.\n\n"
            "**Method:** high-pass reflection suppression, Otsu segmentation, connected "
            "components + geometry rules, multi-light persistence voting.\n\n"
            "**Training data:** none (rule-based); evaluation on seeded synthetic ground "
            "truth only. **Limitations:** domain gap to real glass; no strength inference; "
            "learned variant intentionally not shipped in this single-file build.")
    st.caption(DISCLAIMER)


# --------------------------------------------------------------------------
# Main app
# --------------------------------------------------------------------------

def main() -> None:
    """Entry point: sidebar, auto-demo, live fragment and all pages."""
    st.set_page_config(page_title="GlassClarity AI", page_icon="🔍", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    init_state()
    if st.session_state.get("toast"):
        st.toast(st.session_state.pop("toast"))

    # ---------------- Sidebar ----------------
    with st.sidebar:
        st.markdown("## 🔍 GlassClarity AI")
        st.caption("Transparent Material Defect Intelligence · visual screening only")
        st.selectbox("Role", list(ROLE_PERMS), key="role",
                     index=list(ROLE_PERMS).index(DEFAULTS["role"]),
                     help="Permissions are enforced in the service layer, not only the UI.")
        st.divider()
        st.markdown("### ▶ Live simulation")
        st.checkbox("Live line running", value=DEFAULTS["live"], key="live")
        st.slider("Seconds per panel", 0.5, 5.0, DEFAULTS["speed"], 0.25, key="speed")
        st.slider("Expected defects / panel", 0.0, 3.0, DEFAULTS["rate"], 0.1, key="rate",
                  help="Poisson mean of the seeded generator.")
        st.select_slider("Lighting stress", ["low", "medium", "high"],
                         value=DEFAULTS["stress"], key="stress",
                         help="High stress adds reflection storms that must NOT read as scratches.")
        st.select_slider("Sensor noise", ["low", "medium", "high"],
                         value=DEFAULTS["noise"], key="noise")
        st.number_input("Seed", 1, 99999, DEFAULTS["seed"], key="seed",
                        help="Same seed => identical panels (deterministic).")
        ic = st.columns(3)
        ic[0].button("➕ Scratch", on_click=cb_inject, args=("scratch",),
                     use_container_width=True)
        ic[1].button("➕ Bubble", on_click=cb_inject, args=("bubble",),
                     use_container_width=True)
        ic[2].button("➕ Chip", on_click=cb_inject, args=("chip",),
                     use_container_width=True)
        st.button("🌩 Reflection storm (edge case)", on_click=cb_inject,
                  args=("reflection",), use_container_width=True)
        st.button("♻ Reset simulation", on_click=cb_reset, use_container_width=True)

        with st.expander("🎛 Detection parameters"):
            st.selectbox("Preset", list(PRESETS), key="preset", on_change=cb_preset)
            st.slider("Defect contrast threshold", 25, 90, DEFAULTS["thr"], key="thr",
                      help="Minimum normalized darkfield response for scratch/bubble rules.")
            st.slider("Min scratch length (px)", 10, 80, DEFAULTS["minlen"], key="minlen")
            st.slider("Scratch aspect ratio", 2.0, 6.0, DEFAULTS["aspect"], 0.1, key="aspect")
            st.slider("Dust contrast cutoff", 20, 60, DEFAULTS["dustc"], key="dustc",
                      help="Below this contrast, objects are cosmetic dust, not defects.")
            st.slider("Abstain / needs-review confidence", 0.30, 0.90,
                      DEFAULTS["review"], 0.05, key="review")
            st.slider("Normalization sigma (px)", 10.0, 40.0, DEFAULTS["sigma"], 1.0,
                      key="sigma", help="High-pass scale that suppresses broad reflections.")
            st.caption("Parameters apply to new panels; use 'Re-run batch' to apply to all.")

        with st.expander("📏 Calibration (optional)"):
            st.checkbox("Enable reference calibration", value=DEFAULTS["cal_on"],
                        key="cal_on")
            st.number_input("mm per pixel", 0.01, 2.0, DEFAULTS["mmpp"], 0.01,
                            format="%.3f", key="mmpp")
            st.slider("Calibration uncertainty (%)", 1, 10, DEFAULTS["cal_unc"],
                      key="cal_unc")
            st.caption("Without calibration, metric values are refused and all "
                       "measurements stay in pixels. Uploads are always pixels.")

        with st.expander("🛡 Safety — always on", expanded=True):
            st.markdown("**Visual screening only. No strength guarantees.**")
            for w in WILL_NOT[:3]:
                st.markdown(f"- {w}")

    # ---------------- Header ----------------
    checks = st.session_state.get("checks", [])
    n_ok = sum(1 for c in checks if c["pass"])
    live = st.session_state.get("live", True)
    st.markdown(
        f"# 🔍 GlassClarity AI "
        f'<span class="badge" style="background:{"#009E73" if live else "#999999"}">'
        f'{"LIVE" if live else "PAUSED"}</span>'
        f'<span class="badge" style="background:{"#009E73" if n_ok == len(checks) else "#D55E00"}">'
        f'self-checks {n_ok}/{len(checks)}</span>'
        f'<span class="badge" style="background:#0072B2">SIMULATED DATA</span>',
        unsafe_allow_html=True)
    st.caption(f"Pipeline {PIPELINE_VERSION} · CPU-only · offline · "
               "visual screening only — no strength guarantees.")
    if st.session_state.get("flash"):
        st.success(st.session_state.pop("flash"))

    tabs = st.tabs(["🏭 Live Line", "🔬 Inspector", "📏 Measurements",
                    "📊 Batch Analytics", "📄 Reports & Audit", "🛡 Safety & About"])

    with tabs[0]:
        frag = getattr(st, "fragment", None)
        if frag is not None:
            live_view = frag(run_every=(st.session_state.get("speed", 1.5)
                                        if live else None))(_render_live)
        else:
            live_view = _render_live
            if live:
                st.info("Auto-refresh needs a recent Streamlit; use 'Step +1' meanwhile.")
        live_view()
        with st.expander("📤 Inspect your own image (single-light, ESTIMATED)"):
            up = st.file_uploader("PNG / JPG, max 8 MB, resized to 900 px",
                                  type=["png", "jpg", "jpeg"], key="uploader")
            if up is not None:
                key = f"{up.name}:{up.size}"
                if up.size > DEFAULTS and False:  # unreachable guard placeholder-free
                    pass
                cfg = current_cfg()
                if up.size > cfg.max_upload_mb * 1024 * 1024:
                    st.error(f"File too large (> {cfg.max_upload_mb} MB). Refused.")
                elif st.session_state.get("last_upload") != key:
                    try:
                        img = Image.open(io.BytesIO(up.getvalue())).convert("RGB")
                        arr = np.array(img)
                        gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
                        scale = cfg.resize_cap / max(gray.shape)
                        if scale < 1:
                            gray = cv2.resize(gray, None, fx=scale, fy=scale,
                                              interpolation=cv2.INTER_AREA)
                        res = analyze_upload(gray, cfg, up.name)
                        entry = {"id": f"U-{up.name}", "ts": _utcnow(),
                                 "label": "ESTIMATED", **res}
                        st.session_state.history.append(entry)
                        st.session_state.last_upload = key
                        audit_append("upload_analyzed", {"name": up.name,
                                                         "status": entry["status"]})
                    except Exception as exc:
                        st.error(f"Could not process this file safely: {type(exc).__name__}. "
                                 "No content was executed; try a standard PNG/JPG.")
                st.success("Upload analyzed — open the Inspector tab and select the "
                           "'U-' panel. Single-light: confidence capped at 0.75, units px.")

    with tabs[1]:
        page_inspector()
    with tabs[2]:
        page_measurements()
    with tabs[3]:
        page_batch()
    with tabs[4]:
        page_reports()
    with tabs[5]:
        page_safety()

    st.divider()
    st.caption(DISCLAIMER)


if __name__ == "__main__":
    main()
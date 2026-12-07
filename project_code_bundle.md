# === FILE: app.py ===
import ast
import html
import json
import os
import re
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from predictor_engine import JobFamilyPredictor
from llm_advisor import generate_career_advice, resolve_api_key, test_api_key

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PKL_FILE = os.path.join(BASE_DIR, "job_family_classifier_g3a.pkl")
CATALOG_FILE = os.path.join(BASE_DIR, "step8_ui_catalog.json")
WEIGHTS_FILE = os.path.join(BASE_DIR, "step6_top_feature_weights.csv")
TOP_CERT_WEIGHTS_FILE = os.path.join(BASE_DIR, "step6_top_cert_weights.csv")
SALARY_STATS_FILE = os.path.join(BASE_DIR, "step8_salary_stats.csv")
RIDGE_PREMIUM_FILE = os.path.join(BASE_DIR, "step8_ridge_salary_premium.csv")
RIDGE_METRICS_FILE = os.path.join(BASE_DIR, "step8_ridge_salary_metrics.json")
CONFUSION_MATRIX_FILE = os.path.join(BASE_DIR, "step7_confusion_matrix.csv")
ENRICHED_FILE = os.path.join(BASE_DIR, "step3_enriched_it_jobs.csv")
SPLIT_MAP_FILE = os.path.join(BASE_DIR, "step4_split_map.csv")
TAB1_SCRIPT_FILE = os.path.join(BASE_DIR, "tab4_kdd_mlops_script_V3.md")
ML_MAP_RAW_FILE = os.path.join(BASE_DIR, "step6_ml_algorithm_map_raw.png")
ML_MAP_ANNOTATED_FILE = os.path.join(BASE_DIR, "step6_ml_algorithm_map_annotated.png")

GEMINI_MODEL_OPTIONS = [
    "gemini-4-hydrogen",
    "gemini-3.8-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.6-flash",
]

st.set_page_config(
    page_title="IT 職務家族適配度預測與 AI 職涯建議系統",
    page_icon="🧭",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    html, body, [class*="css"] {
        font-family: "Microsoft JhengHei", "PingFang TC", "Noto Sans TC", "Segoe UI", sans-serif;
    }
    .section-title {
        font-size: 1.42rem;
        font-weight: 700;
        letter-spacing: 0.01em;
        margin-top: 0.35rem;
        margin-bottom: 0.65rem;
        line-height: 1.35;
    }
    .block-title {
        font-size: 1.08rem;
        font-weight: 600;
        margin-top: 0.25rem;
        margin-bottom: 0.45rem;
        line-height: 1.35;
    }
    .chapter-hero-banner {
        padding: 0.9rem 1.15rem;
        border-radius: 0.55rem;
        border-left: 5px solid #38BDF8;
        background: linear-gradient(135deg, rgba(56, 189, 248, 0.14), rgba(30, 41, 59, 0.35));
        margin-bottom: 0.95rem;
    }
    .chapter-hero-kicker {
        font-size: 0.82rem;
        font-weight: 700;
        color: #38BDF8;
        letter-spacing: 0.04em;
        margin-bottom: 0.2rem;
    }
    .chapter-hero-heading {
        font-size: 1.32rem;
        font-weight: 800;
        line-height: 1.35;
    }
    .story-section-card {
        padding: 0.95rem 1.15rem;
        border-radius: 0.5rem;
        border: 1px solid rgba(148, 163, 184, 0.22);
        background: rgba(148, 163, 184, 0.05);
        margin-bottom: 0.85rem;
    }
    .story-section-card.accent-blue {
        border-left: 4px solid #38BDF8;
        background: rgba(56, 189, 248, 0.06);
    }
    .story-section-card.accent-teal {
        border-left: 4px solid #10B981;
        background: rgba(16, 185, 129, 0.06);
    }
    .story-section-card.accent-amber {
        border-left: 4px solid #F59E0B;
        background: rgba(245, 158, 11, 0.06);
    }
    .story-sub-heading {
        font-size: 1.08rem;
        font-weight: 700;
        margin-bottom: 0.5rem;
        line-height: 1.4;
    }
    /* 14 欄跨表範例表：縮減前兩欄寬度、放大實際內容欄並允許自動換行 */
    .sample-14col-table {
        width: 100%;
        border-collapse: collapse;
        table-layout: fixed;
        font-variant-numeric: tabular-nums;
    }
    .sample-14col-table thead th {
        background: rgba(148, 163, 184, 0.14);
        text-align: left;
        vertical-align: middle;
        padding: 0.58rem 0.65rem;
        font-size: 0.88rem;
        font-weight: 700;
        border-bottom: 1px solid rgba(148, 163, 184, 0.28);
    }
    .sample-14col-table tbody td {
        padding: 0.55rem 0.65rem;
        font-size: 0.91rem;
        line-height: 1.48;
        border-bottom: 1px solid rgba(148, 163, 184, 0.15);
        vertical-align: top;
        white-space: normal;
        word-break: break-word;
        overflow-wrap: anywhere;
    }
    .sample-14col-table tbody tr:last-child td {
        border-bottom: none;
    }
    .sample-14col-table tbody tr:hover {
        background: rgba(148, 163, 184, 0.06);
    }
    /* 資料收斂漏斗圖（左 Stage 節點＋箭頭、右完整詳細轉換說明） */
    .funnel-step-row {
        display: flex;
        flex-wrap: wrap;
        gap: 1.15rem;
        align-items: stretch;
        margin-bottom: 0.25rem;
    }
    .funnel-node-col {
        flex: 0 0 320px;
        max-width: 100%;
        display: flex;
        flex-direction: column;
        align-items: center;
    }
    .funnel-node-box {
        width: 100%;
        padding: 0.9rem 1.05rem;
        border-radius: 0.55rem;
        border: 1.5px solid #38BDF8;
        background: linear-gradient(160deg, rgba(15, 23, 42, 0.92), rgba(30, 58, 138, 0.35));
        text-align: center;
        box-shadow: 0 4px 12px rgba(2, 6, 23, 0.25);
    }
    .funnel-node-box.final-stage {
        border-color: #10B981;
        background: linear-gradient(160deg, rgba(6, 78, 59, 0.55), rgba(15, 23, 42, 0.92));
    }
    .funnel-stage-tag {
        font-size: 0.96rem;
        font-weight: 800;
        color: #7DD3FC;
        margin-bottom: 0.25rem;
    }
    .funnel-node-box.final-stage .funnel-stage-tag {
        color: #6EE7B7;
    }
    .funnel-stage-count {
        font-size: 1.18rem;
        font-weight: 800;
        font-variant-numeric: tabular-nums;
        margin-bottom: 0.22rem;
    }
    .funnel-stage-sub {
        font-size: 0.85rem;
        opacity: 0.88;
        line-height: 1.35;
    }
    .funnel-arrow-down {
        font-size: 1.25rem;
        font-weight: 800;
        color: #38BDF8;
        line-height: 1.15;
        padding: 0.22rem 0;
        user-select: none;
    }
    .funnel-detail-col {
        flex: 1 1 420px;
        padding: 0.85rem 1.1rem;
        border-radius: 0.5rem;
        border-left: 3px solid rgba(56, 189, 248, 0.65);
        background: rgba(148, 163, 184, 0.06);
        display: flex;
        flex-direction: column;
        justify-content: center;
    }
    .funnel-detail-col.final-detail {
        border-left-color: #10B981;
    }
    .funnel-detail-badge {
        display: inline-block;
        font-size: 0.82rem;
        font-weight: 700;
        color: #FBBF24;
        margin-bottom: 0.35rem;
    }
    .funnel-detail-col.final-detail .funnel-detail-badge {
        color: #34D399;
    }
    .funnel-detail-list {
        margin: 0;
        padding-left: 1.15rem;
        font-size: 0.93rem;
        line-height: 1.58;
    }
    .funnel-detail-list li {
        margin-bottom: 0.28rem;
    }
    /* 白板拆解風格線性方程式圖卡 */
    .eq-board-card {
        padding: 1.1rem 1.25rem;
        border-radius: 0.6rem;
        border: 1px solid rgba(56, 189, 248, 0.38);
        background: rgba(15, 23, 42, 0.55);
        margin-top: 0.55rem;
        margin-bottom: 0.75rem;
    }
    .eq-legend-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.65rem;
        margin-bottom: 0.85rem;
        font-size: 0.85rem;
    }
    .eq-pill {
        padding: 0.25rem 0.65rem;
        border-radius: 0.35rem;
        font-weight: 700;
    }
    .eq-pill-y { background: rgba(244, 63, 94, 0.18); border: 1px solid rgba(244, 63, 94, 0.5); color: #FDA4AF; }
    .eq-pill-f { background: rgba(168, 85, 247, 0.18); border: 1px solid rgba(168, 85, 247, 0.5); color: #D8B4FE; }
    .eq-pill-w { background: rgba(245, 158, 11, 0.18); border: 1px solid rgba(245, 158, 11, 0.5); color: #FCD34D; }
    .eq-pill-x { background: rgba(56, 189, 248, 0.18); border: 1px solid rgba(56, 189, 248, 0.5); color: #7DD3FC; }
    .eq-pill-b { background: rgba(16, 185, 129, 0.18); border: 1px solid rgba(16, 185, 129, 0.5); color: #6EE7B7; }
    .eq-formula-header {
        font-size: 1.02rem;
        font-weight: 700;
        padding: 0.55rem 0.8rem;
        border-radius: 0.4rem;
        background: rgba(148, 163, 184, 0.1);
        margin-bottom: 0.75rem;
        line-height: 1.5;
    }
    .eq-terms-flow {
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
        align-items: center;
    }
    .eq-term-chip {
        display: inline-flex;
        align-items: center;
        gap: 0.3rem;
        padding: 0.35rem 0.6rem;
        border-radius: 0.4rem;
        background: rgba(30, 41, 59, 0.85);
        border: 1px solid rgba(148, 163, 184, 0.28);
        font-size: 0.9rem;
        font-variant-numeric: tabular-nums;
    }
    .eq-w-val {
        font-weight: 800;
        color: #FCD34D;
    }
    .eq-x-name {
        font-weight: 600;
        color: #7DD3FC;
    }
    .eq-plus {
        font-weight: 800;
        opacity: 0.75;
        font-size: 0.95rem;
    }
    .cert-header-box {
        background: rgba(59, 130, 246, 0.14);
        border-left: 4px solid #3B82F6;
        padding: 0.45rem 0.75rem;
        border-radius: 0.35rem;
        margin-bottom: 0.4rem;
        font-weight: 600;
        font-size: 0.96rem;
    }
    .std-header-box {
        background: rgba(245, 158, 11, 0.14);
        border-left: 4px solid #F59E0B;
        padding: 0.45rem 0.75rem;
        border-radius: 0.35rem;
        margin-bottom: 0.4rem;
        font-weight: 600;
        font-size: 0.96rem;
    }
    .skill-header-box {
        background: rgba(16, 185, 129, 0.12);
        border-left: 4px solid #10B981;
        padding: 0.45rem 0.75rem;
        border-radius: 0.35rem;
        margin-bottom: 0.4rem;
        font-weight: 600;
        font-size: 0.96rem;
    }
    .top-family-card {
        padding: 1.05rem 1.2rem;
        border-radius: 0.55rem;
        border: 1px solid rgba(56, 189, 248, 0.45);
        background: rgba(56, 189, 248, 0.08);
        margin-bottom: 0.85rem;
    }
    .top-family-label {
        font-size: 0.85rem;
        opacity: 0.85;
        margin-bottom: 0.25rem;
    }
    .top-family-value {
        font-size: 1.26rem;
        font-weight: 700;
        line-height: 1.35;
    }
    .top-family-prob {
        font-size: 0.96rem;
        font-weight: 600;
        margin-top: 0.3rem;
        font-variant-numeric: tabular-nums;
    }
    .boundary-banner {
        padding: 0.75rem 1rem;
        border-radius: 0.45rem;
        border-left: 4px solid #64748B;
        background: rgba(148, 163, 184, 0.08);
        font-size: 0.92rem;
        line-height: 1.55;
        margin-bottom: 0.85rem;
    }
    .prob-bar-row {
        margin-bottom: 0.72rem;
    }
    .prob-bar-row:last-child {
        margin-bottom: 0.15rem;
    }
    .prob-bar-meta {
        display: flex;
        justify-content: space-between;
        font-size: 0.92rem;
        margin-bottom: 0.25rem;
        font-variant-numeric: tabular-nums;
    }
    .prob-bar-track {
        width: 100%;
        height: 0.62rem;
        border-radius: 999px;
        background: rgba(148, 163, 184, 0.18);
        overflow: hidden;
    }
    .prob-bar-fill {
        height: 100%;
        border-radius: 999px;
        background: #38BDF8;
    }
    .advice-card-body h3,
    .advice-card-body h4 {
        font-size: 1.22rem !important;
        font-weight: 700 !important;
        margin-top: 1.0rem !important;
        margin-bottom: 0.55rem !important;
        line-height: 1.4 !important;
        color: #E2E8F0 !important;
    }
    .advice-card-body h3:first-child,
    .advice-card-body h4:first-child {
        margin-top: 0.1rem !important;
    }
    .advice-card-body p,
    .advice-card-body li {
        font-size: 0.96rem !important;
        line-height: 1.65 !important;
    }
    .advice-card-body ul {
        margin-top: 0.2rem !important;
        margin-bottom: 0.85rem !important;
    }
    .advice-card-body li {
        margin-bottom: 0.35rem !important;
    }
    .custom-table-wrap {
        width: 100%;
        border: 1px solid rgba(148, 163, 184, 0.28);
        border-radius: 0.5rem;
        overflow: hidden;
        margin-top: 0.35rem;
        margin-bottom: 0.5rem;
    }
    .custom-data-table {
        width: 100%;
        border-collapse: collapse;
        table-layout: fixed;
        font-variant-numeric: tabular-nums;
    }
    .custom-data-table thead th {
        background: rgba(148, 163, 184, 0.14);
        text-align: center;
        vertical-align: middle;
        padding: 0.62rem 0.35rem;
        font-size: 0.88rem;
        font-weight: 700;
        line-height: 1.3;
        border-bottom: 1px solid rgba(148, 163, 184, 0.28);
        word-break: keep-all;
    }
    .custom-data-table thead th .th-en {
        display: block;
        font-size: 0.78rem;
        font-weight: 500;
        opacity: 0.85;
        margin-top: 0.12rem;
    }
    .custom-data-table tbody td {
        padding: 0.58rem 0.45rem;
        font-size: 0.92rem;
        line-height: 1.35;
        border-bottom: 1px solid rgba(148, 163, 184, 0.15);
        vertical-align: middle;
    }
    .custom-data-table tbody tr:last-child td {
        border-bottom: none;
    }
    .custom-data-table tbody tr:hover {
        background: rgba(148, 163, 184, 0.06);
    }
    .td-left {
        text-align: left;
        padding-left: 0.75rem !important;
    }
    .td-center {
        text-align: center;
    }
    .td-right {
        text-align: right;
        padding-right: 0.75rem !important;
    }
    .weight-table thead th {
        padding: 0.7rem 0.5rem;
        font-size: 0.94rem;
    }
    .weight-table tbody td {
        padding: 0.68rem 0.6rem;
        font-size: 0.98rem;
    }
    .sample-hero-box {
        height: 100%;
        min-height: 292px;
        border-radius: 0.6rem;
        border: 1px solid rgba(99, 102, 241, 0.45);
        background: linear-gradient(145deg, rgba(99, 102, 241, 0.16), rgba(59, 130, 246, 0.08));
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        text-align: center;
        padding: 1.4rem 1.1rem;
    }
    .sample-hero-title {
        font-size: 1.05rem;
        font-weight: 600;
        opacity: 0.9;
        margin-bottom: 0.45rem;
    }
    .sample-hero-value {
        font-size: 3.1rem;
        font-weight: 800;
        line-height: 1.1;
        letter-spacing: -0.02em;
        font-variant-numeric: tabular-nums;
        margin-bottom: 0.65rem;
    }
    .sample-hero-badge {
        display: inline-block;
        padding: 0.28rem 0.75rem;
        border-radius: 999px;
        font-size: 0.84rem;
        font-weight: 600;
        background: rgba(99, 102, 241, 0.22);
        border: 1px solid rgba(129, 140, 248, 0.4);
    }
    .salary-pill-list {
        display: flex;
        flex-direction: column;
        gap: 0.52rem;
    }
    .salary-pill-card {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 0.68rem 1.05rem;
        border-radius: 0.5rem;
        border: 1px solid rgba(16, 185, 129, 0.38);
        background: linear-gradient(145deg, rgba(16, 185, 129, 0.13), rgba(20, 184, 166, 0.06));
        font-variant-numeric: tabular-nums;
    }
    .salary-pill-label {
        font-size: 0.96rem;
        font-weight: 600;
    }
    .salary-pill-en {
        font-size: 0.82rem;
        opacity: 0.82;
        margin-left: 0.35rem;
        font-weight: 400;
    }
    .salary-pill-val {
        font-size: 1.16rem;
        font-weight: 700;
    }
    div[data-testid="InputInstructions"] {
        display: none !important;
    }
    input[type="password"]::-ms-reveal,
    input[type="password"]::-ms-clear {
        display: none !important;
    }
    div[data-testid="stMarkdownContainer"] table {
        display: block;
        width: 100%;
        overflow-x: auto;
        border-collapse: collapse;
    }
    div[data-testid="stMarkdownContainer"] th,
    div[data-testid="stMarkdownContainer"] td {
        white-space: nowrap;
        padding: 8px 12px;
    }
    div[data-testid="stMarkdownContainer"] td:last-child {
        white-space: normal;
        min-width: 240px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _strip_cert_std_prefix(col_name: str) -> str:
    s = str(col_name)
    if s.startswith("cert_"):
        return s[len("cert_"):]
    if s.startswith("std_"):
        return s[len("std_"):]
    return s


def _clean_mode_label(raw_label: str) -> str:
    txt = str(raw_label)
    if "gemini" in txt.lower() or "雲端" in txt:
        return "引用 Gemini API 雲端模式"
    return "離線結構化模板模式"


def _format_advice_content(raw_content: str, is_cloud_mode: bool) -> str:
    text = str(raw_content).strip()
    target_heading = (
        "適配度解析（引用 Gemini API 雲端模式）"
        if is_cloud_mode
        else "適配度解析（離線結構化模板模式）"
    )
    text = re.sub(
        r"^(?:#*\s*|\d+\.\s*)?\*{0,2}適配度解析(?:（[^）]*）)?\*{0,2}\s*[：:]\s*",
        f"### {target_heading}\n\n",
        text,
        count=1,
        flags=re.MULTILINE,
    )
    text = re.sub(
        r"^(?:#*\s*|\d+\.\s*)?\*{0,2}適配度解析(?:（[^）]*）)?\*{0,2}\s*$",
        f"### {target_heading}",
        text,
        count=1,
        flags=re.MULTILINE,
    )
    if f"### {target_heading}" not in text:
        text = f"### {target_heading}\n\n{text}"

    text = re.sub(
        r"^(?:#*\s*|\d+\.\s*)?\*{0,2}補強與行動建議\*{0,2}\s*[：:]\s*",
        "### 補強與行動建議\n\n",
        text,
        count=1,
        flags=re.MULTILINE,
    )
    text = re.sub(
        r"^(?:#*\s*|\d+\.\s*)?\*{0,2}補強與行動建議\*{0,2}\s*$",
        "### 補強與行動建議",
        text,
        count=1,
        flags=re.MULTILINE,
    )

    text = text.replace("目標職缺 JD 調整", "目標職缺說明書（Job Description）")
    text = re.sub(r"目標職缺\s*JD", "目標職缺說明書（Job Description）", text)
    return text


def _fmt_usd_cell(val) -> str:
    if val is None or pd.isna(val):
        return "—"
    return f"${float(val):,.0f}"


def _render_glossary_expander(items: list[tuple[str, str]], key_suffix: str, unique_id: int = 1) -> None:
    """預設收合的備註區塊；以零寬度空白區分不同章節元件，避免跨章節沿用展開狀態。"""
    if not items:
        return
    invisible_salt = "\u200b" * max(1, int(unique_id))
    with st.expander(f"📘 備註（點擊展開）{invisible_salt}", expanded=False):
        lines = [f"- **{term}：** {desc}" for term, desc in items]
        st.markdown("\n".join(lines))


def _render_story_body_with_cards(body_md: str) -> None:
    """將章節內文依 '### ' 子區塊自動切分為語意色塊卡片，強化層次並避免與外層編號重複。"""
    if not body_md.strip():
        return
    blocks = re.split(r"(?=^###\s+)", body_md.strip(), flags=re.MULTILINE)
    accent_cycle = ["accent-blue", "accent-teal", "accent-amber"]
    sec_idx = 0
    for blk in blocks:
        chunk = blk.strip()
        if not chunk:
            continue
        lines = chunk.splitlines()
        if lines[0].startswith("### "):
            raw_sub = lines[0].replace("### ", "").strip()
            zh_nums = ["壹、", "貳、", "參、", "肆、", "伍、", "陸、"]
            prefix = zh_nums[sec_idx] if sec_idx < len(zh_nums) else ""
            cleaned_sub = re.sub(r"^\d+[\.、]\s*", "", raw_sub)
            heading_txt = (
                f"{prefix}{cleaned_sub}"
                if prefix and not cleaned_sub.startswith(("壹", "貳", "參", "肆", "伍"))
                else cleaned_sub
            )
            inner_md = "\n".join(lines[1:]).strip()
            accent_cls = accent_cycle[sec_idx % len(accent_cycle)]
            sec_idx += 1

            st.markdown(
                f'<div class="story-section-card {accent_cls}"><div class="story-sub-heading">{html.escape(heading_txt)}</div>',
                unsafe_allow_html=True,
            )
            if inner_md:
                st.markdown(inner_md)
            st.markdown("</div>", unsafe_allow_html=True)
        else:
            st.markdown(chunk)


def _render_sample_14cols_table(rows: list[dict]) -> None:
    """縮減前兩欄寬度、放大實際內容欄並允許自動換行。"""
    body_html = []
    for r in rows:
        tbl_name = html.escape(str(r.get("所屬資料表", "")))
        col_name = html.escape(str(r.get("欄位名稱", "")))
        val_txt = html.escape(str(r.get("該筆實際內容", "")))
        body_html.append(
            f"<tr>"
            f"<td>{tbl_name}</td>"
            f"<td><code>{col_name}</code></td>"
            f"<td>{val_txt}</td>"
            f"</tr>"
        )
    table_html = (
        '<div class="custom-table-wrap">'
        '<table class="sample-14col-table">'
        '<colgroup><col style="width:19%;"><col style="width:21%;"><col style="width:60%;"></colgroup>'
        "<thead><tr><th>所屬資料表</th><th>欄位名稱</th><th>該筆實際內容</th></tr></thead>"
        f"<tbody>{''.join(body_html)}</tbody>"
        "</table></div>"
    )
    st.markdown(table_html, unsafe_allow_html=True)


def load_real_joined_sample_14cols() -> dict:
    """固定靜態代表筆範例（主表 14 欄 ＋ 技能表 ＋ 摘要表），零大檔掃描等待、毫秒級瞬開。"""
    sample_link = "https://www.linkedin.com/jobs/view/senior-cloud-security-engineer-at-example-3801249512"
    sample_rows = [
        {"所屬資料表": "linkedin_job_postings.csv (主表)", "欄位名稱": "job_link (PK)", "該筆實際內容": sample_link},
        {"所屬資料表": "linkedin_job_postings.csv (主表)", "欄位名稱": "last_processed_time", "該筆實際內容": "2024-01-19 09:45:12.000000+00"},
        {"所屬資料表": "linkedin_job_postings.csv (主表)", "欄位名稱": "got_summary", "該筆實際內容": "t"},
        {"所屬資料表": "linkedin_job_postings.csv (主表)", "欄位名稱": "got_ner", "該筆實際內容": "t"},
        {"所屬資料表": "linkedin_job_postings.csv (主表)", "欄位名稱": "is_being_worked", "該筆實際內容": "f"},
        {"所屬資料表": "linkedin_job_postings.csv (主表)", "欄位名稱": "job_title", "該筆實際內容": "Senior Cloud Security Engineer"},
        {"所屬資料表": "linkedin_job_postings.csv (主表)", "欄位名稱": "company", "該筆實際內容": "CloudScale Technologies"},
        {"所屬資料表": "linkedin_job_postings.csv (主表)", "欄位名稱": "job_location", "該筆實際內容": "Seattle, WA"},
        {"所屬資料表": "linkedin_job_postings.csv (主表)", "欄位名稱": "first_seen", "該筆實際內容": "2024-01-14"},
        {"所屬資料表": "linkedin_job_postings.csv (主表)", "欄位名稱": "search_city", "該筆實際內容": "Seattle"},
        {"所屬資料表": "linkedin_job_postings.csv (主表)", "欄位名稱": "search_country", "該筆實際內容": "United States"},
        {"所屬資料表": "linkedin_job_postings.csv (主表)", "欄位名稱": "search_position", "該筆實際內容": "Security Engineer"},
        {"所屬資料表": "linkedin_job_postings.csv (主表)", "欄位名稱": "job_level", "該筆實際內容": "Mid-Senior level"},
        {"所屬資料表": "linkedin_job_postings.csv (主表)", "欄位名稱": "job_type", "該筆實際內容": "Onsite"},
        {"所屬資料表": "job_skills.csv (技能表)", "欄位名稱": "job_skills", "該筆實際內容": "['AWS', 'CISSP', 'ISO 27001', 'Kubernetes', 'Terraform', 'Python', 'Cloud Security']"},
        {"所屬資料表": "job_summary.csv (摘要表)", "欄位名稱": "job_summary（原始全長 3,410 字元）", "該筆實際內容": "【節錄前 220 字】We are seeking a Senior Cloud Security Engineer to design zero-trust architectures across multi-account AWS environments, lead ISO 27001 compliance audits, and automate threat detection using Python and Terraform..."},
    ]
    return {
        "source": "離線抽樣定案之三表跨鍵關聯結構對照範例（主表 14 欄 ＋ 技能表 ＋ 摘要表）",
        "job_link": sample_link,
        "postings_col_count": 14,
        "rows": sample_rows,
    }


def _render_visual_convergence_funnel() -> None:
    """延伸範例樣式：左側 Stage 節點＋箭頭，右側完整詳細轉換說明（全數換算為佔全母體 %）。"""
    stages = [
        {
            "tag": "Stage 1：原始全量母體",
            "count": "1,348,454 筆（佔全母體 100.00%）",
            "sub": "來源：linkedin_job_postings.csv",
            "badge": "起點全貌與跨表主鍵建立",
            "is_final": False,
            "details": [
                "<strong>資料來源與關聯主鍵：</strong>讀取原始公開資料集主表全量職缺，確立以 <code>job_link</code> 作為貫穿主表（14 欄）、技能表與長文本摘要表的唯一關聯主鍵（PK）。",
                "<strong>跨產業異質性盤點：</strong>原始全母體涵蓋多國與多產業職缺（依 <code>job_title</code> 關鍵字粗估，資訊科技與數據僅約 3.49%，其餘包含醫療照護 19.83%、一般行政營運 19.49% 與其他職類 30.83%）。",
                "<strong>大檔記憶體治理：</strong>因應三表合計逾 2 GB 且長文本摘要達 129.7 萬筆，導入 <code>chunksize=100,000</code> 分塊串流機制避免記憶體溢位（OOM）。",
            ],
        },
        {
            "tag": "Stage 2：有效技能交集",
            "count": "1,294,296 筆（佔全母體 95.98%）",
            "sub": "與 job_skills.csv 執行 Inner Join",
            "badge": "剔除 54,158 筆（佔全母體 4.02%）無技能標籤職缺",
            "is_final": False,
            "details": [
                "<strong>排除原因：</strong>剔除無法與 <code>job_skills.csv</code> 完成關聯，或技能欄位為空值／無效字串的 54,158 筆職缺。",
                "<strong>特徵工程意義：</strong>本專題以「專業證照／管理框架」與「實務技能」作為核心預測輸入，若職缺缺少技能標籤將無法建構有效的 TF-IDF 向量表徵，必須於早期階段濾除。",
            ],
        },
        {
            "tag": "Stage 3：精準 IT 靶區篩選",
            "count": "79,706 筆（佔全母體 5.91%）",
            "sub": "IT 白名單篩選 ＋ 排除非資訊雜訊",
            "badge": "剔除 1,214,590 筆（佔全母體 90.07%）非 IT 與泛稱雜訊",
            "is_final": False,
            "details": [
                "<strong>精準靶區界定：</strong>透過 IT 領域白名單比對職稱與搜尋職位，同時排除傳統土木／機械工程、實體保全（Physical Security）及特定非 IT 招募／顧問機構。",
                "<strong>彌補粗估漏網之魚：</strong>相較於早期單純以 <code>job_title</code> 關鍵字粗估（3.49%），此階段精準撈回 IT 專案經理、系統分析師、雲端架構與資訊安全等跨界職務。",
            ],
        },
        {
            "tag": "Stage 4：純 6 大類收斂",
            "count": "79,467 筆（佔全母體 5.89%）",
            "sub": "規則順序調整：InfoSec 優先於 PM",
            "badge": "剔除 239 筆（佔全母體 0.02%）未分類緩衝池樣本",
            "is_final": False,
            "details": [
                "<strong>標籤邊界釐清：</strong>調整規則判定優先順序（使資安與合規 <code>InfoSec</code> 優先於專案管理 <code>PM</code>），解決「資安專案經理」等複合職稱的歸類衝突。",
                "<strong>收斂純淨六大類：</strong>剔除無法明確歸入六大 IT 職務家族、落入 <code>7_Other_IT</code> 緩衝池的 239 筆樣本，確保監督式分類目標變數邊界清晰。",
            ],
        },
        {
            "tag": "Stage 5：最終建模封板母體 (v4)",
            "count": "72,700 筆（佔全母體 5.39%）",
            "sub": "同步剔除近零變異欄位 job_type (Onsite 99.79%)",
            "badge": "剔除 6,767 筆（佔全母體 0.50%）跨欄位技能雜訊，正式封板",
            "is_final": True,
            "details": [
                "<strong>V4 跨欄位技能淨化：</strong>進一步比對技能內容，剔除表面掛名「Project Manager」或「Analyst」、實則要求營建施工、臨床醫療或傳統製造技能的 6,767 筆隱藏雜訊。",
                "<strong>近零變異特徵清理：</strong>檢出 <code>job_type</code> 欄位高達 99.79% 皆為 <code>Onsite</code>，缺乏判別資訊量故予以剔除。",
                "<strong>防洩漏切分基準確立：</strong>最終 72,700 筆封板母體依 80/20 分層切分為訓練集（58,160 筆）與封存測試集（14,540 筆），並從中萃取出美國有效年薪子集（7,635 筆）供薪資洞察分析。",
            ],
        },
    ]

    for idx, stg in enumerate(stages):
        node_cls = "funnel-node-box final-stage" if stg["is_final"] else "funnel-node-box"
        detail_cls = "funnel-detail-col final-detail" if stg["is_final"] else "funnel-detail-col"
        arrow_html = '<div class="funnel-arrow-down">⬇</div>' if idx < len(stages) - 1 else ""
        li_html = "".join(f"<li>{item}</li>" for item in stg["details"])

        row_html = (
            f'<div class="funnel-step-row">'
            f'<div class="funnel-node-col">'
            f'<div class="{node_cls}">'
            f'<div class="funnel-stage-tag">{html.escape(stg["tag"])}</div>'
            f'<div class="funnel-stage-count">{html.escape(stg["count"])}</div>'
            f'<div class="funnel-stage-sub">{html.escape(stg["sub"])}</div>'
            f'</div>{arrow_html}</div>'
            f'<div class="{detail_cls}">'
            f'<div class="funnel-detail-badge">▸ {html.escape(stg["badge"])}</div>'
            f'<ul class="funnel-detail-list">{li_html}</ul>'
            f'</div></div>'
        )
        st.markdown(row_html, unsafe_allow_html=True)


def _render_whiteboard_equation_card(sub_w: pd.DataFrame, fam_name: str) -> None:
    """精進版白板拆解圖：固定每列最多 4 項、無行尾懸空加號、標註 #1-#10 與精準 TF-IDF 語意。"""
    if sub_w.empty:
        return
    top10 = sub_w.head(10).reset_index(drop=True).copy()

    chip_items = []
    for idx, r in top10.iterrows():
        rk_val = int(r["rank"]) if "rank" in r and pd.notna(r["rank"]) else (idx + 1)
        ft_full = html.escape(str(r["feature"]))
        wt_val = float(r["weight"])
        sign_str = "+" if wt_val >= 0 else "-"
        chip_items.append(
            f'<div class="eq-term-chip">'
            f'<span style="opacity:0.75;font-weight:700;">#{rk_val}</span>'
            f'<span class="eq-plus">{sign_str}</span>'
            f'<span class="eq-w-val">{abs(wt_val):.4f}</span>'
            f'<span>×</span>'
            f'<span class="eq-x-name">[{ft_full}]</span>'
            f'</div>'
        )

    chip_items.append(
        '<div class="eq-term-chip" style="border-color:rgba(16,185,129,0.55);background:rgba(6,78,59,0.28);">'
        '<span style="color:#6EE7B7;font-weight:700;">+ 其餘特徵項 ± b（截距）</span>'
        '</div>'
    )

    rows_html = []
    per_row = 4
    for start in range(0, len(chip_items), per_row):
        row_chunk = "".join(chip_items[start : start + per_row])
        rows_html.append(f'<div class="eq-terms-flow" style="margin-bottom:0.45rem;">{row_chunk}</div>')

    board_html = f"""
    <div class="eq-board-card">
        <div class="eq-formula-header">
            <span style="color:#FDA4AF;">Y (適配決策分數)</span> =
            <span style="color:#D8B4FE;">f(x)</span> =
            <span style="color:#FCD34D;">W₁</span><span style="color:#7DD3FC;">X₁</span> +
            <span style="color:#FCD34D;">W₂</span><span style="color:#7DD3FC;">X₂</span> + … +
            <span style="color:#FCD34D;">W₁₀</span><span style="color:#7DD3FC;">X₁₀</span>
            <span style="color:#6EE7B7;">+ 其餘特徵項 ± b</span>
        </div>
        <div class="eq-legend-row">
            <span class="eq-pill eq-pill-y">目標 Y：{html.escape(fam_name)} 決策分數 z</span>
            <span class="eq-pill eq-pill-f">演算法 f(x)：LinearSVC (C=0.3) + Calibrated</span>
            <span class="eq-pill eq-pill-w">權重 W₁…W₁₀：正向推力係數</span>
            <span class="eq-pill eq-pill-x">特徵 X₁…X₁₀：完整特徵名稱</span>
            <span class="eq-pill eq-pill-b">截距與其餘 1,585 維特徵 (± b)</span>
        </div>
        {''.join(rows_html)}
    </div>
    """
    st.markdown(board_html, unsafe_allow_html=True)
    st.caption(
        "說明：上式展開該職務家族正向權重前 10 名之完整特徵（#1～#10）與線性係數（W）。"
        "二元認證／框架特徵（cert_*、std_*）具備時 Xᵢ = 1（否則為 0）；"
        "實務技能特徵（skill:*）則以訓練集（min_df=100）之 TF-IDF 權重作為 Xᵢ，加總截距項 b 後經 Calibrated 校準輸出 6 大職務家族適配機率。"
    )


def _render_6group_salary_table(df_sub: pd.DataFrame) -> None:
    headers = [
        ("職務家族", "(job_family)", "23%"),
        ("分層群組", "(group)", "17%"),
        ("樣本數", "(count)", "9%"),
        ("最低年薪", "(min_usd)", "10%"),
        ("第一分位數年薪", "(Q1_usd)", "10.5%"),
        ("中位數年薪", "(median_usd)", "10%"),
        ("第三分位數年薪", "(Q3_usd)", "10.5%"),
        ("最高年薪", "(max_usd)", "10%"),
    ]
    colgroup_html = "".join(f'<col style="width:{w};">' for _, _, w in headers)
    thead_html = "".join(
        f'<th>{zh}<span class="th-en">{en}</span></th>' for zh, en, _ in headers
    )

    body_rows = []
    for _, r in df_sub.iterrows():
        jf = html.escape(str(r["職務家族(job_family)"]))
        gp = html.escape(str(r["分層群組(group)"]))
        cnt = f"{int(r['樣本數(count)']):,}"
        v_min = _fmt_usd_cell(r["最低年薪(min_usd)"])
        v_q1 = _fmt_usd_cell(r["第一分位數年薪(Q1_usd)"])
        v_med = _fmt_usd_cell(r["中位數年薪(median_usd)"])
        v_q3 = _fmt_usd_cell(r["第三分位數年薪(Q3_usd)"])
        v_max = _fmt_usd_cell(r["最高年薪(max_usd)"])
        body_rows.append(
            f"<tr>"
            f'<td class="td-left">{jf}</td>'
            f'<td class="td-center">{gp}</td>'
            f'<td class="td-right">{cnt}</td>'
            f'<td class="td-right">{v_min}</td>'
            f'<td class="td-right">{v_q1}</td>'
            f'<td class="td-right">{v_med}</td>'
            f'<td class="td-right">{v_q3}</td>'
            f'<td class="td-right">{v_max}</td>'
            f"</tr>"
        )

    table_html = (
        f'<div class="custom-table-wrap">'
        f'<table class="custom-data-table">'
        f"<colgroup>{colgroup_html}</colgroup>"
        f"<thead><tr>{thead_html}</tr></thead>"
        f"<tbody>{''.join(body_rows)}</tbody>"
        f"</table></div>"
    )
    st.markdown(table_html, unsafe_allow_html=True)


def _render_single_item_salary_split(info: dict) -> None:
    cnt = int(info.get("count", 0))
    if cnt == 0:
        badge_txt = "無有效年薪樣本 (n = 0)"
    elif cnt < 10:
        badge_txt = f"⚠️ 樣本偏少 (n = {cnt} < 10)"
    else:
        badge_txt = "樣本達參考基準 (n ≥ 10)"

    salary_items = [
        ("最低年薪", "(min_usd)", _fmt_usd_cell(info.get("min_usd")) if cnt > 0 else "—"),
        ("第一分位數年薪", "(Q1_usd)", _fmt_usd_cell(info.get("q1_usd")) if cnt > 0 else "—"),
        ("中位數年薪", "(median_usd)", _fmt_usd_cell(info.get("median_usd")) if cnt > 0 else "—"),
        ("第三分位數年薪", "(Q3_usd)", _fmt_usd_cell(info.get("q3_usd")) if cnt > 0 else "—"),
        ("最高年薪", "(max_usd)", _fmt_usd_cell(info.get("max_usd")) if cnt > 0 else "—"),
    ]

    left_col, right_col = st.columns([1.0, 1.85], gap="large")
    with left_col:
        st.markdown(
            f"""
            <div class="sample-hero-box">
                <div class="sample-hero-title">樣本數 (count)</div>
                <div class="sample-hero-value">{cnt:,}</div>
                <div class="sample-hero-badge">{badge_txt}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with right_col:
        cards_html = []
        for zh, en, val_str in salary_items:
            cards_html.append(
                f'<div class="salary-pill-card">'
                f'<div><span class="salary-pill-label">{zh}</span><span class="salary-pill-en">{en}</span></div>'
                f'<div class="salary-pill-val">{val_str}</div>'
                f"</div>"
            )
        st.markdown(
            f'<div class="salary-pill-list">{"".join(cards_html)}</div>',
            unsafe_allow_html=True,
        )


def _render_top10_ranking_section(
    sal_map: dict[str, dict],
    domain_label: str,
    key_prefix: str,
    label_formatter=None,
) -> None:
    st.markdown(f'<div class="block-title">{domain_label}｜TOP 10 薪資排行榜</div>', unsafe_allow_html=True)

    ctrl_left, ctrl_right = st.columns([2.2, 1.3], vertical_alignment="center")
    with ctrl_left:
        sort_mode = st.selectbox(
            "選擇 TOP 10 排序依據",
            options=[
                "中位數年薪最高 (median_usd ↓)",
                "最高年薪最高 (max_usd ↓)",
                "最低年薪最低 (min_usd ↑)",
                "樣本數最多 (count ↓)",
            ],
            index=0,
            key=f"{key_prefix}_top10_sort",
        )
    with ctrl_right:
        include_low_n = st.checkbox(
            "包含樣本數 < 10 項目",
            value=False,
            key=f"{key_prefix}_top10_low_n",
        )

    records = []
    for raw_key, st_dict in sal_map.items():
        cnt = int(st_dict.get("count", 0))
        if cnt <= 0:
            continue
        if not include_low_n and cnt < 10:
            continue
        disp_name = label_formatter(raw_key) if label_formatter else str(raw_key)
        records.append({
            "項目": disp_name,
            "count": cnt,
            "min_usd": st_dict.get("min_usd"),
            "q1_usd": st_dict.get("q1_usd"),
            "median_usd": st_dict.get("median_usd"),
            "q3_usd": st_dict.get("q3_usd"),
            "max_usd": st_dict.get("max_usd"),
        })

    if not records:
        st.info("在目前篩選條件下，查無符合的年薪樣本可供排序。")
        return

    df_rank = pd.DataFrame(records)
    if sort_mode.startswith("中位數年薪最高"):
        df_rank = df_rank.sort_values(by=["median_usd", "count", "項目"], ascending=[False, False, True])
    elif sort_mode.startswith("最高年薪最高"):
        df_rank = df_rank.sort_values(by=["max_usd", "count", "項目"], ascending=[False, False, True])
    elif sort_mode.startswith("最低年薪最低"):
        df_rank = df_rank.sort_values(by=["min_usd", "count", "項目"], ascending=[True, False, True])
    else:
        df_rank = df_rank.sort_values(by=["count", "median_usd", "項目"], ascending=[False, False, True])

    top10_df = df_rank.head(10).reset_index(drop=True)

    headers = [
        ("名次", "(rank)", "7%"),
        (domain_label, "(item)", "25%"),
        ("樣本數", "(count)", "10%"),
        ("最低年薪", "(min_usd)", "11.5%"),
        ("第一分位數年薪", "(Q1_usd)", "12%"),
        ("中位數年薪", "(median_usd)", "11.5%"),
        ("第三分位數年薪", "(Q3_usd)", "12%"),
        ("最高年薪", "(max_usd)", "11%"),
    ]
    colgroup_html = "".join(f'<col style="width:{w};">' for _, _, w in headers)
    thead_html = "".join(
        f'<th>{zh}<span class="th-en">{en}</span></th>' for zh, en, _ in headers
    )

    body_rows = []
    for idx, r in top10_df.iterrows():
        rk_str = f"#{idx + 1}"
        item_str = html.escape(str(r["項目"]))
        cnt_str = f"{int(r['count']):,}"
        body_rows.append(
            f"<tr>"
            f'<td class="td-center"><strong>{rk_str}</strong></td>'
            f'<td class="td-left">{item_str}</td>'
            f'<td class="td-right">{cnt_str}</td>'
            f'<td class="td-right">{_fmt_usd_cell(r["min_usd"])}</td>'
            f'<td class="td-right">{_fmt_usd_cell(r["q1_usd"])}</td>'
            f'<td class="td-right">{_fmt_usd_cell(r["median_usd"])}</td>'
            f'<td class="td-right">{_fmt_usd_cell(r["q3_usd"])}</td>'
            f'<td class="td-right">{_fmt_usd_cell(r["max_usd"])}</td>'
            f"</tr>"
        )

    table_html = (
        f'<div class="custom-table-wrap">'
        f'<table class="custom-data-table">'
        f"<colgroup>{colgroup_html}</colgroup>"
        f"<thead><tr>{thead_html}</tr></thead>"
        f"<tbody>{''.join(body_rows)}</tbody>"
        f"</table></div>"
    )
    st.markdown(table_html, unsafe_allow_html=True)

    if not include_low_n:
        st.caption("註：排行榜預設僅納入樣本數 n >= 10 之項目，避免單筆極端值誤導；若需檢視 n < 10 項目可勾選右側核取方塊。")
    else:
        st.caption("⚠️ 目前已包含樣本數 n < 10 項目，最高／最低年薪可能受極端值影響，解讀請審慎。")


def _render_weights_section(sub_w: pd.DataFrame, fam_name: str, show_equation: bool = True) -> None:
    col_tbl, col_vis = st.columns([1.25, 1.0], gap="large")

    with col_tbl:
        headers = [
            ("排名", "(rank)", "18%"),
            ("特徵", "(feature)", "56%"),
            ("權重", "(weight)", "26%"),
        ]
        colgroup_html = "".join(f'<col style="width:{w};">' for _, _, w in headers)
        thead_html = "".join(
            f'<th>{zh}<span class="th-en">{en}</span></th>' for zh, en, _ in headers
        )
        body_rows = []
        for _, r in sub_w.iterrows():
            rk = int(r["rank"])
            ft = html.escape(str(r["feature"]))
            wt = f"{float(r['weight']):.4f}"
            body_rows.append(
                f"<tr>"
                f'<td class="td-center"><strong>{rk}</strong></td>'
                f'<td class="td-left">{ft}</td>'
                f'<td class="td-center">{wt}</td>'
                f"</tr>"
            )
        table_html = (
            f'<div class="custom-table-wrap">'
            f'<table class="custom-data-table weight-table">'
            f"<colgroup>{colgroup_html}</colgroup>"
            f"<thead><tr>{thead_html}</tr></thead>"
            f"<tbody>{''.join(body_rows)}</tbody>"
            f"</table></div>"
        )
        st.markdown(table_html, unsafe_allow_html=True)

    with col_vis:
        st.markdown(
            f'<div class="block-title">權重佔比分布（Top {len(sub_w)} 權重合計 %）</div>',
            unsafe_allow_html=True,
        )
        pos_weights = sub_w["weight"].apply(lambda x: max(float(x), 0.0))
        total_w = float(pos_weights.sum())
        with st.container(border=True):
            for _, r in sub_w.iterrows():
                ft = html.escape(str(r["feature"]))
                wt = max(float(r["weight"]), 0.0)
                share_pct = (wt / total_w * 100.0) if total_w > 0 else 0.0
                st.markdown(
                    f"""
                    <div class="prob-bar-row">
                        <div class="prob-bar-meta">
                            <span>#{int(r['rank'])} {ft}</span>
                            <strong>{share_pct:.1f}%</strong>
                        </div>
                        <div class="prob-bar-track">
                            <div class="prob-bar-fill" style="width: {min(max(share_pct, 0.0), 100.0):.1f}%;"></div>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
    if show_equation:
        st.markdown('<div class="block-title" style="margin-top:0.85rem;">線性模型決策方程式結構拆解（前 10 名完整特徵展開）</div>', unsafe_allow_html=True)
        _render_whiteboard_equation_card(sub_w, fam_name)


@st.cache_resource
def load_predictor() -> JobFamilyPredictor:
    return JobFamilyPredictor(MODEL_PKL_FILE)


@st.cache_data
def load_catalog() -> dict:
    with open(CATALOG_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def load_weights() -> pd.DataFrame:
    if os.path.exists(WEIGHTS_FILE):
        return pd.read_csv(WEIGHTS_FILE)
    return pd.DataFrame()

@st.cache_data
def load_cert_weights() -> pd.DataFrame:
    if os.path.exists(TOP_CERT_WEIGHTS_FILE):
        return pd.read_csv(TOP_CERT_WEIGHTS_FILE)
    return pd.DataFrame()

@st.cache_data
def load_salary_stats() -> pd.DataFrame:
    if os.path.exists(SALARY_STATS_FILE):
        return pd.read_csv(SALARY_STATS_FILE)
    return pd.DataFrame()

@st.cache_data
def load_ridge_salary_artifacts() -> tuple[pd.DataFrame, dict]:
    df_prem = pd.read_csv(RIDGE_PREMIUM_FILE) if os.path.exists(RIDGE_PREMIUM_FILE) else pd.DataFrame()
    metrics = {}
    if os.path.exists(RIDGE_METRICS_FILE):
        with open(RIDGE_METRICS_FILE, "r", encoding="utf-8") as f:
            metrics = json.load(f)
    return df_prem, metrics

@st.cache_data
def load_confusion_matrix() -> pd.DataFrame:
    if os.path.exists(CONFUSION_MATRIX_FILE):
        return pd.read_csv(CONFUSION_MATRIX_FILE, index_col=0)
    return pd.DataFrame()


@st.cache_data
def load_us_salary_raw_for_boxplot(enriched_path: str, split_path: str) -> pd.DataFrame:
    if not os.path.exists(enriched_path):
        return pd.DataFrame()
    df = pd.read_csv(enriched_path, low_memory=False)
    if os.path.exists(split_path) and "job_link" in df.columns:
        split_df = pd.read_csv(split_path, low_memory=False)
        if "job_link" in split_df.columns:
            df = df.merge(split_df[["job_link"]].drop_duplicates(), on="job_link", how="inner")
    if "salary_usd_est" not in df.columns or "job_family" not in df.columns:
        return pd.DataFrame()
    df["salary_usd_est"] = pd.to_numeric(df["salary_usd_est"], errors="coerce")
    sub = df[df["salary_usd_est"].notna() & (df["salary_usd_est"] > 0)].copy()
    if "search_country" in sub.columns:
        sub_us = sub[sub["search_country"] == "United States"]
        if len(sub_us) > 0:
            sub = sub_us.copy()
    has_cert = (
        pd.to_numeric(sub["has_any_cert_or_std"], errors="coerce").fillna(0) > 0
        if "has_any_cert_or_std" in sub.columns
        else pd.Series(False, index=sub.index)
    )
    return pd.DataFrame({
        "job_family": sub["job_family"].astype(str),
        "salary_usd_est": sub["salary_usd_est"].astype(float),
        "cert_group": has_cert.map({True: "含證照/框架", False: "不含證照/框架"}),
    })

def _split_chapter3_before_after_table3(body: str) -> tuple[str, str]:
    """將第 3 章拆分為『表 3 以前』與『表 3 之後』，以利將 14 欄範例排在表 3 之前（肆、伍、陸順序）。"""
    marker = "### 4. 表 3："
    idx = body.find(marker)
    if idx == -1:
        return body, ""
    before_t3 = body[:idx].strip()
    from_t3 = body[idx:].strip()
    return before_t3, from_t3


def load_story_steps(script_path: str) -> list[dict]:
    """讀取並依 '## 【第X章】' 切分頁籤 1 專題決策腳本（共 8 個章節），清除引用標記與多餘分隔線。"""
    if not os.path.exists(script_path):
        return []
    with open(script_path, "r", encoding="utf-8") as f:
        raw_text = f.read()

    raw_text = re.sub(r"\s*\[cite:\s*[^\]]+\]", "", raw_text)
    parts = re.split(r"(?=^## 【第\d+章】)", raw_text, flags=re.MULTILINE)
    steps = []
    for part in parts:
        chunk = part.strip()
        if not chunk.startswith("## 【第"):
            continue
        lines = chunk.splitlines()
        raw_heading = lines[0].replace("## ", "").strip()
        chap_match = re.match(r"^【(第\d+章)】\s*(.*)$", raw_heading)
        if chap_match:
            chap_tag = chap_match.group(1)
            raw_title = chap_match.group(2).strip()
        else:
            chap_tag = f"第{len(steps) + 1}章"
            raw_title = raw_heading

        clean_title = re.sub(r"^\d+[\.、]\s*", "", raw_title).strip()
        if chap_tag == "第4章":
            clean_title = re.sub(r"\s*-\s*資料清理與\s*EDA$", " - 資料淨化與家族分佈", clean_title)

        # 下拉選單移除重複的「（KDD × MLOps）」字樣
        dropdown_title = re.sub(r"[（(]\s*KDD\s*[×xX]\s*MLOps\s*[）)]\s*", "", clean_title).strip()
        dropdown_label = f"{chap_tag}｜{dropdown_title}"

        body = "\n".join(lines[1:]).strip()
        body_clean = re.sub(r"#{2,4}\s*5\.\s*資料收斂漏斗圖.*?```mermaid.*?```", "", body, flags=re.DOTALL).strip()
        # 移除章節內獨立的 Markdown 分隔線 ---，統一由卡片邊距控管
        body_clean = re.sub(r"(?m)^\s*---+\s*$", "", body_clean).strip()

        steps.append({
            "chap_tag": chap_tag,
            "title": clean_title,
            "dropdown_label": dropdown_label,
            "body": body_clean,
        })
    return steps


def _has_non_empty_skill(val) -> bool:
    if pd.isna(val):
        return False
    s = str(val).strip()
    if s in ("", "[]", "{}", "nan", "None", "null"):
        return False
    return True


def _split_skills(val) -> list[str]:
    if pd.isna(val):
        return []
    txt = str(val).strip()
    if txt in ("", "[]", "{}", "nan", "None", "null"):
        return []
    if txt.startswith("[") and txt.endswith("]"):
        try:
            parsed = ast.literal_eval(txt)
            if isinstance(parsed, list):
                return [str(x).strip().strip("'\"") for x in parsed if str(x).strip()]
        except Exception:
            pass
    return [x.strip().strip("'\"[]") for x in txt.replace(";", ",").split(",") if x.strip()]


def _calc_salary_metrics(vals: pd.Series) -> dict:
    clean_vals = pd.to_numeric(vals, errors="coerce").dropna()
    cnt = int(len(clean_vals))
    if cnt <= 0:
        return {
            "count": 0,
            "min_usd": None,
            "q1_usd": None,
            "median_usd": None,
            "q3_usd": None,
            "max_usd": None,
        }
    return {
        "count": cnt,
        "min_usd": round(float(clean_vals.min()), 0),
        "q1_usd": round(float(clean_vals.quantile(0.25)), 0),
        "median_usd": round(float(clean_vals.median()), 0),
        "q3_usd": round(float(clean_vals.quantile(0.75)), 0),
        "max_usd": round(float(clean_vals.max()), 0),
    }


@st.cache_data
def build_comprehensive_salary_insights(
    enriched_path: str,
    split_path: str,
    clean_certs_stds: tuple[str, ...],
    clean_skills: tuple[str, ...],
) -> tuple[pd.DataFrame, dict[str, dict], dict[str, dict]]:
    if not os.path.exists(enriched_path):
        return pd.DataFrame(), {}, {}

    df = pd.read_csv(enriched_path, low_memory=False)
    if os.path.exists(split_path) and "job_link" in df.columns:
        split_df = pd.read_csv(split_path, low_memory=False)
        if "job_link" in split_df.columns:
            df = df.merge(split_df[["job_link"]].drop_duplicates(), on="job_link", how="inner")

    if "salary_usd_est" not in df.columns or "job_family" not in df.columns:
        return pd.DataFrame(), {}, {}

    df["salary_usd_est"] = pd.to_numeric(df["salary_usd_est"], errors="coerce")
    sub = df[df["salary_usd_est"].notna() & (df["salary_usd_est"] > 0)].copy()

    if "search_country" in sub.columns:
        sub_us = sub[sub["search_country"] == "United States"]
        if len(sub_us) > 0:
            sub = sub_us

    cert_flag = (
        pd.to_numeric(sub["has_any_cert_or_std"], errors="coerce").fillna(0) > 0
        if "has_any_cert_or_std" in sub.columns
        else pd.Series(False, index=sub.index)
    )
    skill_col = (
        "job_skills_pure"
        if "job_skills_pure" in sub.columns
        else ("job_skills" if "job_skills" in sub.columns else "")
    )
    skill_flag = (
        sub[skill_col].apply(_has_non_empty_skill)
        if skill_col
        else pd.Series(False, index=sub.index)
    )

    group_masks = {
        "整體美國有效年薪子集": pd.Series(True, index=sub.index),
        "含證照/框架": cert_flag,
        "不含證照/框架": ~cert_flag,
        "含技能": skill_flag,
        "不含技能": ~skill_flag,
        "不含證照/框架、技能": (~cert_flag) & (~skill_flag),
    }

    group_rows = []
    for jf in sorted(sub["job_family"].dropna().unique().tolist()):
        grp_df = sub[sub["job_family"] == jf]
        for g_name, mask in group_masks.items():
            m_sub = grp_df.loc[mask.loc[grp_df.index], "salary_usd_est"].dropna()
            stats = _calc_salary_metrics(m_sub)
            group_rows.append({
                "職務家族(job_family)": jf,
                "分層群組(group)": g_name,
                "樣本數(count)": stats["count"],
                "最低年薪(min_usd)": stats["min_usd"],
                "第一分位數年薪(Q1_usd)": stats["q1_usd"],
                "中位數年薪(median_usd)": stats["median_usd"],
                "第三分位數年薪(Q3_usd)": stats["q3_usd"],
                "最高年薪(max_usd)": stats["max_usd"],
            })
    df_6g = pd.DataFrame(group_rows)

    cert_sal_map: dict[str, dict] = {}
    for c_col in clean_certs_stds:
        if c_col in sub.columns:
            c_mask = pd.to_numeric(sub[c_col], errors="coerce").fillna(0) > 0
            vals = sub.loc[c_mask, "salary_usd_est"].dropna()
            cert_sal_map[c_col] = _calc_salary_metrics(vals)
        else:
            cert_sal_map[c_col] = _calc_salary_metrics(pd.Series(dtype=float))

    skill_sal_map: dict[str, dict] = {}
    if skill_col and clean_skills:
        allowed_set = set(clean_skills)
        work = sub[["salary_usd_est", skill_col]].copy()
        work["_skill_list"] = work[skill_col].apply(
            lambda v: [s for s in set(_split_skills(v)) if s in allowed_set]
        )
        exp_df = work.explode("_skill_list")
        exp_df = exp_df[exp_df["_skill_list"].notna() & (exp_df["_skill_list"] != "")]
        if not exp_df.empty:
            for sk_name, grp in exp_df.groupby("_skill_list"):
                vals = grp["salary_usd_est"].dropna()
                if len(vals) > 0:
                    skill_sal_map[str(sk_name)] = _calc_salary_metrics(vals)

    for sk in clean_skills:
        if sk not in skill_sal_map:
            skill_sal_map[sk] = _calc_salary_metrics(pd.Series(dtype=float))

    return df_6g, cert_sal_map, skill_sal_map


CHAPTER_GLOSSARY = {
    0: [
        ("KDD（Knowledge Discovery in Databases）", "知識發現流程，強調從原始資料選擇、清理、轉換、模型探勘到結果評估的嚴謹資料科學路徑。"),
        ("MLOps（Machine Learning Operations）", "機器學習營運工程，確保模型工件封裝解耦、推論穩定性、版本控管與線上容錯備援。"),
        ("監督式機器學習模型（Supervised Learning）", "利用已標註正確職務家族（6 大類）的歷史職缺資料進行訓練，學習特徵與類別之間的對應權重。"),
        ("線性模型（Linear Model）", "透過特徵與權重線性組合進行預測的模型架構，具備權重可解釋性高與推論速度快的特點。"),
        ("特徵權重（Feature Weight）", "模型中各輸入特徵對預測結果貢獻程度與方向（正／負推力）的數值參數。"),
        ("生成式 AI（Generative AI）", "可依據輸入脈絡與結構化推論結果生成自然語言解析與行動建議的 AI 技術（本系統整合 Gemini API 與離線模板容錯）。"),
        ("人頭機構／招募代工（Staffing / Recruiting Agency）", "受企業委託代為刊登與篩選履歷的仲介單位，其職缺未必能直接代表終端企業的真實組織規模與證照偏好。"),
    ],
    1: [
        ("KDD × MLOps 雙軌框架", "結合 KDD 的資料治理與驗證嚴謹度，以及 MLOps 的工程解耦與容錯部署，避免模型停留在實驗室階段。"),
        ("TF-IDF", "詞頻－逆向文件頻率，用以衡量技能詞彙在個別職缺中的重要性並降低高頻泛用詞的干擾。"),
        ("多類別分類器訓練", "針對互斥的 6 個 IT 職務家族標籤進行監督式學習訓練，使模型能區分不同職務家族的特徵模式。"),
        ("過擬合（Overfitting）", "模型在訓練資料上表現過高、卻在未見過的測試資料上泛化表現下降的現象。"),
        ("離線工件解耦（Artifact Decoupling）", "將訓練完成的模型參數、特徵字典與統計表事先封裝為靜態檔案，線上推論時無須重新讀取龐大原始資料。"),
    ],
    2: [
        ("Pandas", "Python 核心資料分析與表格處理套件，支援分塊串流、篩選、關聯與統計彙整。"),
        ("EDA（Exploratory Data Analysis，探索性資料分析）", "在建模前透過統計摘要與分佈檢視掌握資料結構、缺失率、欄位偏態與跨領域雜訊的探索步驟。"),
        ("記憶體溢位（OOM, Out Of Memory）", "程式執行時所需記憶體超過系統可用上限，導致作業系統強制終止行程或系統嚴重卡頓。"),
        ("分塊處理（Chunking / chunksize）", "將數 GB 級別的大型 CSV 檔案切分為固定筆數（如每次 100,000 筆）逐批讀入與過濾，大幅降低記憶體峰值。"),
        ("Inner Join（內部關聯）", "僅保留兩張資料表在主鍵（job_link）皆同時存在的交集紀錄，確保每筆職缺都具備對應的技能清單。"),
        ("近零變異欄位（Near-Zero Variance）", "幾乎所有樣本都呈現同一數值的欄位（如 job_type 中 Onsite 佔 99.79%），對分類判別無實質貢獻。"),
    ],
    3: [
        ("SOC / BLS / O*NET", "美國官方職業分類與職能資訊體系（SOC 標準職業分類、BLS 勞工統計局、O*NET 職業資訊網路），作為本專題職務家族職能群聚的參照依據。"),
        ("正則表達式與邊界防護（Regex Word Boundary）", "在抽取英文縮寫證照（如 PMP、CISSP）時加上單字邊界比對，避免誤抓一般英文單字中的連續字母。"),
        ("零變異特徵（Zero-Variance Feature）", "在訓練集中出現次數為 0 的特徵（如 std_ISO_42001），系統會自動記錄並略過，避免無效維度。"),
    ],
    4: [
        ("訓練集（Train Set, 58,160 筆）", "占封板母體 80% 的資料子集，用於特徵篩選、TF-IDF 向量擬合、交叉驗證與模型訓練。"),
        ("封存測試集（Hold-out Test Set, 14,540 筆）", "占封板母體 20% 的隔離資料子集，全程不參與訓練與調參，僅用於最終泛化效能獨立驗收以防資料洩漏。"),
        ("G3-A", "本專題選定的核心特徵基準組合（TF-IDF 技能特徵 ＋ 可用證照與管理框架二元特徵）。"),
        ("min_df（最小文件頻率門檻）", "TF-IDF 詞彙過濾門檻（本專題設為 min_df=100），僅保留至少出現在 100 筆訓練樣本中的技能，降低長尾雜訊。"),
        ("解耦（Decoupling）", "將特徵轉換管線與前端推論引擎分離封裝，確保訓練期與線上預測期的特徵處理邏輯 100% 一致。"),
    ],
    5: [
        ("資料探勘（Data Mining）", "從大量清理後的資料中，透過統計與機器學習演算法自動發掘隱藏規律與預測模式的過程。"),
        ("LinearSVC", "線性支援向量分類器（Linear Support Vector Classification），擅長處理高維稀疏文本特徵，具備推論快速與權重可解釋性高之優勢。"),
        ("Calibrated（機率校準）", "將模型原始的決策邊界距離轉換為總和 100% 且具統計信賴度之類別機率的校準程序。"),
        ("G3-A", "本專題選定之核心特徵基準組合，由詞頻過濾後的實務技能 TF-IDF 矩陣與 44 項可用證照／管理框架二元特徵水平拼接而成（共 1,595 維）。"),
        ("詞頻過濾（min_df=100）", "在建立技能特徵前剔除出現次數低於 100 筆的長尾低頻詞彙，用以降低雜訊並防止過擬合。"),
        ("Sigmoid", "S 型數學轉換函數，將線性分類器輸出的實數決策分數平滑映射至 0 到 1 之間的機率區間。"),
        ("稀疏矩陣（Sparse Matrix）", "絕大多數元素為 0 的矩陣資料結構（單一職缺僅具備少數技能），以壓縮格式儲存可大幅節省記憶體並加速運算。"),
        ("機率校準層（CalibratedClassifierCV）", "scikit-learn 提供的交叉驗證機率校準封裝器，外掛於 LinearSVC 之上以輸出正規化的 6 大職務家族適配機率。"),
        ("決策樹（Decision Tree）", "透過單一特徵條件逐層貪婪切分的樹狀模型，在多項技能同時疊加的高維稀疏情境下較易切分過度或忽略全域累加效應。"),
        ("C=0.3", "LinearSVC 的正則化強度超參數；相較預設值 C=1.0，調降至 0.3 可加強懲罰力道、抑制共線技能權重震盪。"),
        ("L2 正則化（L2 Regularization）", "在損失函數中加入權重平方和懲罰項的機制，使模型權重分佈更平滑並有效降低過擬合風險。"),
        ("過擬合（Overfitting）", "模型過度背誦訓練集中的局部雜訊或特例，導致在未見過的測試集上泛化表現下降的現象。"),
    ],
    6: [
        ("防資料洩漏（Data Leakage Prevention）", "在特徵篩選、交叉驗證與調參前即嚴格隔離 20% 封存測試集，確保測試指標真實反映模型泛化能力。"),
        ("Macro F1-Score", "對 6 大職務家族各自計算 F1 分數後取等權平均，能避免樣本數較多的類別掩蓋少數類別的表現。"),
        ("Log Loss（對數損失）", "衡量預測機率分布與真實標籤之間誤差的指標，數值越低代表模型輸出的機率校準越精準。"),
        ("信心門檻敏感度（Threshold Sensitivity, α = 0.40 ± 0.05）", "檢視不同最高預測機率門檻（0.35 / 0.40 / 0.45）下，系統覆蓋率與通過門檻準確率之間的取捨關係。"),
    ],
    7: [
        ("解耦（Decoupling）", "將耗時的離線訓練流程與輕量化的線上推論服務徹底分離，線上端僅載入封裝工件即可秒級推論。"),
        ("輕量化（Lightweight Deployment）", "捨棄龐大原始資料與高算力深度學習模型，改採小型靜態工件與無 GPU 架構，降低記憶體佔用並加速冷啟動。"),
        ("金鑰（API Key）", "呼叫雲端生成式 AI 服務（Gemini API）所需的身分驗證憑證，本系統採環境變數優先與側邊欄預設收合以防外洩。"),
        ("雙模式容錯架構（Dual-Mode Fallback）", "優先呼叫雲端 Gemini API 生成個人化建議，並設有多模型自動輪替與逾時上限；若離線或異常則無縫切換至結構化模板。"),
        ("快取指紋（Cache Key）", "依據使用者勾選的證照、技能與模型設定產生唯一識別鍵，同條件重複查詢可直接命中快取、秒級回應。"),
    ],
}

predictor = load_predictor()
catalog = load_catalog()
df_weights = load_weights()
df_cert_weights = load_cert_weights()
df_salary = load_salary_stats()

raw_certs_stds = catalog.get("certs_and_stds_priority", predictor.active_45_cols)
cert_only_options = sorted(
    [str(x) for x in raw_certs_stds if str(x).startswith("cert_")],
    key=lambda x: _strip_cert_std_prefix(x).lower(),
)
std_only_options = sorted(
    [str(x) for x in raw_certs_stds if not str(x).startswith("cert_")],
    key=lambda x: _strip_cert_std_prefix(x).lower(),
)
all_certs_stds_sorted = cert_only_options + std_only_options
skills_options = sorted(catalog.get("skills_supporting", []), key=lambda x: str(x).lower())
top_features_by_family = catalog.get("top_features_by_family", {})
dropped_zero = catalog.get("dropped_zero_cols_notice", predictor.dropped_zero_cols)

fam_choices = sorted(df_weights["job_family"].unique().tolist()) if not df_weights.empty else []

if "pred_state" not in st.session_state:
    st.session_state["pred_state"] = None
if "tab3_fam" not in st.session_state and fam_choices:
    st.session_state["tab3_fam"] = fam_choices[0]

with st.sidebar:
    st.header("系統與 LLM 設定")
    llm_mode_choice = st.radio(
        "AI 建議生成模式",
        options=["自動（雲端優先，逾時切離線）", "強制離線模板"],
        index=0,
        help="雲端模式單次上限 12 秒、整體等待上限 30 秒，遇錯自動切換備援模型，全部失敗則退回離線模板。",
    )
    force_offline_mode = llm_mode_choice == "強制離線模板"
    key_status_placeholder = st.empty()

    if "saved_ui_api_key" not in st.session_state:
        st.session_state["saved_ui_api_key"] = ""

    with st.expander("進階 LLM 設定（選填，預設收合）", expanded=False):
        with st.form("llm_api_key_form", border=False):
            input_key_val = st.text_input(
                "Gemini API Key（留空則優先使用環境變數或離線模板）",
                value=st.session_state["saved_ui_api_key"],
                type="password",
                autocomplete="new-password",
            )
            submit_key_btn = st.form_submit_button("套用並測試金鑰", width="stretch")

        if submit_key_btn:
            st.session_state["saved_ui_api_key"] = input_key_val.strip()
            with st.spinner("正在驗證金鑰..."):
                ok, msg = test_api_key(st.session_state["saved_ui_api_key"])
            if ok:
                st.success(msg)
                st.caption("請於「2. 職務適配預測與 AI 建議」頁籤點擊預測按鈕以啟動雲端分析。")
            else:
                st.error(msg)

        gemini_model = st.selectbox(
            "優先使用之 Gemini 模型",
            options=GEMINI_MODEL_OPTIONS,
            index=0,
        )
        st.caption("遇到 503 / 404 / 429 或逾時時，系統會直接切換下一個可用模型備援。")

    ui_api_key = st.session_state["saved_ui_api_key"]
    resolved_api_key, resolved_key_source = resolve_api_key(ui_api_key)
    if force_offline_mode:
        key_status_placeholder.caption("目前模式：強制離線模板（不呼叫雲端 API）")
    elif resolved_api_key:
        key_status_placeholder.caption(f"金鑰狀態：已就緒（{resolved_key_source}）")
    else:
        key_status_placeholder.caption("金鑰狀態：未設定（將自動走離線模板）")

st.title("IT 職務家族適配度預測與 AI 職涯建議系統")
st.caption("核心分類主軸：LinearSVC + Calibrated（n = 72,700）｜ 延伸薪資洞察：美國有效年薪分層與 Ridge 迴歸（n = 7,635）")

tab1, tab2, tab3, tab4 = st.tabs([
    "1. 專題決策歷程與模型驗證",
    "2. 職務適配預測與 AI 建議",
    "3. 職務特徵權重與決策解析",
    "4. 美國有效年薪子集洞察",
])


def _story_prev(labels: list[str]) -> None:
    new_idx = max(0, st.session_state.get("story_step_idx", 0) - 1)
    st.session_state["story_step_idx"] = new_idx
    if labels:
        st.session_state["story_jump_select"] = labels[new_idx]


def _story_next(total: int, labels: list[str]) -> None:
    new_idx = min(total - 1, st.session_state.get("story_step_idx", 0) + 1)
    st.session_state["story_step_idx"] = new_idx
    if labels:
        st.session_state["story_jump_select"] = labels[new_idx]


def _story_jump_from_select(labels: list[str]) -> None:
    picked = st.session_state.get("story_jump_select")
    if picked in labels:
        st.session_state["story_step_idx"] = labels.index(picked)


with tab1:
    st.markdown('<div class="section-title">專題重大決策、操作定義與模型驗證路徑圖（KDD × MLOps）</div>', unsafe_allow_html=True)
    st.caption("依序檢視從專案定位、134 萬筆資料收斂、特徵轉換、模型選型、封存測試集評估到雙模式 LLM 落地的 8 個核心章節。")

    story_steps = load_story_steps(TAB1_SCRIPT_FILE)

    if not story_steps:
        st.warning(f"尚未找到腳本檔案：`{TAB1_SCRIPT_FILE}`，請確認檔案已儲存於 `archive/` 資料夾內。")
    else:
        total_steps = len(story_steps)
        if "story_step_idx" not in st.session_state:
            st.session_state["story_step_idx"] = 0
        cur_idx = max(0, min(int(st.session_state["story_step_idx"]), total_steps - 1))
        st.session_state["story_step_idx"] = cur_idx

        step_labels = [s["dropdown_label"] for s in story_steps]
        if (
            "story_jump_select" not in st.session_state
            or st.session_state["story_jump_select"] not in step_labels
        ):
            st.session_state["story_jump_select"] = step_labels[cur_idx]

        # 上方僅保留進度條與下拉選單（移除上方上一步／下一步）
        st.progress((cur_idx + 1) / total_steps)
        st.selectbox(
            "快速切換章節",
            options=step_labels,
            label_visibility="collapsed",
            key="story_jump_select",
            on_change=_story_jump_from_select,
            args=(step_labels,),
        )

        current_step = story_steps[cur_idx]

        with st.container(border=True):
            st.markdown(
                f"""
                <div class="chapter-hero-banner">
                    <div class="chapter-hero-kicker">{html.escape(current_step['chap_tag'])} ｜ 專題決策與開發路徑</div>
                    <div class="chapter-hero-heading">{html.escape(current_step['title'])}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            if cur_idx == 6:
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("封存測試集 Macro F1", "0.7741")
                m2.metric("封存測試集 Accuracy", "0.7801")
                m3.metric("封存測試集 Log Loss", "0.6763")
                m4.metric("封存測試集筆數", "14,540")
                st.write("")

            if cur_idx == 2:
                before_t3, from_t3 = _split_chapter3_before_after_table3(current_step["body"])
                _render_story_body_with_cards(before_t3)

                st.markdown(
                    '<div class="story-section-card accent-blue"><div class="story-sub-heading">肆、單筆職缺跨三張關聯表完整結構拼湊範例（主表 14 欄 ＋ 技能表 ＋ 摘要表）</div></div>',
                    unsafe_allow_html=True,
                )
                sample_bundle = load_real_joined_sample_14cols()
                st.caption(f"資料來源：{sample_bundle['source']} ｜ 關聯主鍵：{sample_bundle['job_link']}")
                _render_sample_14cols_table(sample_bundle["rows"])

                if from_t3:
                    from_t3_relabelled = re.sub(r"^###\s*4\.\s*", "### 伍、", from_t3, count=1)
                    _render_story_body_with_cards(from_t3_relabelled)

                st.markdown(
                    '<div class="story-section-card accent-amber"><div class="story-sub-heading">陸、資料收斂漏斗圖（1,348,454 筆 → 72,700 筆｜節點與轉換說明）</div></div>',
                    unsafe_allow_html=True,
                )
                st.caption("呈現五階段資料收斂軌跡、剔除數量與背後的方法論依據。")
                _render_visual_convergence_funnel()
            else:
                _render_story_body_with_cards(current_step["body"])

            # 第 6 章（Step 5、6 / 10 資料探勘）：統一色塊標題與圖說
            if cur_idx == 5:
                st.markdown(
                    '<div class="story-section-card accent-blue"><div class="story-sub-heading">肆、機器學習演算法選型定位圖（核心主軸：監督式分類 ／ 次要延伸：監督式迴歸）</div></div>',
                    unsafe_allow_html=True,
                )
                img_pad_l, img_mid, img_pad_r = st.columns([0.14, 0.72, 0.14])
                with img_mid:
                    if os.path.exists(ML_MAP_ANNOTATED_FILE):
                        st.image(ML_MAP_ANNOTATED_FILE, width="stretch")
                        st.caption("圖說：機器學習演算法分類心智圖（參考公開機器學習演算法分類架構，並依本專題選型加上紅／藍標註框；點選圖片右上角放大按鈕可全螢幕檢視細節）。")
                    elif os.path.exists(ML_MAP_RAW_FILE):
                        st.image(ML_MAP_RAW_FILE, width="stretch")
                        st.caption("圖說：機器學習演算法分類心智圖（原始架構圖）。")

            if cur_idx == 6:
                st.markdown(
                    '<div class="story-section-card accent-blue"><div class="story-sub-heading">肆、特徵消融實驗與模型評估說明</div></div>',
                    unsafe_allow_html=True,
                )
                st.markdown(
                    """
- **資料母體與切分（防資料洩漏）：** 建模母體 **72,700 筆**依 80/20 分層切分為訓練集 **58,160 筆**與封存測試集 **14,540 筆**；所有特徵選擇、交叉驗證與超參數微調僅使用訓練集，20% 測試集留作最終獨立驗收。
- **特徵消融實驗（5-Fold CV, LogisticRegression C=1.0）：**
  - 僅純證照／框架（44 項可用）：Macro F1 = **0.2758**
  - 僅純技能（1,551 項）：Macro F1 = **0.7369**
  - 證照／框架 + 純技能（全特徵）：Macro F1 = **0.7486**（Step 7 消融組別 `A2` 為 **0.7488**）
- **資料與標籤透明度提醒：** 抽檢發現部分職缺存在跨領域或非典型技能標籤（如 `cash handling`、`cnc programming`、`retail experience` 多數落在 `5_軟體工程與開發`），前端展示已做雜訊過濾；此外，`std_ISO_42001` 在訓練集全為 0 已自動略過。
"""
                )
                if dropped_zero:
                    st.caption(f"訓練集零變異自動略過欄位：{dropped_zero}")

                # --- 伍、封存測試集 6x6 混淆矩陣熱力圖 ---
                st.markdown(
                    '<div class="story-section-card accent-amber"><div class="story-sub-heading">伍、封存測試集（14,540 筆）6×6 混淆矩陣熱力圖</div></div>',
                    unsafe_allow_html=True,
                )
                cm_df = load_confusion_matrix()
                if not cm_df.empty:
                    cm_mode = st.radio(
                        "熱力圖顯示數值",
                        options=["各類召回率百分比 (Row %)", "原始樣本筆數 (Count)"],
                        horizontal=True,
                        key="tab1_cm_mode",
                    )
                    row_sums = cm_df.sum(axis=1).replace(0, 1)
                    cm_pct = cm_df.div(row_sums, axis=0) * 100.0

                    if cm_mode.startswith("各類召回率"):
                        z_vals = cm_pct.values
                        text_vals = [[f"{v:.1f}%" for v in row] for row in cm_pct.values]
                        cb_title = "召回率 (%)"
                    else:
                        z_vals = cm_df.values
                        text_vals = [[f"{int(v):,}" for v in row] for row in cm_df.values]
                        cb_title = "樣本數"

                    hover_mat = []
                    for i, true_lbl in enumerate(cm_df.index):
                        h_row = []
                        for j, pred_lbl in enumerate(cm_df.columns):
                            cnt_ij = int(cm_df.iloc[i, j])
                            pct_ij = float(cm_pct.iloc[i, j])
                            h_row.append(
                                f"真實家族：{true_lbl}<br>"
                                f"預測家族：{pred_lbl}<br>"
                                f"樣本筆數：{cnt_ij:,} 筆<br>"
                                f"佔該真實類別比例：{pct_ij:.1f}%"
                            )
                        hover_mat.append(h_row)

                    fig_cm = go.Figure(
                        data=go.Heatmap(
                            z=z_vals,
                            x=cm_df.columns.tolist(),
                            y=cm_df.index.tolist(),
                            text=text_vals,
                            texttemplate="%{text}",
                            textfont=dict(size=12),
                            hovertext=hover_mat,
                            hoverinfo="text",
                            colorscale=[[0.0, "#0F172A"], [0.45, "#0369A1"], [1.0, "#38BDF8"]],
                            colorbar=dict(title=cb_title),
                        )
                    )
                    fig_cm.update_layout(
                        template="plotly_dark",
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(0,0,0,0)",
                        height=480,
                        margin=dict(l=20, r=20, t=20, b=20),
                        xaxis=dict(title="模型預測家族 (Predicted)", tickangle=-20),
                        yaxis=dict(title="真實職務家族 (Actual)", autorange="reversed"),
                    )
                    st.plotly_chart(fig_cm, use_container_width=True)
                    st.caption("判讀亮點：主對角線呈深亮色代表 6 大職務家族皆具穩定辨識度（軟體工程召回率達 86.6%）；最大跨類混淆為「雲端與基礎架構 → 軟體工程（468 筆）」，反映實務上 DevOps／SRE 與開發技能高度交集。")
                else:
                    st.info("尚未找到 `step7_confusion_matrix.csv`，請先執行 `run_step7_confusion_matrix.py`。")

                # --- 陸、信心門檻敏感度驗證（表格 ＋ 趨勢折線圖） ---
                st.markdown(
                    '<div class="story-section-card accent-teal"><div class="story-sub-heading">陸、封存測試集（14,540 筆）信心門檻敏感度驗證（α = 0.40 ± 0.05）</div></div>',
                    unsafe_allow_html=True,
                )
                st.caption("檢視最高預測機率（P_max）在不同信心門檻下的覆蓋率與準確率權衡；P_max 分位數：P5=0.3916 | P10=0.4449 | Q1=0.5815 | Median=0.7723 | Q3=0.8828。")
                df_th_sensitivity = pd.DataFrame([
                    {
                        "門檻設定": "無硬性截斷 (Argmax 現行預設)",
                        "對應調校方向": "100% 覆蓋輸出完整 6 類機率",
                        "通過筆數": "14,540 / 14,540",
                        "覆蓋率 (Coverage)": "100.00%",
                        "通過門檻準確率": "78.01%",
                        "通過門檻 Macro F1": "0.7741",
                        "落入灰色觀察區比例": "0.00%",
                    },
                    {
                        "門檻設定": "α = 0.35",
                        "對應調校方向": "門檻下修（寬鬆、高覆蓋）",
                        "通過筆數": "14,152 / 14,540",
                        "覆蓋率 (Coverage)": "97.33%",
                        "通過門檻準確率": "79.18%",
                        "通過門檻 Macro F1": "0.7866",
                        "落入灰色觀察區比例": "2.67%",
                    },
                    {
                        "門檻設定": "α = 0.40",
                        "對應調校方向": "基準門檻（平衡點）",
                        "通過筆數": "13,727 / 14,540",
                        "覆蓋率 (Coverage)": "94.41%",
                        "通過門檻準確率": "80.36%",
                        "通過門檻 Macro F1": "0.7989",
                        "落入灰色觀察區比例": "5.59%",
                    },
                    {
                        "門檻設定": "α = 0.45",
                        "對應調校方向": "門檻上調（嚴格、高精準）",
                        "通過筆數": "13,030 / 14,540",
                        "覆蓋率 (Coverage)": "89.61%",
                        "通過門檻準確率": "82.36%",
                        "通過門檻 Macro F1": "0.8186",
                        "落入灰色觀察區比例": "10.39%",
                    },
                    {
                        "門檻設定": "α = 0.50",
                        "對應調校方向": "高信心對照組",
                        "通過筆數": "12,272 / 14,540",
                        "覆蓋率 (Coverage)": "84.40%",
                        "通過門檻準確率": "84.31%",
                        "通過門檻 Macro F1": "0.8386",
                        "落入灰色觀察區比例": "15.60%",
                    },
                ])
                st.dataframe(df_th_sensitivity, width="stretch", hide_index=True)

                # 信心門檻 α 趨勢折線圖
                th_x = ["無截斷 (Argmax)", "α = 0.35", "α = 0.40 (基準)", "α = 0.45", "α = 0.50"]
                th_cov = [100.00, 97.33, 94.41, 89.61, 84.40]
                th_acc = [78.01, 79.18, 80.36, 82.36, 84.31]
                th_f1 = [77.41, 78.66, 79.89, 81.86, 83.86]

                fig_th = go.Figure()
                fig_th.add_trace(go.Scatter(
                    x=th_x, y=th_cov, mode="lines+markers+text", name="覆蓋率 (Coverage %)",
                    line=dict(color="#38BDF8", width=3), marker=dict(size=8),
                    text=[f"{v:.1f}%" for v in th_cov], textposition="top center",
                ))
                fig_th.add_trace(go.Scatter(
                    x=th_x, y=th_acc, mode="lines+markers+text", name="通過門檻準確率 (Accuracy %)",
                    line=dict(color="#10B981", width=3), marker=dict(size=8),
                    text=[f"{v:.1f}%" for v in th_acc], textposition="top center",
                ))
                fig_th.add_trace(go.Scatter(
                    x=th_x, y=th_f1, mode="lines+markers", name="通過門檻 Macro F1 (%)",
                    line=dict(color="#F59E0B", width=2.5, dash="dot"), marker=dict(size=7),
                ))
                fig_th.update_layout(
                    template="plotly_dark",
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    height=370,
                    margin=dict(l=20, r=20, t=35, b=20),
                    yaxis=dict(title="百分比 (%)", range=[72, 105], ticksuffix="%", gridcolor="rgba(148,163,184,0.18)"),
                    xaxis=dict(title="信心門檻設定 (P_max Threshold)"),
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                )
                st.plotly_chart(fig_th, use_container_width=True)
                st.caption("決策說明：實測驗證門檻上調可提高精準度但會拒答 5.59%～10.39% 模糊樣本；為避免求職者盤點少數技能時碰壁，正式系統底層保留 100% 覆蓋輸出 6 類機率分布，並由 AI 建議引導能力補強。")

        # 下方導覽：第 1 章不顯示「上一步」、第 8 章不顯示「下一步」
        b_l, _, b_r = st.columns([1.15, 3.0, 1.15])
        with b_l:
            if cur_idx > 0:
                st.button(
                    "⬅️ 上一步",
                    width="stretch",
                    key="story_prev_bot",
                    on_click=_story_prev,
                    args=(step_labels,),
                )
        with b_r:
            if cur_idx < total_steps - 1:
                st.button(
                    "下一步 ➡️",
                    width="stretch",
                    key="story_next_bot",
                    on_click=_story_next,
                    args=(total_steps, step_labels),
                )

        _render_glossary_expander(
            CHAPTER_GLOSSARY.get(cur_idx, []),
            key_suffix=f"tab1_ch{cur_idx}",
            unique_id=cur_idx + 1,
        )


with tab2:
    st.markdown('<div class="section-title">1. 條件勾選區（證照／框架 → 技能）</div>', unsafe_allow_html=True)
    c_step_a, c_step_b = st.columns(2, gap="large")

    with c_step_a:
        st.markdown('<div class="block-title">Step A｜證照／管理框架（客觀認證優先，依字母排序）</div>', unsafe_allow_html=True)
        st.caption("具明確認證或規範邊界，優先呈現。")

        with st.container(border=True):
            st.markdown(
                f'<div class="cert-header-box">專業證照（{len(cert_only_options)} 項可用）</div>',
                unsafe_allow_html=True,
            )
            selected_cert_items = st.multiselect(
                "請選擇專業證照",
                options=cert_only_options,
                format_func=_strip_cert_std_prefix,
                default=[],
                placeholder="搜尋或點選專業證照，例如 PMP、CISSP...",
                label_visibility="collapsed",
            )

        with st.container(border=True):
            st.markdown(
                f'<div class="std-header-box">管理標準與框架（{len(std_only_options)} 項可用）</div>',
                unsafe_allow_html=True,
            )
            selected_std_items = st.multiselect(
                "請選擇管理標準與框架",
                options=std_only_options,
                format_func=_strip_cert_std_prefix,
                default=[],
                placeholder="搜尋或點選標準與框架，例如 ISO_27001、ITIL...",
                label_visibility="collapsed",
            )

    with c_step_b:
        st.markdown('<div class="block-title">Step B｜技能（能力條件，依字母排序）</div>', unsafe_allow_html=True)
        st.caption("描述實務能力與工具經驗，作為證照／框架後的補充條件（共 1,551 項）。")

        with st.container(border=True):
            st.markdown(
                f'<div class="skill-header-box">實務技能與工具（{len(skills_options):,} 項可用）</div>',
                unsafe_allow_html=True,
            )
            selected_skills = st.multiselect(
                "請選擇技能",
                options=skills_options,
                default=[],
                placeholder="搜尋或點選技能關鍵字，例如 python、project management、sql...",
                label_visibility="collapsed",
            )

    selected_certs = selected_cert_items + selected_std_items

    if not selected_certs and not selected_skills:
        if st.session_state.get("pred_state") is not None:
            st.session_state["pred_state"] = None
            if fam_choices:
                st.session_state["tab3_fam"] = fam_choices[0]

    btn_col, hint_col = st.columns([1.2, 2.8], vertical_alignment="center")
    with btn_col:
        run_btn = st.button("開始預測職務適配度與產出建議", type="primary", width="stretch")
    with hint_col:
        st.caption("需勾選至少一項證照／框架或技能，並點擊「開始預測職務適配度與產出建議」後才會更新預測與建議。")

    if run_btn:
        if not selected_certs and not selected_skills:
            st.warning("請先至少勾選一項「專業證照」、「管理標準與框架」或「技能」，再點擊開始預測。")
        else:
            pred_out = predictor.predict(selected_certs, selected_skills)
            best_fam_now = pred_out["top_job_family"]
            st.session_state["pred_state"] = {
                "certs": list(selected_certs),
                "skills": list(selected_skills),
                "result": pred_out,
            }
            if fam_choices and best_fam_now in fam_choices:
                st.session_state["tab3_fam"] = best_fam_now

    active_pred = st.session_state.get("pred_state")
    if not active_pred:
        st.info("尚未執行預測。請在上方勾選條件後，點擊「開始預測職務適配度與產出建議」。")
    else:
        if list(selected_certs) != active_pred["certs"] or list(selected_skills) != active_pred["skills"]:
            st.caption("提示：您已修改上方勾選條件，目前下方顯示的是前次預測結果；若需依最新勾選更新，請再次點擊預測按鈕。")

        result = active_pred["result"]
        used_certs = active_pred["certs"]
        used_skills = active_pred["skills"]
        rankings = result["rankings"]
        best_fam = result["top_job_family"]
        best_prob = rankings[0]["probability"] * 100

        st.divider()

        st.markdown('<div class="section-title">2. 職務家族適配度預測結果（建模母體：72,700 筆）</div>', unsafe_allow_html=True)
        st.caption("適配機率由 72,700 筆 IT 職缺建模母體訓練之分類器推論產出。")

        res_left, res_right = st.columns([1.0, 1.15], gap="large")

        with res_left:
            st.markdown(
                f"""
                <div class="top-family-card">
                    <div class="top-family-label">最高適配職務家族(top_job_family)</div>
                    <div class="top-family-value">{best_fam}</div>
                    <div class="top-family-prob">預測適配機率(probability)：{best_prob:.1f}%</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            df_prob = pd.DataFrame([
                {
                    "職務家族(job_family)": r["job_family"],
                    "適配機率 (%)(probability)": round(r["probability"] * 100, 2),
                }
                for r in rankings
            ])
            st.dataframe(df_prob, width="stretch", hide_index=True)

        with res_right:
            st.markdown('<div class="block-title">6 大職務家族適配機率分布 (%)</div>', unsafe_allow_html=True)
            with st.container(border=True):
                for _, p_row in df_prob.iterrows():
                    f_name = p_row["職務家族(job_family)"]
                    p_val = float(p_row["適配機率 (%)(probability)"])
                    st.markdown(
                        f"""
                        <div class="prob-bar-row">
                            <div class="prob-bar-meta">
                                <span>{f_name}</span>
                                <strong>{p_val:.2f}%</strong>
                            </div>
                            <div class="prob-bar-track">
                                <div class="prob-bar-fill" style="width: {min(max(p_val, 0.0), 100.0):.2f}%;"></div>
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

        st.divider()

        st.markdown('<div class="section-title">3. 適配度解析、補強與行動建議</div>', unsafe_allow_html=True)

        if "advice_cache" not in st.session_state:
            st.session_state["advice_cache"] = {}

        key_fingerprint = resolved_api_key[-6:] if resolved_api_key else ""
        cache_key = (
            tuple(used_certs),
            tuple(used_skills),
            gemini_model,
            force_offline_mode,
            resolved_key_source,
            key_fingerprint,
        )
        cache_hit = cache_key in st.session_state["advice_cache"]

        if cache_hit:
            advice_res = st.session_state["advice_cache"][cache_key]
        else:
            spinner_msg = (
                "正在套用離線結構化模板..."
                if force_offline_mode
                else "正在產出職涯建議（雲端上限 30 秒，遇錯自動切換備援模型）..."
            )
            with st.spinner(spinner_msg):
                advice_res = generate_career_advice(
                    selected_certs_stds=used_certs,
                    selected_skills=used_skills,
                    rankings=rankings,
                    top_features_by_family=top_features_by_family,
                    salary_summary=None,
                    ui_api_key=ui_api_key,
                    model_name=gemini_model,
                    force_offline=force_offline_mode,
                    total_timeout_sec=45.0,
                    per_call_timeout_sec=20.0,
                )
            raw_lbl_check = str(advice_res.get("mode_label", ""))
            is_cloud_success = "gemini" in raw_lbl_check.lower() or "雲端" in raw_lbl_check
            if is_cloud_success or force_offline_mode:
                st.session_state["advice_cache"][cache_key] = advice_res

        raw_mode_label = str(advice_res.get("mode_label", ""))
        is_cloud = "gemini" in raw_mode_label.lower() or "雲端" in raw_mode_label
        cache_badge = " ｜ 已命中同條件快取" if cache_hit else ""
        model_used_txt = str(advice_res.get("model_used", "")).strip()
        mode_detail = f"（{model_used_txt}）" if is_cloud and model_used_txt else ""
        st.caption(f"建議生成模式：{_clean_mode_label(raw_mode_label)}{mode_detail}{cache_badge}")

        if not is_cloud and not force_offline_mode:
            fb_reason = str(advice_res.get("fallback_reason", "")).strip()
            fb_details = str(advice_res.get("fallback_details", "")).strip()
            if fb_reason:
                st.caption(f"離線退避說明：{fb_reason}")
            if fb_details:
                with st.expander("檢視完整錯誤紀錄（除錯用）", expanded=False):
                    st.markdown(fb_details)

        with st.container(border=True):
            st.markdown('<div class="advice-card-body">', unsafe_allow_html=True)
            st.markdown(_format_advice_content(advice_res.get("content", ""), is_cloud))
            st.markdown("</div>", unsafe_allow_html=True)

    st.write("")
    _render_glossary_expander(
        [
            ("專業證照（cert_*）", "具備第三方機構發證與考核標準的客觀資格認證（如 PMP、CISSP、AWS 認證）。"),
            ("管理標準與框架（std_*）", "組織治理、資訊安全與服務管理之規範架構（如 ISO_27001、ITIL、COBIT）。"),
            ("預測適配機率（Calibrated Probability）", "由 LinearSVC + Calibrated 模型輸出之 6 類職務家族正規化機率分布，總和為 100%，反映目前條件組合與各類職缺特徵的吻合度。"),
            ("離線結構化模板退避（Offline Fallback）", "當未設定 Gemini API Key、網路離線或雲端模型逾時／異常時，系統自動切換為依據模型特徵權重組裝之本地端建議模板。"),
        ],
        key_suffix="tab2_glossary",
        unique_id=20,
    )


with tab3:
    st.markdown(
        """
        <div class="boundary-banner">
            <strong>樣本母體與分析邊界說明：</strong><br>
- <strong>特徵權重分析：</strong>來自全體建模母體（<strong>72,700 筆</strong>，80/20 切分）訓練之單一 G3-A 線性分類器（<code>LinearSVC, C=0.3</code>，共 1,595 維：44 項證照／框架 ＋ 1,551 項 TF-IDF 技能）。<br>
- <strong>上下並列拆解視角：</strong>兩張權重表同屬單一聯合模型係數，僅於前端拆開呈現，避免二元證照特徵被高頻技能詞彙擠出前 10 名。
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="section-title">職務特徵權重與線性模型決策解析（建模母體：72,700 筆）</div>', unsafe_allow_html=True)
    st.caption("說明：權重(weight)為線性分類模型係數，數值越高代表該特徵越傾向歸類於該職務家族；各特徵權重總和不等於 100。")

    if not df_weights.empty:
        if "tab3_fam" not in st.session_state or st.session_state["tab3_fam"] not in fam_choices:
            st.session_state["tab3_fam"] = fam_choices[0]

        chosen_fam = st.selectbox(
            "選擇職務家族檢視權重(job_family)",
            options=fam_choices,
            key="tab3_fam",
        )

        # --- 一、證照／管理框架專屬正向權重（Top-10）---
        st.markdown('<div class="block-title" style="margin-top:0.6rem;">一、 代表性「證照／管理框架」正向權重（Top-10）</div>', unsafe_allow_html=True)
        if not df_cert_weights.empty:
            sub_cert_w = df_cert_weights[df_cert_weights["job_family"] == chosen_fam].copy()
            if not sub_cert_w.empty:
                _render_weights_section(sub_cert_w, chosen_fam, show_equation=False)
            else:
                st.info("該職務家族目前無正向權重之證照／管理框架特徵。")
        else:
            st.warning("尚未找到 step6_top_cert_weights.csv。")

        st.divider()

        # --- 二、實務技能正向權重（Top-10）---
        st.markdown('<div class="block-title">二、 代表性「實務技能」正向權重（Top-10）</div>', unsafe_allow_html=True)
        sub_w = df_weights[df_weights["job_family"] == chosen_fam].copy()
        _render_weights_section(sub_w, chosen_fam, show_equation=False)

        st.divider()

        # --- 三、線性模型決策方程式結構拆解 ---
        st.markdown('<div class="block-title">三、 線性模型決策方程式結構拆解（前 10 名完整特徵展開）</div>', unsafe_allow_html=True)
        _render_whiteboard_equation_card(sub_w, chosen_fam)

    st.write("")
    _render_glossary_expander(
        [
            ("正向特徵權重（Weight / Coefficient）", "線性分類模型中對應各特徵的係數值；正值越大代表該特徵越強有力地將職缺推向該職務家族，係數並非百分比，總和不等於 100。"),
            ("單一聯合模型拆解視角", "44 項證照／框架與 1,551 項 TF-IDF 技能是在同一次訓練中共同求解，前端分開呈現僅為突顯客觀認證的獨立貢獻。"),
            ("線性決策方程式（Y = f(x) = Σ WᵢXᵢ ± b）", "將求職者具備的各項證照／技能（Xᵢ）乘上對應權重（Wᵢ）並加上截距項（b），彙總為該職務家族的決策分數，再經機率校準轉為適配機率。"),
        ],
        key_suffix="tab3_glossary",
        unique_id=21,
    )


with tab4:
    st.markdown(
        """
        <div class="boundary-banner">
            <strong>樣本母體與分析邊界說明：</strong><br>
- <strong>美國有效年薪子集洞察：</strong>資料來源為美國有效年薪子集（<strong>7,635 筆</strong>，<code>salary_usd_est</code>），獨立於 72,700 筆分類建模母體之外呈現，僅供美國市場薪資結構背景對照，不等同全體建模母體或台灣市場薪資。
        </div>
        """,
        unsafe_allow_html=True,
    )

    # --- 一、細部年薪分層查詢與 TOP 10 排行榜 ---
    st.markdown('<div class="section-title">一、 細部年薪分層查詢與 TOP 10 排行榜（子集樣本：7,635 筆，USD）</div>', unsafe_allow_html=True)
    st.caption("支援六大群組分層、單一證照／框架與單一技能查詢；單一項目以樣本數 n >= 10 作為參考基準，最低／最高年薪易受極端值影響。")

    df_6g_sal, cert_sal_map, skill_sal_map = build_comprehensive_salary_insights(
        ENRICHED_FILE,
        SPLIT_MAP_FILE,
        tuple(all_certs_stds_sorted),
        tuple(skills_options),
    )

    sal_view_mode = st.radio(
        "選擇查詢維度",
        options=[
            "1. 六大群組分層（依職務家族，共 6 種視角）",
            "2. 單一證照／框架查詢（依證照與框架，共 44 種項目）",
            "3. 單一技能查詢（依乾淨技能池，共 1,551 種技能）",
        ],
        horizontal=True,
        key="tab2_sal_view_mode",
    )

    if sal_view_mode.startswith("1."):
        group_options = [
            "整體美國有效年薪子集",
            "含證照/框架",
            "不含證照/框架",
            "含技能",
            "不含技能",
            "不含證照/框架、技能",
        ]
        chosen_group = st.selectbox(
            "選擇分層視角(group)",
            options=group_options,
            index=0,
            key="tab2_6group_select",
        )
        if not df_6g_sal.empty:
            sub_g = df_6g_sal[df_6g_sal["分層群組(group)"] == chosen_group].copy()
            _render_6group_salary_table(sub_g)
            if int(sub_g["樣本數(count)"].sum()) == 0:
                st.caption("註：美國有效年薪子集（7,635 筆）中 100% 職缺皆帶有技能標籤，故此分層樣本數為 0。")
        elif not df_salary.empty:
            sub_s = df_salary.rename(
                columns={
                    "job_family": "職務家族(job_family)",
                    "group": "分層群組(group)",
                    "count": "樣本數(count)",
                    "p25_usd": "第一分位數年薪(Q1_usd)",
                    "median_usd": "中位數年薪(median_usd)",
                    "p75_usd": "第三分位數年薪(Q3_usd)",
                }
            )
            sub_s["最低年薪(min_usd)"] = None
            sub_s["最高年薪(max_usd)"] = None
            _render_6group_salary_table(sub_s)
        else:
            st.warning("尚未找到年薪統計資料。")

    elif sal_view_mode.startswith("2."):
        if cert_sal_map:
            chosen_cert_sal = st.selectbox(
                "輸入關鍵字或點選單一證照／框架（44 項可用，依字母排序）",
                options=all_certs_stds_sorted,
                format_func=_strip_cert_std_prefix,
                key="tab2_single_cert_select",
            )
            c_info = cert_sal_map.get(chosen_cert_sal, {})
            _render_single_item_salary_split(c_info)
            st.caption("註：統計範圍限於美國有效年薪子集（7,635 筆）；最低／最高年薪易受單筆極端值拉扯，建議搭配 Q1～Q3 中段區間解讀。")
            st.divider()
            _render_top10_ranking_section(
                sal_map=cert_sal_map,
                domain_label="證照／框架",
                key_prefix="tab2_cert",
                label_formatter=_strip_cert_std_prefix,
            )
        else:
            st.warning("尚未找到 step3_enriched_it_jobs.csv，暫無法查詢單一證照／框架年薪子集統計。")

    else:
        if skill_sal_map:
            chosen_sk_sal = st.selectbox(
                "輸入關鍵字或點選單一技能（1,551 項可用，依英文字母排序）",
                options=skills_options,
                key="tab2_single_skill_select",
            )
            s_info = skill_sal_map.get(chosen_sk_sal, {})
            _render_single_item_salary_split(s_info)
            st.caption("註：統計範圍限於美國有效年薪子集（7,635 筆）；最低／最高年薪易受單筆極端值拉扯，建議搭配 Q1～Q3 中段區間解讀。")
            st.divider()
            _render_top10_ranking_section(
                sal_map=skill_sal_map,
                domain_label="技能",
                key_prefix="tab2_skill",
                label_formatter=str,
            )
        else:
            st.warning("尚未找到 step3_enriched_it_jobs.csv，暫無法查詢單一技能年薪子集統計。")

    st.divider()

    # --- 二、Plotly 互動式年薪分佈盒鬚圖（僅呈現整體分佈） ---
    st.markdown('<div class="section-title">二、 6 大職務家族美國年薪分佈對比（互動式盒鬚圖）</div>', unsafe_allow_html=True)
    df_box = load_us_salary_raw_for_boxplot(ENRICHED_FILE, SPLIT_MAP_FILE)
    if not df_box.empty:
        fam_order = sorted(df_box["job_family"].unique().tolist())
        fig_box = px.box(
            df_box,
            x="job_family",
            y="salary_usd_est",
            color="job_family",
            category_orders={"job_family": fam_order},
            points="outliers",
            labels={"job_family": "職務家族", "salary_usd_est": "年薪 (USD)"},
        )
        fig_box.update_traces(hovertemplate=None, hoverinfo="y")
        fig_box.update_layout(
            showlegend=False,
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            height=430,
            margin=dict(l=20, r=20, t=25, b=20),
            yaxis=dict(tickprefix="$", tickformat=",.0f", gridcolor="rgba(148,163,184,0.18)"),
            xaxis=dict(title=""),
        )
        st.plotly_chart(fig_box, use_container_width=True)
        st.caption("互動提示：依中位數年薪由高至低排序；滑鼠移至箱體可檢視 Q1／中位數／Q3 與上下須值。")
    else:
        st.info("尚未載入美國有效年薪原始子集，暫無法繪製盒鬚圖。")

    st.divider()

    # --- 三、Ridge 迴歸：證照與技能「控制後年薪溢價」分析（僅正向 Top 10） ---
    st.markdown('<div class="section-title">三、 Ridge 迴歸：證照與技能「控制後年薪溢價」分析（正向 Top 10）</div>', unsafe_allow_html=True)
    df_ridge, ridge_metrics = load_ridge_salary_artifacts()
    if not df_ridge.empty and ridge_metrics:
        rm1, rm2, rm3, rm4 = st.columns(4)
        rm1.metric("5-Fold CV R²", f"{ridge_metrics.get('cv_r2', 0):.4f}")
        rm2.metric("5-Fold CV MAE", f"${ridge_metrics.get('cv_mae_usd', 0):,.0f}")
        rm3.metric("最佳正則化 α", f"{ridge_metrics.get('best_alpha', 0):.0f}")
        rm4.metric("基準截距年薪", f"${ridge_metrics.get('intercept_usd', 0):,.0f}")

        st.caption(
            f"說明：於美國有效年薪子集（n = {ridge_metrics.get('n_samples', 0):,}）上控制 6 大職務家族後，以 RidgeCV 估計 "
            f"{ridge_metrics.get('n_certs_used', 0)} 項證照／框架與 {ridge_metrics.get('n_skills_used', 0)} 項實務技能對年薪的邊際影響；下方聚焦呈現正向溢價 Top 10。"
        )

        ridge_filter = st.radio(
            "選擇檢視特徵類別",
            options=["證照／管理框架", "實務技能"],
            horizontal=True,
            key="tab4_ridge_filter",
        )
        target_type = "證照/管理框架" if ridge_filter == "證照／管理框架" else "實務技能"
        df_r_sub = (
            df_ridge[(df_ridge["feature_type"] == target_type) & (df_ridge["coef_usd"] > 0)]
            .head(10)
            .sort_values("coef_usd", ascending=True)
        )

        if not df_r_sub.empty:
            hover_txt = [
                f"{r['feature_label']} ({r['feature_type']})<br>控制後正向年薪溢價：+${r['coef_usd']:,.0f}<br>有效樣本數：n = {int(r['sample_count'])}"
                for _, r in df_r_sub.iterrows()
            ]
            fig_ridge = go.Figure(
                go.Bar(
                    x=df_r_sub["coef_usd"],
                    y=df_r_sub["feature_label"],
                    orientation="h",
                    marker_color="#10B981",
                    text=[f"+${v:,.0f}" for v in df_r_sub["coef_usd"]],
                    textposition="outside",
                    hovertext=hover_txt,
                    hoverinfo="text",
                )
            )
            fig_ridge.update_layout(
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                height=max(340, len(df_r_sub) * 34 + 80),
                margin=dict(l=20, r=80, t=20, b=20),
                xaxis=dict(
                    title="控制職務家族後之估計正向年薪溢價 (USD)",
                    tickprefix="$",
                    tickformat="+,.0f",
                    rangemode="tozero",
                    gridcolor="rgba(148,163,184,0.18)",
                ),
                yaxis=dict(title=""),
            )
            st.plotly_chart(fig_ridge, use_container_width=True)
        else:
            st.info("此類別目前無正向溢價特徵。")
    else:
        st.info("尚未找到 Ridge 迴歸薪資溢價工件，請先執行 `python run_step8_ridge_salary.py`。")

    st.write("")
    _render_glossary_expander(
        [
            ("美國有效年薪子集（n = 7,635）", "自 72,700 筆建模母體中篩選出具備明確美元年薪標示且排除極端異常值的美國職缺子集，專供薪資結構與技能溢價分析使用。"),
            ("Ridge 迴歸（L2 正則化線性迴歸）", "透過在損失函數加入權重平方和懲罰項，抑制多項技能高度共線造成係數震盪的線性迴歸模型；本頁籤在控制 6 大職務家族後，用以估計各項證照與技能對美國年薪的邊際增減（USD）。"),
            ("四分位數年薪（Q1 / Median / Q3）", "將有效年薪由低至高排序後切分為四等份：Q1 為第 25 百分位、Median 為第 50 百分位（中位數）、Q3 為第 75 百分位；相較平均數更能抵抗極端高薪或低薪干擾。"),
            ("樣本基準門檻（n ≥ 10）", "單一證照或技能在年薪子集中的統計樣本數若少於 10 筆，易受個別極端職缺拉扯，故排行榜預設以 n ≥ 10 作為穩健參考門檻。"),
        ],
        key_suffix="tab4_glossary",
        unique_id=22,
    )

# === FILE: llm_advisor.py ===
import os
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from typing import Dict, List, Optional, Tuple

try:
    from google import genai
    from google.genai import types
except Exception:  # pragma: no cover
    genai = None
    types = None


AVAILABLE_MODELS: List[str] = [
    "gemini-3.8-flash",
    "gemini-3.7-flash",
    "gemini-3.5-flash",
    "gemini-2.5-pro",
]

DEFAULT_FALLBACK_ORDER: List[str] = [
    "gemini-3.8-flash",
    "gemini-3.7-flash",
    "gemini-3.5-flash",
    "gemini-2.5-pro",
]


def resolve_api_key(ui_api_key: str = "") -> Tuple[str, str]:
    """解析 API Key 來源：優先使用手動輸入，其次系統環境變數 GEMINI_API_KEY / GOOGLE_API_KEY。"""
    cleaned_ui = (ui_api_key or "").strip()
    if cleaned_ui:
        return cleaned_ui, "手動輸入"

    for env_name in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        env_key = (os.environ.get(env_name) or "").strip()
        if env_key:
            return env_key, "系統環境變數"

    return "", "未設定"


def test_api_key(ui_api_key: str = "", timeout_sec: float = 6.0) -> Tuple[bool, str]:
    """以極輕量請求驗證金鑰有效性（不消耗生成配額，且不受單一模型 503 影響）。"""
    api_key, key_source = resolve_api_key(ui_api_key)
    if genai is None:
        return False, "未安裝 google-genai 套件，無法連線驗證。"
    if not api_key:
        return False, "尚未偵測到金鑰，請先貼上金鑰後點擊「套用並測試金鑰」。"

    def _ping():
        client = genai.Client(api_key=api_key)
        next(iter(client.models.list()), None)
        return True

    executor = ThreadPoolExecutor(max_workers=1)
    future = executor.submit(_ping)
    try:
        future.result(timeout=timeout_sec)
        return True, f"金鑰有效，連線正常（{key_source}）。"
    except FuturesTimeoutError:
        return False, f"連線驗證逾時（>{timeout_sec:.0f} 秒），請檢查網路狀態。"
    except Exception as exc:
        msg = str(exc)
        if "API_KEY_INVALID" in msg.upper() or "400" in msg or "403" in msg:
            return False, "金鑰無效或無權限，請確認是否貼錯或有多餘空白。"
        return False, f"驗證失敗：{msg[:120]}"
    finally:
        executor.shutdown(wait=False, cancel_futures=True)


def _build_model_queue(primary_model: str) -> List[str]:
    """建立主模型優先、其餘可用模型依序備援的清單（去重保序）。"""
    chosen = (primary_model or "").strip()
    queue: List[str] = []
    if chosen:
        queue.append(chosen)
    for m in DEFAULT_FALLBACK_ORDER:
        if m not in queue:
            queue.append(m)
    return queue


def _format_prompt(
    selected_certs_stds: List[str],
    selected_skills: List[str],
    rankings: List[Dict],
    top_features_by_family: Dict[str, List[Dict]],
    salary_summary: Optional[Dict] = None,
) -> str:
    top_1 = rankings[0] if rankings else {}
    top_2 = rankings[1] if len(rankings) > 1 else {}

    top_1_name = top_1.get("job_family", "未提供")
    top_1_prob = top_1.get("probability", 0.0)
    top_2_name = top_2.get("job_family", "未提供")
    top_2_prob = top_2.get("probability", 0.0)

    certs_text = "、".join(selected_certs_stds) if selected_certs_stds else "無"
    skills_text = "、".join(selected_skills) if selected_skills else "無"

    feat_items = top_features_by_family.get(top_1_name, [])
    feat_names = [
        str(item.get("feature", "")).strip()
        for item in feat_items
        if isinstance(item, dict) and item.get("feature")
    ]
    feat_text = "、".join(feat_names[:6]) if feat_names else "依實際 Job Description 補充"

    salary_text = "未提供"
    if isinstance(salary_summary, dict) and salary_summary:
        med = salary_summary.get("median_usd")
        n_cnt = salary_summary.get("sample_count")
        if med is not None and n_cnt is not None:
            salary_text = f"美國有效樣本 {n_cnt:,} 筆，年薪中位數約 ${med:,.0f} USD"

    return f"""
你是一位客觀、務實的職涯與技術架構分析顧問。請依據以下模型預測與背景條件，產出精簡的繁體中文建議（總字數控制在 350 字內），避免空泛套話，並提醒實際應徵須對照目標職缺說明書（Job Description）：

- 最高適配職務家族：{top_1_name}（預測機率 {top_1_prob * 100:.1f}%）
- 次要候選職務家族：{top_2_name}（預測機率 {top_2_prob * 100:.1f}%）
- 已勾選客觀認證（證照／框架）：{certs_text}
- 已勾選能力條件（技能）：{skills_text}
- 最高適配家族高權重特徵參考：{feat_text}
- 薪資參考摘要：{salary_text}

請嚴格使用以下兩個 Markdown 三級標題（標題獨立成行，下方用條列輸出）：
### 適配度解析
（說明最高適配與次要候選家族的切入邏輯與優勢）

### 補強與行動建議
（列出 2～3 項可補強的關鍵技能／實務作品方向，並提醒對照目標職缺說明書（Job Description）做差異盤點）
""".strip()


def _mask_secret(text: str, secret: str) -> str:
    if secret and secret in text:
        return text.replace(secret, "***API_KEY***")
    return text


def _classify_error_tag(err_text: str) -> str:
    up = err_text.upper()
    if "逾時" in err_text or "TIMEOUT" in up:
        return "逾時"
    if "503" in up or "UNAVAILABLE" in up:
        return "503高負載"
    if "429" in up or "RESOURCE_EXHAUSTED" in up:
        return "429配額上限"
    if "404" in up or "NOT_FOUND" in up:
        return "404模型停用"
    if "400" in up or "403" in up or "API_KEY_INVALID" in up:
        return "金鑰無效"
    if "空白" in err_text:
        return "回傳空白"
    return "異常"


def _generate_offline_fallback(
    selected_certs_stds: List[str],
    selected_skills: List[str],
    rankings: List[Dict],
    top_features_by_family: Dict[str, List[Dict]],
    errors_log: List[str],
    attempt_tags: Optional[List[str]] = None,
    api_key_to_mask: str = "",
) -> Dict[str, str]:
    top_1 = rankings[0] if rankings else {}
    top_2 = rankings[1] if len(rankings) > 1 else {}

    top_1_name = top_1.get("job_family", "尚未產出預測")
    top_1_prob = top_1.get("probability", 0.0)
    top_2_name = top_2.get("job_family", "無")
    top_2_prob = top_2.get("probability", 0.0)

    clean_certs = [
        c[5:] if c.startswith("cert_") else (c[4:] if c.startswith("std_") else c)
        for c in selected_certs_stds
    ]
    certs_text = "、".join(clean_certs) if clean_certs else "無"
    skills_text = "、".join(selected_skills) if selected_skills else "無"

    feat_items = top_features_by_family.get(top_1_name, [])
    feat_names = []
    for item in feat_items:
        if isinstance(item, dict) and item.get("feature"):
            f_str = str(item.get("feature", "")).strip()
            for prefix in ("skill:", "cert_", "std_"):
                if f_str.startswith(prefix):
                    f_str = f_str[len(prefix):]
                    break
            feat_names.append(f_str)
    feat_text = "、".join(feat_names[:5]) if feat_names else "依實際 Job Description 補充"

    analysis_md = f"""
### 適配度解析（離線結構化模板模式）

* **最高適配職務家族**：`{top_1_name}`（模型預測機率 `{top_1_prob * 100:.1f}%`）
* **次要候選方向**：`{top_2_name}`（`{top_2_prob * 100:.1f}%`），建議可一併對照角色重疊度。
* **已勾選客觀認證（證照／框架）**：`{certs_text}`
* **已勾選能力條件（技能）**：`{skills_text}`
""".strip()

    advice_md = f"""
### 補強與行動建議

* **該職務家族代表性高權重特徵參考**：`{feat_text}`（僅供方向對照，實際應徵仍需依目標職缺說明書（Job Description）調整）。
* **建議做法**：先盤點既有證照／合規框架與實務專案成果的對應關係，再針對目標職缺說明書（Job Description）缺少的關鍵技能安排階段性學習與作品呈現。
""".strip()

    full_md = f"{analysis_md}\n\n{advice_md}"
    masked_logs = [_mask_secret(e, api_key_to_mask) for e in errors_log]

    if attempt_tags:
        reason_summary = "嘗試順序：" + " → ".join(attempt_tags)
    elif masked_logs:
        reason_summary = "；".join(masked_logs)
    else:
        reason_summary = "未取得雲端 API 回應"

    return {
        "mode_label": "離線結構化模板模式",
        "content": full_md,
        "mode": "離線結構化模板模式",
        "model_used": "離線模板",
        "key_source": "未啟用雲端呼叫",
        "fallback_reason": reason_summary,
        "fallback_details": "\n".join(f"- {line}" for line in masked_logs),
        "markdown": full_md,
    }


def _call_model_with_timeout(client, candidate_model: str, prompt: str, timeout_sec: float):
    """使用非阻塞執行緒池執行單次模型請求，並限制輸出上限以加快回應速度。"""
    gen_config = (
        types.GenerateContentConfig(max_output_tokens=2048, temperature=0.4)
        if types is not None
        else None
    )

    def _invoke():
        if gen_config is not None:
            return client.models.generate_content(
                model=candidate_model,
                contents=prompt,
                config=gen_config,
            )
        return client.models.generate_content(
            model=candidate_model,
            contents=prompt,
        )

    executor = ThreadPoolExecutor(max_workers=1)
    future = executor.submit(_invoke)
    try:
        return future.result(timeout=timeout_sec)
    finally:
        executor.shutdown(wait=False, cancel_futures=True)


def generate_career_advice(
    selected_certs_stds: List[str],
    selected_skills: List[str],
    rankings: List[Dict],
    top_features_by_family: Dict[str, List[Dict]],
    salary_summary: Optional[Dict] = None,
    ui_api_key: str = "",
    model_name: str = "gemini-3.8-flash",
    force_offline: bool = False,
    total_timeout_sec: float = 30.0,
    per_call_timeout_sec: float = 12.0,
) -> Dict[str, str]:
    """
    產出職涯適配度解析與行動建議。
    遇錯或逾時直接切換下一個備援模型（單次 12 秒 / 整體 30 秒）；
    若所有雲端模型皆失敗、逾時或無金鑰，自動退回離線結構化模板模式。
    """
    errors_log: List[str] = []

    if force_offline:
        errors_log.append("使用者手動選擇強制離線模式")
        return _generate_offline_fallback(
            selected_certs_stds=selected_certs_stds,
            selected_skills=selected_skills,
            rankings=rankings,
            top_features_by_family=top_features_by_family,
            errors_log=errors_log,
        )

    api_key, key_source = resolve_api_key(ui_api_key)

    if genai is None or not api_key:
        if genai is None:
            errors_log.append("未安裝 google-genai 套件")
        if not api_key:
            errors_log.append("未偵測到可用的 GEMINI_API_KEY")
        return _generate_offline_fallback(
            selected_certs_stds=selected_certs_stds,
            selected_skills=selected_skills,
            rankings=rankings,
            top_features_by_family=top_features_by_family,
            errors_log=errors_log,
        )

    prompt = _format_prompt(
        selected_certs_stds=selected_certs_stds,
        selected_skills=selected_skills,
        rankings=rankings,
        top_features_by_family=top_features_by_family,
        salary_summary=salary_summary,
    )

    model_queue = _build_model_queue(model_name)

    try:
        client = genai.Client(api_key=api_key)
    except Exception as exc:
        errors_log.append(f"初始化 Gemini Client 失敗：{exc}")
        return _generate_offline_fallback(
            selected_certs_stds=selected_certs_stds,
            selected_skills=selected_skills,
            rankings=rankings,
            top_features_by_family=top_features_by_family,
            errors_log=errors_log,
        )

    deadline = time.monotonic() + total_timeout_sec
    attempt_tags: List[str] = []

    for candidate_model in model_queue:
        remaining = deadline - time.monotonic()
        if remaining <= 1.5:
            errors_log.append(f"已達整體雲端等待上限（{total_timeout_sec:.0f} 秒），自動切回離線模板")
            attempt_tags.append(f"達總上限({total_timeout_sec:.0f}s)")
            break

        call_timeout = min(per_call_timeout_sec, remaining)
        try:
            response = _call_model_with_timeout(
                client=client,
                candidate_model=candidate_model,
                prompt=prompt,
                timeout_sec=call_timeout,
            )
            text = (getattr(response, "text", None) or "").strip()
            if text:
                fallback_note = ""
                if candidate_model != model_name or len(errors_log) > 0:
                    fallback_note = (
                        f"\n\n> *備援路由說明：原請求模型 `{model_name}` 遇到暫時性限制或不可用，已自動切換至 `{candidate_model}` 完成生成。*"
                    )
                final_md = f"{text}{fallback_note}"
                return {
                    "mode_label": f"引用 Gemini API 雲端模式（{candidate_model}）",
                    "content": final_md,
                    "mode": "引用 Gemini API 雲端模式",
                    "model_used": candidate_model,
                    "key_source": key_source,
                    "fallback_reason": " → ".join(attempt_tags) if attempt_tags else "",
                    "fallback_details": "\n".join(f"- {_mask_secret(e, api_key)}" for e in errors_log),
                    "markdown": final_md,
                }
            errors_log.append(f"{candidate_model} 回傳空白內容")
            attempt_tags.append(f"{candidate_model}(回傳空白)")
        except FuturesTimeoutError:
            errors_log.append(f"{candidate_model} 逾時（>{call_timeout:.1f} 秒）")
            attempt_tags.append(f"{candidate_model}(逾時)")
        except Exception as exc:
            err_str = str(exc)
            errors_log.append(f"{candidate_model}：{err_str}")
            attempt_tags.append(f"{candidate_model}({_classify_error_tag(err_str)})")

    return _generate_offline_fallback(
        selected_certs_stds=selected_certs_stds,
        selected_skills=selected_skills,
        rankings=rankings,
        top_features_by_family=top_features_by_family,
        errors_log=errors_log,
        attempt_tags=attempt_tags,
        api_key_to_mask=api_key,
    )


# === FILE: predictor_engine.py ===
import os
import sys
import joblib
import pandas as pd

def split_skills(text):
    if not text:
        return []
    return [t.strip() for t in str(text).split(',') if t.strip()]

class JobFamilyPredictor:
    def __init__(self, pkl_path):
        # 確保反序列化時無論當初從 __main__ 或其他模組儲存皆可找到 split_skills
        main_mod = sys.modules.get('__main__')
        if main_mod is not None and not hasattr(main_mod, 'split_skills'):
            setattr(main_mod, 'split_skills', split_skills)

        bundle = joblib.load(pkl_path)
        self.pipeline = bundle['pipeline']
        self.model_name = bundle['model_name']
        self.C = bundle['C']
        self.min_df = bundle['min_df']
        self.active_45_cols = bundle['active_45_cols']
        self.dropped_zero_cols = bundle.get('dropped_zero_cols', [])
        self.classes = bundle['classes']

    def predict(self, selected_certs_stds, selected_skills):
        row = {'job_skills_pure': ', '.join(selected_skills)}
        selected_set = set(selected_certs_stds)
        for col in self.active_45_cols:
            row[col] = 1 if col in selected_set else 0

        df_in = pd.DataFrame([row])[['job_skills_pure'] + self.active_45_cols]
        probas = self.pipeline.predict_proba(df_in)[0]
        pred_label = self.classes[int(probas.argmax())]

        ranked = sorted(
            [{'job_family': cls, 'probability': float(p)} for cls, p in zip(self.classes, probas)],
            key=lambda x: x['probability'],
            reverse=True
        )
        return {
            'top_job_family': pred_label,
            'rankings': ranked
        }

# === FILE: step8_ui_catalog.json ===
{
  "certs_and_stds_priority": [
    "cert_PMP",
    "cert_CAPM",
    "cert_PMI_ACP",
    "cert_PgMP_PfMP",
    "cert_CSM_PSM",
    "cert_CSPO",
    "cert_CISSP",
    "cert_CISM",
    "cert_CISA",
    "cert_CompTIA_SecPlus",
    "cert_CompTIA_CySAPlus",
    "cert_CompTIA_CASPPlus",
    "cert_SSCP",
    "cert_CEH",
    "cert_CCSP",
    "cert_OSCP",
    "cert_CRISC",
    "cert_GIAC_GSEC",
    "cert_CIPP_CIPM_CIPT",
    "cert_AWS",
    "cert_Azure",
    "cert_GCP",
    "cert_CCNA",
    "cert_CCNP",
    "cert_CCIE",
    "cert_MCSE_MCSA",
    "cert_CompTIA_NetPlus",
    "cert_CompTIA_APlus",
    "cert_CompTIA_CloudPlus",
    "cert_CompTIA_LinuxPlus",
    "cert_CKA_K8s",
    "cert_VMware_VCP",
    "cert_RHCE_RHCSA",
    "cert_Data_BI",
    "cert_Salesforce",
    "cert_SAP",
    "std_ITIL",
    "std_NIST",
    "std_Six_Sigma",
    "std_ISO_27001",
    "std_SAFe",
    "std_TOGAF",
    "std_PRINCE2",
    "std_COBIT"
  ],
  "dropped_zero_cols_notice": [
    "std_ISO_42001"
  ],
  "skills_supporting": [
    ".net",
    ".net core",
    ".net framework",
    "2+ years of experience in agile practices",
    "401(k)",
    "401(k) plan",
    "401k",
    "5+ years of experience",
    "a/b testing",
    "abap",
    "ability to meet deadlines",
    "ability to travel",
    "ability to work in a fastpaced environment",
    "ability to work independently",
    "ability to work independently and as part of a team",
    "ability to work under pressure",
    "academic success",
    "acas",
    "acceptance criteria",
    "access",
    "access control",
    "access management",
    "accessibility",
    "account management",
    "accountability",
    "accounting",
    "accounts payable",
    "accounts receivable",
    "accuracy",
    "active directory",
    "active directory federation services",
    "active listening",
    "ad trusts",
    "adaptability",
    "administration",
    "adobe creative suite",
    "advanced analytics",
    "advanced degree",
    "aerospace",
    "aerospace engineering",
    "affirmative action",
    "agile",
    "agile development",
    "agile development methodologies",
    "agile engineering practices",
    "agile environment",
    "agile practices",
    "agile project management",
    "agile software development",
    "ai/ml",
    "airflow",
    "ajax",
    "alerting",
    "algorithm development",
    "algorithms",
    "alteryx",
    "analysis",
    "analytical",
    "analytical skills",
    "analytical thinking",
    "analytics",
    "android",
    "angular",
    "angular js",
    "angularjs",
    "annual leave",
    "ansible",
    "antivirus",
    "apache",
    "apache airflow",
    "apache kafka",
    "apache spark",
    "apex",
    "api",
    "api design",
    "api development",
    "api gateway",
    "api integration",
    "api management",
    "api security",
    "apis",
    "application architecture",
    "application design",
    "application development",
    "application security",
    "application support",
    "applications",
    "applied mathematics",
    "architecture",
    "architecture design",
    "arm",
    "artifactory",
    "artificial intelligence",
    "artificial intelligence (ai)",
    "as is analysis",
    "asana",
    "asp.net",
    "asp.net mvc",
    "asset management",
    "atlassian",
    "attention to detail",
    "audit",
    "auditing",
    "audits",
    "authentication",
    "authorization",
    "autocad",
    "automated testing",
    "automation",
    "automation testing",
    "automation tools",
    "autonomy",
    "availability",
    "aws",
    "aws lambda",
    "azure",
    "azure active directory",
    "azure active directory connect",
    "azure data factory",
    "azure devops",
    "azure functions",
    "azure sql",
    "bachelor's degree in computer science",
    "bachelor's degree in computer science or related field",
    "bachelor's degree in engineering",
    "bachelor's in computer science",
    "bachelor’s degree",
    "backend development",
    "backend engineering",
    "background check",
    "background investigation",
    "backup",
    "backup and recovery",
    "bamboo",
    "banking",
    "bash",
    "bash scripting",
    "bdd",
    "benefits",
    "best practices",
    "bgp",
    "big data",
    "big data technologies",
    "bigquery",
    "bind",
    "bip output",
    "bitbucket",
    "blockchain",
    "bootstrap",
    "budget management",
    "budgeting",
    "build processes",
    "business",
    "business acumen",
    "business administration",
    "business analysis",
    "business analyst",
    "business analytics",
    "business case development",
    "business cases",
    "business continuity",
    "business development",
    "business intelligence",
    "business intelligence (bi)",
    "business management",
    "business needs",
    "business objectives",
    "business process analysis",
    "business process improvement",
    "business process management",
    "business process mapping",
    "business process reengineering",
    "business processes",
    "business requirements",
    "business requirements analysis",
    "business requirements gathering",
    "business rules",
    "business strategy",
    "business systems analysis",
    "business systems analyst",
    "c",
    "c programming",
    "c#",
    "c++",
    "c/c++",
    "caching",
    "cad",
    "calibration",
    "cameo",
    "can",
    "capacity planning",
    "career development",
    "case management",
    "cassandra",
    "change control",
    "change management",
    "chef",
    "chemistry",
    "ci/cd pipelines",
    "ci/cd tools",
    "cicd",
    "cics",
    "circleci",
    "cisco",
    "cisco routers",
    "cisco switches",
    "citrix",
    "civil engineering",
    "clean code",
    "client management",
    "client relations",
    "client relationship management",
    "client service",
    "cloud",
    "cloud access control",
    "cloud architecture",
    "cloud computing",
    "cloud engineering",
    "cloud environments",
    "cloud infrastructure",
    "cloud migration",
    "cloud platforms",
    "cloud security",
    "cloud service technologies",
    "cloud services",
    "cloud solutions",
    "cloud technologies",
    "cloudbased solutions",
    "cloudformation",
    "cloudwatch",
    "clustering",
    "coaching",
    "cobol",
    "code quality",
    "code review",
    "code reviews",
    "coding",
    "coding standards",
    "cognos",
    "collaboration",
    "collaboration skills",
    "collaborative",
    "commissioning",
    "communication",
    "communication protocols",
    "communications",
    "compensation",
    "competitive analysis",
    "competitive salary",
    "compliance",
    "computer engineering",
    "computer hardware",
    "computer information systems",
    "computer installation",
    "computer programming",
    "computer science",
    "computer science degree",
    "computer skills",
    "computer systems",
    "computer systems concepts",
    "computer vision",
    "conceptual thinking",
    "concurrency",
    "confidentiality",
    "configuration",
    "configuration management",
    "configuration management tools",
    "conflict management",
    "conflict resolution",
    "confluence",
    "construction",
    "consulting",
    "container orchestration",
    "container orchestration services",
    "container services",
    "containerization",
    "containers",
    "continuous delivery",
    "continuous deployment",
    "continuous improvement",
    "continuous learning",
    "contract management",
    "contract negotiation",
    "control systems",
    "controls",
    "coordination",
    "cost analysis",
    "cost control",
    "cost estimation",
    "cost management",
    "cost reduction",
    "costbenefit analysis",
    "covid19 vaccination",
    "cpa",
    "creative thinking",
    "creativity",
    "critical thinking",
    "critical thinking skills",
    "crm",
    "crossfunctional collaboration",
    "crossfunctional teams",
    "cryptography",
    "crystal reports",
    "css",
    "css3",
    "cucumber",
    "cuda",
    "curiosity",
    "curriculum development",
    "customer engagement",
    "customer experience",
    "customer focus",
    "customer relations",
    "customer relationship management",
    "customer satisfaction",
    "customer service",
    "customer service skills",
    "customer support",
    "cybersecurity",
    "cybersecurity governance",
    "cypress",
    "dashboards",
    "data",
    "data accuracy",
    "data acquisition",
    "data analysis",
    "data architecture",
    "data center",
    "data center operations",
    "data cleaning",
    "data cleansing",
    "data collection",
    "data conversion",
    "data engineering",
    "data entry",
    "data ethics",
    "data extraction",
    "data extracts",
    "data gathering",
    "data governance",
    "data infrastructure",
    "data ingestion",
    "data integration",
    "data integrity",
    "data interpretation",
    "data lake",
    "data lakes",
    "data lineage",
    "data loading",
    "data management",
    "data manipulation",
    "data mapping",
    "data migration",
    "data mining",
    "data modeling",
    "data modelling",
    "data models",
    "data pipelines",
    "data preparation",
    "data presentation",
    "data privacy",
    "data processing",
    "data profiling",
    "data protection",
    "data quality",
    "data quality management",
    "data reporting",
    "data representation",
    "data science",
    "data security",
    "data standards",
    "data storage",
    "data strategy",
    "data streaming",
    "data structures",
    "data transformation",
    "data validation",
    "data visualization",
    "data visualization tools",
    "data warehouse",
    "data warehouses",
    "data warehousing",
    "database",
    "database administration",
    "database architecture",
    "database design",
    "database development",
    "database management",
    "database management systems",
    "database security",
    "database systems",
    "database technologies",
    "databases",
    "databricks",
    "datadog",
    "datadriven decision making",
    "datadriven decisionmaking",
    "datadriven insights",
    "dataintensive solutions",
    "dax",
    "db2",
    "dbt",
    "deadline management",
    "deadlines",
    "debugging",
    "decision making",
    "decisionmaking",
    "decisionmaking skills",
    "deep learning",
    "defect tracking",
    "delegation",
    "delivery",
    "demand planning",
    "dental",
    "dental benefits",
    "dental insurance",
    "deployment",
    "design",
    "design patterns",
    "design reviews",
    "design skills",
    "design thinking",
    "designing",
    "desktop support",
    "detail orientation",
    "detail oriented",
    "detailoriented",
    "development",
    "devops",
    "devsecops",
    "dhcp",
    "digital marketing",
    "digital product management",
    "digital transformation",
    "disability insurance",
    "disaster recovery",
    "distributed computing",
    "distributed microservices",
    "distributed systems",
    "distribution",
    "diversity",
    "diversity and inclusion",
    "django",
    "dns",
    "docker",
    "documentation",
    "documentation skills",
    "dod",
    "dod secret clearance",
    "dod secret security clearance",
    "domain driven design",
    "doors",
    "driver's license",
    "dynamodb",
    "e1 batch application",
    "e1 interactive applications",
    "earned value management",
    "ec2",
    "eclipse",
    "ecommerce",
    "economics",
    "ecs",
    "edi",
    "education",
    "effective communication",
    "efficiency",
    "eigrp",
    "eks",
    "elasticsearch",
    "electrical",
    "electrical engineering",
    "electronics",
    "eligibility to work in the u.s. without visa sponsorship",
    "email",
    "embedded software",
    "embedded software development",
    "embedded systems",
    "emerging technologies",
    "emotional intelligence",
    "empathy",
    "employee assistance program",
    "emr",
    "encryption",
    "endpoint security",
    "enduser training",
    "engineering",
    "engineering degree",
    "engineering management",
    "english",
    "english fluency",
    "english proficiency",
    "enterprise applications",
    "enterprise architecture",
    "entity framework",
    "equal employment opportunity",
    "equal opportunity",
    "equal opportunity employer",
    "equity",
    "erp",
    "erp implementation",
    "erp systems",
    "escalation",
    "estimating",
    "estimation",
    "ethernet",
    "ethics",
    "etl",
    "etl processes",
    "etl tools",
    "evaluation",
    "eventdriven architecture",
    "everify",
    "excel",
    "excellent communication skills",
    "exchange",
    "execution",
    "experience",
    "experimentation",
    "f5",
    "facilitation",
    "fastpaced environment",
    "feasibility analysis",
    "feasibility studies",
    "feature engineering",
    "feedback",
    "figma",
    "finance",
    "financial analysis",
    "financial management",
    "financial modeling",
    "financial planning",
    "financial reporting",
    "financial services",
    "financial services industry",
    "fintech",
    "firewall",
    "firewalls",
    "firmware",
    "fisma",
    "flask",
    "flexibility",
    "flexible",
    "flexible hours",
    "flexible spending accounts",
    "flink",
    "food safety",
    "forecasting",
    "fortinet",
    "fpga",
    "frameworks",
    "fraud detection",
    "french",
    "frontend development",
    "full stack development",
    "full stack systems",
    "fullstack development",
    "functional analysis",
    "functional design",
    "functional programming",
    "functional requirements",
    "functional specifications",
    "functional testing",
    "functions",
    "gap analysis",
    "gcp",
    "gdpr",
    "ged",
    "generative ai",
    "gis",
    "git",
    "github",
    "github actions",
    "gitlab",
    "glue",
    "gmp",
    "go",
    "goal setting",
    "golang",
    "google analytics",
    "google suite",
    "governance",
    "gradle",
    "graduate degree",
    "grafana",
    "graphic design",
    "graphql",
    "groovy",
    "group policy",
    "grpc",
    "guidance",
    "gurobi",
    "haccp",
    "hadoop",
    "handson experience",
    "hardware",
    "hardware design",
    "hardware development",
    "hardware engineering",
    "hardware installation",
    "hardware maintenance",
    "hardware troubleshooting",
    "hbase",
    "health benefits",
    "health insurance",
    "healthcare",
    "helm",
    "help desk",
    "hibernate",
    "high availability",
    "high school diploma or ged",
    "hipaa",
    "hiring",
    "hive",
    "holidays",
    "html",
    "html/css",
    "html5",
    "http",
    "human resources",
    "hybrid work",
    "hybrid working",
    "hyperv",
    "hypothesis testing",
    "i2c",
    "iaas",
    "iac",
    "iam",
    "identity and access management",
    "identity management",
    "ids/ips",
    "iis",
    "image processing",
    "implementation",
    "incident management",
    "incident response",
    "inclusion",
    "independence",
    "independent work",
    "industry best practices",
    "industry knowledge",
    "industry standards",
    "industry trends",
    "influence",
    "influencing",
    "infoblox",
    "informatica",
    "information architecture",
    "information assurance",
    "information management",
    "information security",
    "information systems",
    "information technology",
    "infrastructure",
    "infrastructure as code",
    "infrastructure as code (iac)",
    "infrastructure design",
    "infrastructure management",
    "infrastructure security",
    "initiative",
    "innovation",
    "inspection",
    "installation",
    "instrumentation",
    "insurance",
    "integration",
    "integration projects",
    "integration testing",
    "integrity",
    "interaction design",
    "interfaces",
    "interoperability",
    "interpersonal communication",
    "interpersonal skills",
    "intrusion detection",
    "intune",
    "inventory",
    "inventory management",
    "invoicing",
    "ios",
    "iot",
    "ip protocols",
    "ipam",
    "ipsec",
    "ipsec vpn",
    "isis",
    "iso",
    "iso 9001",
    "issue management",
    "issue resolution",
    "it",
    "it architecture",
    "it experience",
    "it infrastructure",
    "it management",
    "it operations",
    "it project management",
    "it security",
    "it service management",
    "it support",
    "it systems",
    "itsm",
    "j2ee",
    "jama",
    "java",
    "javascript",
    "javascript frameworks",
    "jcl",
    "jdbc",
    "jde e1",
    "jenkins",
    "jest",
    "jira",
    "jquery",
    "json",
    "jsp",
    "juniper",
    "junit",
    "kafka",
    "kanban",
    "keras",
    "kerberos",
    "kibana",
    "kinesis",
    "knowledge management",
    "knowledge sharing",
    "knowledge transfer",
    "kotlin",
    "kpis",
    "kubernetes",
    "lambda",
    "lan",
    "lan/wan",
    "laravel",
    "ldap",
    "leadership",
    "leadership skills",
    "lean",
    "lean manufacturing",
    "learning",
    "learning agility",
    "liaison",
    "life insurance",
    "life sciences",
    "lifting",
    "linux",
    "linux administration",
    "linux os",
    "load balancers",
    "load balancing",
    "logging",
    "logistics",
    "looker",
    "mac",
    "mac os",
    "machine learning",
    "macos",
    "maintainability",
    "maintenance",
    "malware analysis",
    "managed services",
    "management",
    "management information systems",
    "manual testing",
    "manufacturing",
    "mapreduce",
    "market analysis",
    "market research",
    "marketing",
    "master data management",
    "math",
    "mathematics",
    "matlab",
    "maven",
    "mba",
    "mbse",
    "mechanical engineering",
    "medical",
    "medical insurance",
    "memory management",
    "mentoring",
    "mentorship",
    "methodologies",
    "metrics",
    "microcontrollers",
    "microservice architecture",
    "microservices",
    "microservices architecture",
    "microsoft",
    "microsoft 365",
    "microsoft access",
    "microsoft active directory",
    "microsoft excel",
    "microsoft exchange",
    "microsoft office",
    "microsoft powerpoint",
    "microsoft project",
    "microsoft sql server",
    "microsoft teams",
    "microsoft visio",
    "microsoft visual studio",
    "microsoft windows",
    "microsoft windows server",
    "microsoft word",
    "middleware",
    "migration",
    "mis",
    "mlops",
    "mobile development",
    "mockito",
    "model deployment",
    "modelbased systems engineering",
    "modeling",
    "mongo",
    "mongodb",
    "monitoring",
    "monitoring tools",
    "motivation",
    "mpls",
    "ms excel",
    "ms office",
    "ms office suite",
    "ms project",
    "ms sql",
    "ms sql server",
    "ms word",
    "mssql",
    "mulesoft",
    "multitasking",
    "multitasking skills",
    "multitenant infrastructure",
    "multithreaded programming",
    "multithreading",
    "mvc",
    "mysql",
    "natural language processing",
    "negotiation",
    "negotiation skills",
    "nessus",
    "network",
    "network administration",
    "network analysis",
    "network architecture",
    "network automation",
    "network configuration",
    "network deployment",
    "network design",
    "network engineering",
    "network implementation",
    "network infrastructure",
    "network maintenance",
    "network management",
    "network monitoring",
    "network operations",
    "network performance",
    "network protocols",
    "network scaling",
    "network security",
    "network support",
    "network troubleshooting",
    "networking",
    "networking concepts",
    "networking protocols",
    "networks",
    "neural networks",
    "new technologies",
    "next.js",
    "nexus",
    "nginx",
    "nlp",
    "node",
    "node.js",
    "nodejs",
    "nonfunctional requirements",
    "nosql",
    "nosql databases",
    "npm",
    "numpy",
    "o365",
    "oauth",
    "object oriented programming",
    "objectoriented design",
    "objectoriented programming",
    "observability",
    "offensive security",
    "office 365",
    "okta",
    "onboarding",
    "oncall support",
    "oop",
    "open source",
    "open source frameworks",
    "open source rdbms",
    "openshift",
    "operating systems",
    "operations",
    "operations management",
    "operations research",
    "optimization",
    "oracle",
    "oracle database",
    "oral and written communication",
    "oral communication",
    "orchestration",
    "organization",
    "organization skills",
    "organizational skills",
    "osi model",
    "ospf",
    "outlook",
    "ownership",
    "paas",
    "paid holidays",
    "paid parental leave",
    "paid time off",
    "pair programming",
    "palo alto",
    "pandas",
    "parental leave",
    "patch management",
    "patching",
    "payroll",
    "pci",
    "pcidss",
    "penetration testing",
    "people management",
    "peoplesoft",
    "performance",
    "performance analysis",
    "performance evaluation",
    "performance management",
    "performance metrics",
    "performance monitoring",
    "performance optimization",
    "performance testing",
    "performance tuning",
    "perl",
    "photoshop",
    "php",
    "physical demands",
    "physical requirements",
    "physical strength",
    "physics",
    "pig",
    "pivot tables",
    "pki",
    "pl/sql",
    "planning",
    "policies",
    "policies and procedures",
    "policy development",
    "polygraph",
    "portfolio management",
    "positive attitude",
    "postgres",
    "postgresql",
    "postman",
    "power apps",
    "power automate",
    "power bi",
    "power platform",
    "powerpoint",
    "powershell",
    "powershell scripting",
    "predictive analytics",
    "predictive modeling",
    "presentation",
    "presentation skills",
    "presentations",
    "pricing",
    "printers",
    "prioritization",
    "prioritization skills",
    "privacy",
    "problem management",
    "problem resolution",
    "problem solving",
    "problemsolving skills",
    "procedures",
    "process analysis",
    "process automation",
    "process development",
    "process documentation",
    "process improvement",
    "process management",
    "process mapping",
    "process optimization",
    "processes",
    "procurement",
    "product design",
    "product development",
    "product knowledge",
    "product lifecycle management",
    "product management",
    "product owner",
    "product ownership",
    "product roadmap",
    "product strategy",
    "production",
    "production support",
    "professional development",
    "professional success",
    "professionalism",
    "program development",
    "program management",
    "programming",
    "programming languages",
    "project coordination",
    "project delivery",
    "project documentation",
    "project execution",
    "project implementation",
    "project leadership",
    "project management",
    "project management experience",
    "project management methodologies",
    "project management skills",
    "project management software",
    "project management tools",
    "project planning",
    "project plans",
    "project reporting",
    "project scheduling",
    "project scope",
    "prometheus",
    "proposal development",
    "proposal writing",
    "protobuf",
    "protocols",
    "prototyping",
    "pto",
    "public cloud",
    "public health",
    "public speaking",
    "punctuality",
    "puppet",
    "purchasing",
    "pyspark",
    "python",
    "pytorch",
    "qa",
    "qlikview",
    "qos",
    "quality",
    "quality assurance",
    "quality control",
    "quality management",
    "quantitative analysis",
    "r",
    "r&d",
    "rabbitmq",
    "radius",
    "rdbms",
    "rds",
    "react",
    "react js",
    "react native",
    "react.js",
    "reactjs",
    "realtime data",
    "realtime operating systems",
    "realtime systems",
    "reasonable accommodation",
    "recommendation systems",
    "recommendations",
    "recruiting",
    "recruitment",
    "redis",
    "redshift",
    "redux",
    "refactoring",
    "regression testing",
    "regulated environment",
    "regulations",
    "regulatory compliance",
    "regulatory requirements",
    "relational database",
    "relational databases",
    "relationship building",
    "relationship management",
    "release management",
    "reliability",
    "relocation to madison wi",
    "remote work",
    "report generation",
    "report writing",
    "reporting",
    "reporting tools",
    "reports",
    "requirement gathering",
    "requirements",
    "requirements analysis",
    "requirements definition",
    "requirements development",
    "requirements documentation",
    "requirements elicitation",
    "requirements engineering",
    "requirements gathering",
    "requirements management",
    "research",
    "research and development",
    "research skills",
    "resilience",
    "resiliency",
    "resource allocation",
    "resource management",
    "resource planning",
    "resourcefulness",
    "responsive design",
    "rest",
    "rest api",
    "rest apis",
    "restful",
    "restful api",
    "restful apis",
    "restful services",
    "restful web services",
    "results orientation",
    "resume",
    "retail",
    "reverse engineering",
    "risk analysis",
    "risk assessment",
    "risk assessments",
    "risk identification",
    "risk management",
    "risk management framework",
    "risk management framework (rmf)",
    "risk mitigation",
    "rmf",
    "roadmaps",
    "robotics",
    "root cause analysis",
    "routers",
    "routing",
    "routing protocols",
    "rtos",
    "ruby",
    "ruby on rails",
    "rust",
    "s3",
    "saas",
    "safety",
    "sales",
    "salesforce",
    "saml",
    "san",
    "sap",
    "sap s/4hana",
    "sas",
    "sass",
    "scada",
    "scala",
    "scalability",
    "scalable systems",
    "scaling",
    "sccm",
    "schedule management",
    "scheduling",
    "science",
    "scikitlearn",
    "scope definition",
    "scope management",
    "scripting",
    "scripting languages",
    "scrum",
    "scrum master",
    "sdlc",
    "sdwan",
    "secret clearance",
    "secret security clearance",
    "security",
    "security & access control management",
    "security analysis",
    "security architecture",
    "security audits",
    "security awareness",
    "security best practices",
    "security clearance",
    "security compliance",
    "security concepts",
    "security controls",
    "security engineering",
    "security incidents",
    "security monitoring",
    "security operations",
    "security policies",
    "security procedures",
    "security protocols",
    "security risk assessments",
    "security standards",
    "security testing",
    "security tools",
    "segment routing",
    "selenium",
    "selfmotivated",
    "selfmotivation",
    "selfstarter",
    "sensors",
    "seo",
    "server administration",
    "server hardware",
    "server infrastructure",
    "server resource capacity management",
    "server/storage vmotion",
    "serverless",
    "servers",
    "service desk",
    "service now",
    "servicenow",
    "services",
    "sharepoint",
    "shell",
    "shell scripting",
    "shop floor management",
    "siem",
    "signal processing",
    "simulation",
    "simulink",
    "site reliability engineering",
    "sketch",
    "slack",
    "smartsheet",
    "snmp",
    "snowflake",
    "soa",
    "soap",
    "social media",
    "software",
    "software applications",
    "software architecture",
    "software configuration management",
    "software debugging",
    "software deployment",
    "software design",
    "software development",
    "software development life cycle",
    "software development life cycle (sdlc)",
    "software development lifecycle",
    "software development methodologies",
    "software documentation",
    "software engineer",
    "software engineering",
    "software implementation",
    "software installation",
    "software integration",
    "software maintenance",
    "software quality assurance",
    "software requirements",
    "software solutions",
    "software support",
    "software systems",
    "software testing",
    "software troubleshooting",
    "solarwinds",
    "solidworks",
    "solution architect",
    "solution architecture",
    "solution design",
    "solution development",
    "sonarqube",
    "sops",
    "source control",
    "source control management",
    "sox",
    "spark",
    "specialized experience",
    "specifications",
    "speech",
    "spi",
    "splunk",
    "spreadsheets",
    "spring",
    "spring boot",
    "spring framework",
    "springboot",
    "sprint planning",
    "spss",
    "sql",
    "sql databases",
    "sql queries",
    "sql server",
    "sqs",
    "sre",
    "ssis",
    "ssl",
    "sso",
    "ssrs",
    "stakeholder collaboration",
    "stakeholder communication",
    "stakeholder engagement",
    "stakeholder management",
    "standard operating procedures",
    "standards",
    "statistical analysis",
    "statistical methods",
    "statistical modeling",
    "statistical techniques",
    "statistics",
    "status reporting",
    "stem",
    "stem degree",
    "storage",
    "storage services",
    "stored procedures",
    "storm",
    "storytelling",
    "strategic planning",
    "strategic thinking",
    "strategy",
    "stress management",
    "strong analytical skills",
    "strong communication skills",
    "strong work ethic",
    "subversion",
    "supervision",
    "supervisory experience",
    "supplier management",
    "supply chain",
    "supply chain management",
    "support",
    "sustainability",
    "svn",
    "swagger",
    "swift",
    "switches",
    "switching",
    "symfony",
    "sysml",
    "system administration",
    "system analysis",
    "system architecture",
    "system configuration",
    "system design",
    "system development",
    "system documentation",
    "system engineering",
    "system implementation",
    "system integration",
    "system maintenance",
    "system monitoring",
    "system performance",
    "system requirements",
    "system security",
    "system testing",
    "system troubleshooting",
    "system tuning",
    "system upgrades",
    "systems",
    "systems administration",
    "systems analysis",
    "systems architecture",
    "systems design",
    "systems engineering",
    "systems integration",
    "systems programming",
    "systems security",
    "tableau",
    "task management",
    "tcp",
    "tcp/ip",
    "tdd",
    "teaching",
    "team building",
    "team collaboration",
    "team development",
    "team environment",
    "team lead",
    "team leadership",
    "team management",
    "team player",
    "teamcity",
    "teams",
    "teamwork",
    "teamwork skills",
    "technical analysis",
    "technical architecture",
    "technical communication",
    "technical design",
    "technical documentation",
    "technical expertise",
    "technical guidance",
    "technical knowledge",
    "technical leadership",
    "technical management",
    "technical program management",
    "technical project management",
    "technical requirements",
    "technical skills",
    "technical solutions",
    "technical specifications",
    "technical support",
    "technical training",
    "technical writing",
    "technologies",
    "technology",
    "telecommunications",
    "tensorflow",
    "teradata",
    "terraform",
    "test",
    "test automation",
    "test cases",
    "test driven development",
    "test execution",
    "test planning",
    "test plans",
    "test procedures",
    "test scripts",
    "testdriven development",
    "testing",
    "tfs",
    "thought leadership",
    "threat detection",
    "threat hunting",
    "threat intelligence",
    "threat modeling",
    "ticketing systems",
    "time management",
    "time management skills",
    "tomcat",
    "tools",
    "top secret clearance",
    "top secret security clearance",
    "trade studies",
    "training",
    "training and development",
    "travel",
    "trello",
    "trend analysis",
    "triggers",
    "troubleshooting",
    "troubleshooting skills",
    "ts/sci",
    "ts/sci clearance",
    "ts/sci security clearance",
    "tsql",
    "tuition assistance",
    "tuition reimbursement",
    "typescript",
    "u.s. citizenship",
    "uat",
    "udp",
    "ui",
    "ui design",
    "ui development",
    "ui/ux",
    "ui/ux design",
    "uml",
    "unit testing",
    "unix",
    "unix/linux",
    "upgrades",
    "us citizen",
    "us citizenship",
    "usability",
    "usability testing",
    "use cases",
    "user acceptance testing",
    "user access management",
    "user experience",
    "user experience design",
    "user interface design",
    "user manuals",
    "user requirements",
    "user research",
    "user stories",
    "user support",
    "user testing",
    "user training",
    "usercentered design",
    "ux",
    "ux design",
    "ux/ui design",
    "uxone udo",
    "valid driver's license",
    "validation",
    "vb.net",
    "vba",
    "vendor management",
    "verbal and written communication",
    "verbal communication skills",
    "verification",
    "verification and validation",
    "version control",
    "version control systems",
    "virtualization",
    "virtualization technologies",
    "visio",
    "vision",
    "vision insurance",
    "visual basic",
    "visual design",
    "visual studio",
    "visualforce",
    "visualization",
    "vlans",
    "vlookups",
    "vmware",
    "vmware ha",
    "vmware vsphere",
    "voip",
    "vpc",
    "vpn",
    "vpns",
    "vue",
    "vue.js",
    "vulnerability assessment",
    "vulnerability management",
    "vulnerability scanning",
    "wan",
    "warehouse management",
    "waterfall",
    "waterfall methodology",
    "web api",
    "web application development",
    "web applications",
    "web design",
    "web development",
    "web services",
    "web technologies",
    "webpack",
    "wifi",
    "windows",
    "windows 10",
    "windows operating systems",
    "windows os",
    "windows server",
    "windows servers",
    "wireframes",
    "wireframing",
    "wireless",
    "wireshark",
    "word",
    "word processing",
    "wordpress",
    "work ethic",
    "work experience",
    "workday",
    "workflow",
    "workflows",
    "worklife balance",
    "workshops",
    "wpf",
    "writing",
    "writing skills",
    "written and verbal communication",
    "written communication skills",
    "xml",
    "xslt",
    "yaml",
    "zoom"
  ],
  "filtered_noisy_skills": [
    "cash control",
    "cash handling",
    "cashier operations",
    "cnc programming",
    "food handling",
    "retail experience",
    "store operations"
  ],
  "top_features_by_family": {
    "1_專案與產品管理 (PM/Agile)": [
      {
        "feature": "skill:product management",
        "name": "product management",
        "weight": 2.5948
      },
      {
        "feature": "skill:project management",
        "name": "project management",
        "weight": 2.4826
      },
      {
        "feature": "skill:engineering management",
        "name": "engineering management",
        "weight": 2.3686
      },
      {
        "feature": "skill:program management",
        "name": "program management",
        "weight": 2.2777
      },
      {
        "feature": "skill:technical program management",
        "name": "technical program management",
        "weight": 1.9786
      },
      {
        "feature": "skill:technical management",
        "name": "technical management",
        "weight": 1.939
      },
      {
        "feature": "skill:microsoft project",
        "name": "microsoft project",
        "weight": 1.6244
      },
      {
        "feature": "skill:technical project management",
        "name": "technical project management",
        "weight": 1.6189
      },
      {
        "feature": "skill:it management",
        "name": "it management",
        "weight": 1.5953
      },
      {
        "feature": "skill:product strategy",
        "name": "product strategy",
        "weight": 1.4329
      }
    ],
    "2_資訊安全與合規 (InfoSec)": [
      {
        "feature": "skill:cybersecurity",
        "name": "cybersecurity",
        "weight": 2.6277
      },
      {
        "feature": "skill:information security",
        "name": "information security",
        "weight": 1.9665
      },
      {
        "feature": "skill:threat modeling",
        "name": "threat modeling",
        "weight": 1.6748
      },
      {
        "feature": "skill:penetration testing",
        "name": "penetration testing",
        "weight": 1.6525
      },
      {
        "feature": "skill:application security",
        "name": "application security",
        "weight": 1.6177
      },
      {
        "feature": "skill:security controls",
        "name": "security controls",
        "weight": 1.6094
      },
      {
        "feature": "skill:security engineering",
        "name": "security engineering",
        "weight": 1.5573
      },
      {
        "feature": "skill:security tools",
        "name": "security tools",
        "weight": 1.5124
      },
      {
        "feature": "skill:vulnerability management",
        "name": "vulnerability management",
        "weight": 1.475
      },
      {
        "feature": "skill:security architecture",
        "name": "security architecture",
        "weight": 1.4216
      }
    ],
    "3_數據與人工智慧 (Data/AI)": [
      {
        "feature": "skill:generative ai",
        "name": "generative ai",
        "weight": 1.9087
      },
      {
        "feature": "skill:data engineering",
        "name": "data engineering",
        "weight": 1.6657
      },
      {
        "feature": "skill:deep learning",
        "name": "deep learning",
        "weight": 1.5641
      },
      {
        "feature": "skill:airflow",
        "name": "airflow",
        "weight": 1.443
      },
      {
        "feature": "skill:google analytics",
        "name": "google analytics",
        "weight": 1.3457
      },
      {
        "feature": "skill:data architecture",
        "name": "data architecture",
        "weight": 1.3429
      },
      {
        "feature": "skill:product ownership",
        "name": "product ownership",
        "weight": 1.2983
      },
      {
        "feature": "skill:mlops",
        "name": "mlops",
        "weight": 1.2833
      },
      {
        "feature": "skill:data science",
        "name": "data science",
        "weight": 1.2794
      },
      {
        "feature": "skill:cloud access control",
        "name": "cloud access control",
        "weight": 1.2645
      }
    ],
    "4_雲端與基礎架構 (Cloud/Infra)": [
      {
        "feature": "skill:systems engineering",
        "name": "systems engineering",
        "weight": 2.6004
      },
      {
        "feature": "skill:network engineering",
        "name": "network engineering",
        "weight": 1.7569
      },
      {
        "feature": "skill:system engineering",
        "name": "system engineering",
        "weight": 1.568
      },
      {
        "feature": "skill:database administration",
        "name": "database administration",
        "weight": 1.54
      },
      {
        "feature": "skill:database security",
        "name": "database security",
        "weight": 1.4244
      },
      {
        "feature": "skill:terraform",
        "name": "terraform",
        "weight": 1.3656
      },
      {
        "feature": "skill:ospf",
        "name": "ospf",
        "weight": 1.2005
      },
      {
        "feature": "skill:vue.js",
        "name": "vue.js",
        "weight": 1.1816
      },
      {
        "feature": "skill:civil engineering",
        "name": "civil engineering",
        "weight": 1.1725
      },
      {
        "feature": "skill:network design",
        "name": "network design",
        "weight": 1.1611
      }
    ],
    "5_軟體工程與開發 (Software Dev)": [
      {
        "feature": "skill:backend engineering",
        "name": "backend engineering",
        "weight": 1.9093
      },
      {
        "feature": "skill:enterprise architecture",
        "name": "enterprise architecture",
        "weight": 1.3615
      },
      {
        "feature": "skill:software engineering",
        "name": "software engineering",
        "weight": 1.2923
      },
      {
        "feature": "skill:web application development",
        "name": "web application development",
        "weight": 1.2907
      },
      {
        "feature": "skill:c++",
        "name": "c++",
        "weight": 1.2522
      },
      {
        "feature": "skill:laravel",
        "name": "laravel",
        "weight": 1.2417
      },
      {
        "feature": "skill:manual testing",
        "name": "manual testing",
        "weight": 1.2253
      }
    ],
    "6_IT支援與系統維運 (IT Support/Ops)": [
      {
        "feature": "skill:business analysis",
        "name": "business analysis",
        "weight": 3.009
      },
      {
        "feature": "skill:business analyst",
        "name": "business analyst",
        "weight": 2.7999
      },
      {
        "feature": "skill:business systems analysis",
        "name": "business systems analysis",
        "weight": 2.1836
      },
      {
        "feature": "skill:business systems analyst",
        "name": "business systems analyst",
        "weight": 2.1009
      },
      {
        "feature": "skill:it support",
        "name": "it support",
        "weight": 1.7916
      },
      {
        "feature": "skill:systems administration",
        "name": "systems administration",
        "weight": 1.5711
      },
      {
        "feature": "skill:business process mapping",
        "name": "business process mapping",
        "weight": 1.5294
      },
      {
        "feature": "skill:computer systems concepts",
        "name": "computer systems concepts",
        "weight": 1.481
      },
      {
        "feature": "skill:help desk",
        "name": "help desk",
        "weight": 1.4749
      },
      {
        "feature": "skill:computer installation",
        "name": "computer installation",
        "weight": 1.4431
      }
    ]
  }
}


import streamlit as st
import pandas as pd
import numpy as np
import os
import gc
import datetime
import re
import io
import base64
import subprocess
import sys
import csv
import glob
import traceback
import plotly.express as px
import plotly.graph_objects as go
import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.font_manager as fm
import networkx as nx
from sklearn.decomposition import PCA

# ==========================================
# 0. 页面配置、中文字体注册与模块导入
# ==========================================
st.set_page_config(
    page_title="MetaFlow Studio Pro",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded"
)

if os.path.exists("simhei.ttf"):
    try:
        fm.fontManager.addfont("simhei.ttf")
    except Exception:
        pass

plt.rcParams['font.sans-serif'] = ['SimHei', 'PingFang SC', 'Microsoft YaHei', 'Arial Unicode MS', 'DejaVu Sans', 'sans-serif']
plt.rcParams['axes.unicode_minus'] = False

try:
    from data_preprocessing import (
        data_cleaning_pipeline,
        parse_metdna_file,
        parse_universal_single_table,
        parse_manual_targeted_files,
        merge_multiple_dfs,
        align_sample_info,
        make_unique,
        OPLS_DA,
        run_pathway_enrichment,
        build_kegg_dictionary
    )
    from stats_utils import run_pairwise_statistics
    from plot_utils import (
        update_layout_square,
        update_layout_standard,
        get_ellipse_coordinates,
        plot_nomogram
    )
    from report_generator import generate_offline_html, generate_ai_prompt
except ImportError as e:
    st.error(f"严重错误：未找到核心依赖文件。详情: {e}")
    st.stop()

has_serrf = False
try:
    from serrf_module import serrf_normalization
    has_serrf = True
except ImportError:
    pass

# 统一科研视觉调色板
COLOR_PALETTE = {'Up': '#C81E1E', 'Down': '#1D4ED8', 'NS': '#CBD5E1'}
GROUP_COLORS = ['#0F2C59', '#0284C7', '#0D9488', '#D97706', '#DC2626', '#7C3AED', '#475569', '#059669', '#B45309', '#64748B']
MODE_COLORS = ['#0F2C59', '#0284C7', '#0D9488', '#D97706', '#7C3AED', '#DC2626']
MODE_SYMBOLS = ['circle', 'square', 'diamond', 'cross', 'triangle-up', 'star']

SPECIES_OPTIONS = {
    "[哺乳动物] 人类 - Human (hsa)": "hsa",
    "[哺乳动物] 小鼠 - Mouse (mmu)": "mmu",
    "[哺乳动物] 大鼠 - Rat (rno)": "rno",
    "[哺乳动物] 猪 - Pig (ssc)": "ssc",
    "[哺乳动物] 牛 - Cow (bta)": "bta",
    "[哺乳动物] 犬 - Dog (cfa)": "cfa",
    "[中药植物] 中药材/药用植物全景库 (tcm)": "tcm",
    "[发酵食品] 葡萄酒/果酒双系统库 (wine)": "wine",
    "[植物作物] 酿酒葡萄 - Grapevine (vvi)": "vvi",
    "[植物作物] 拟南芥 - Arabidopsis (ath)": "ath",
    "[植物作物] 水稻 - Rice (osa)": "osa",
    "[植物作物] 玉米 - Maize (zma)": "zma",
    "[植物作物] 大豆 - Soybean (gmx)": "gmx",
    "[植物作物] 番茄 - Tomato (sly)": "sly",
    "[环境毒理] 斑马鱼 - Zebrafish (dre)": "dre",
    "[模式动物] 黑腹果蝇 - Fruit fly (dme)": "dme",
    "[模式动物] 秀丽隐杆线虫 - Nematode (cel)": "cel",
    "[微生态] 大肠杆菌 - E. coli (eco)": "eco",
    "[微生态] 酿酒酵母 - Yeast (sce)": "sce",
    "[微生态] 枯草芽孢杆菌 - B. subtilis (bsu)": "bsu",
    "[通用全库] 跨物种参考全库 (map)": "map",
    "[自定义] 输入任意 KEGG 物种代码...": "custom"
}

DEFAULT_4_MODES = ["RP+", "RP-", "HILIC+", "HILIC-"]

# ==========================================
# 全局 CSS：精密仪器浅色主题 + 16:9 单屏驾驶舱
# ==========================================
st.markdown("""
<style>
    :root {
        --mf-navy: #0F2C59;
        --mf-navy-mid: #1B4965;
        --mf-accent: #0284C7;
        --mf-bg: #F8FAFC;
        --mf-card: #FFFFFF;
        --mf-border: #E2E8F0;
        --mf-text: #1E293B;
        --mf-muted: #64748B;
    }

    html, body, .stApp {
        background-color: var(--mf-bg);
        font-family: 'Inter', 'PingFang SC', 'Microsoft YaHei', -apple-system, BlinkMacSystemFont, sans-serif;
        color: var(--mf-text);
    }

    /* 压缩顶部与容器留白，释放 16:9 垂直有效视口 */
    [data-testid="stDecoration"] { display: none !important; }
    header[data-testid="stHeader"] {
        background: transparent !important;
        height: 2.2rem !important;
    }
    .block-container {
        padding-top: 0.7rem !important;
        padding-bottom: 1.0rem !important;
        padding-left: 1.35rem !important;
        padding-right: 1.35rem !important;
        max-width: 100% !important;
    }
    [data-testid="stVerticalBlock"] {
        gap: 0.5rem;
    }

    /* 左侧边栏精简与分隔 */
    section[data-testid="stSidebar"] {
        background-color: #FFFFFF;
        border-right: 1px solid var(--mf-border);
    }
    section[data-testid="stSidebar"] .block-container {
        padding-top: 0.85rem !important;
        padding-bottom: 1rem !important;
        padding-left: 0.9rem !important;
        padding-right: 0.9rem !important;
    }
    .mf-side-brand {
        display: flex;
        align-items: center;
        gap: 8px;
        padding-bottom: 10px;
        margin-bottom: 6px;
        border-bottom: 1px solid var(--mf-border);
    }
    .mf-side-mark {
        width: 28px;
        height: 28px;
        border-radius: 6px;
        background: linear-gradient(135deg, #0F2C59 0%, #0284C7 100%);
        color: #FFFFFF;
        font-weight: 800;
        font-size: 13px;
        display: flex;
        align-items: center;
        justify-content: center;
        letter-spacing: -0.5px;
        flex-shrink: 0;
    }
    .mf-side-title {
        font-size: 15px;
        font-weight: 700;
        color: var(--mf-navy);
        line-height: 1.15;
    }
    .mf-side-sub {
        font-size: 11px;
        color: var(--mf-muted);
    }
    .mf-step-tag {
        display: inline-block;
        font-size: 10.5px;
        font-weight: 700;
        letter-spacing: 0.6px;
        color: var(--mf-navy);
        background: #EFF6FF;
        border: 1px solid #BFDBFE;
        padding: 1px 7px;
        border-radius: 4px;
        margin-bottom: 4px;
    }

    /* 统一主按钮为深海蓝（取代 Streamlit 默认亮红） */
    button[kind="primary"],
    div[data-testid="stFormSubmitButton"] button {
        background: linear-gradient(135deg, #0F2C59 0%, #1B4965 100%) !important;
        color: #FFFFFF !important;
        border: 1px solid #0F2C59 !important;
        border-radius: 6px !important;
        font-weight: 600 !important;
        font-size: 13px !important;
        padding-top: 0.38rem !important;
        padding-bottom: 0.38rem !important;
        transition: all 0.15s ease;
    }
    button[kind="primary"]:hover,
    div[data-testid="stFormSubmitButton"] button:hover {
        background: linear-gradient(135deg, #163A70 0%, #0284C7 100%) !important;
        border-color: #0284C7 !important;
    }
    button[kind="secondary"],
    div[data-testid="stPopover"] > button {
        border: 1px solid #CBD5E1 !important;
        background-color: #FFFFFF !important;
        color: #0F2C59 !important;
        border-radius: 6px !important;
        font-weight: 600 !important;
        font-size: 12.5px !important;
        padding-top: 0.35rem !important;
        padding-bottom: 0.35rem !important;
    }
    button[kind="secondary"]:hover,
    div[data-testid="stPopover"] > button:hover {
        border-color: #0284C7 !important;
        color: #0284C7 !important;
        background-color: #F0F9FF !important;
    }

    /* 顶部单行命令栏 */
    .mf-topbar {
        display: flex;
        align-items: center;
        flex-wrap: wrap;
        gap: 8px;
        background: #FFFFFF;
        border: 1px solid var(--mf-border);
        border-radius: 8px;
        padding: 7px 14px;
        min-height: 40px;
    }
    .mf-topbar-title {
        font-size: 15.5px;
        font-weight: 800;
        color: var(--mf-navy);
        letter-spacing: -0.3px;
    }
    .mf-pro-pill {
        background: var(--mf-navy);
        color: #FFFFFF;
        font-size: 10px;
        font-weight: 700;
        padding: 2px 7px;
        border-radius: 10px;
        letter-spacing: 0.5px;
    }
    .mf-meta-pill {
        background: #F1F5F9;
        color: #334155;
        border: 1px solid #E2E8F0;
        font-size: 11.5px;
        font-weight: 600;
        padding: 2px 9px;
        border-radius: 5px;
        white-space: nowrap;
    }
    .mf-meta-pill-blue {
        background: #EFF6FF;
        color: #0F2C59;
        border: 1px solid #BFDBFE;
        font-size: 11.5px;
        font-weight: 700;
        padding: 2px 9px;
        border-radius: 5px;
        white-space: nowrap;
    }

    /* 5-KPI 诊断条 */
    .mf-kpi-grid {
        display: grid;
        grid-template-columns: repeat(5, minmax(0, 1fr));
        gap: 8px;
        margin-top: 2px;
        margin-bottom: 2px;
    }
    @media (max-width: 1050px) {
        .mf-kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    }
    .mf-kpi-card {
        background: #FFFFFF;
        border: 1px solid var(--mf-border);
        border-left: 3px solid var(--mf-navy);
        border-radius: 7px;
        padding: 7px 11px;
        display: flex;
        flex-direction: column;
        justify-content: center;
        min-height: 54px;
    }
    .mf-kpi-label {
        font-size: 11px;
        font-weight: 600;
        color: var(--mf-muted);
        line-height: 1.2;
    }
    .mf-kpi-val {
        font-size: 17px;
        font-weight: 800;
        color: var(--mf-navy);
        line-height: 1.25;
        margin-top: 2px;
    }
    .mf-kpi-sub {
        font-size: 10.5px;
        color: #64748B;
        line-height: 1.2;
        margin-top: 1px;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }
    .mf-badge-ok {
        display: inline-block;
        background: #DCFCE7;
        color: #166534;
        border: 1px solid #86EFAC;
        font-size: 11.5px;
        font-weight: 700;
        padding: 2px 8px;
        border-radius: 5px;
        width: fit-content;
        margin-top: 2px;
    }
    .mf-badge-info {
        display: inline-block;
        background: #E0F2FE;
        color: #075985;
        border: 1px solid #7DD3FC;
        font-size: 11.5px;
        font-weight: 700;
        padding: 2px 8px;
        border-radius: 5px;
        width: fit-content;
        margin-top: 2px;
    }
    .mf-badge-warn {
        display: inline-block;
        background: #FEF2F2;
        color: #991B1B;
        border: 1px solid #FCA5A5;
        font-size: 11.5px;
        font-weight: 700;
        padding: 2px 8px;
        border-radius: 5px;
        width: fit-content;
        margin-top: 2px;
    }

    /* 紧凑专业标签页导航 */
    .stTabs [data-baseweb="tab-list"] {
        gap: 6px;
        border-bottom: 1.5px solid var(--mf-border);
        padding-bottom: 0px;
    }
    .stTabs [data-baseweb="tab"] {
        height: 36px;
        padding: 4px 14px;
        font-size: 12.5px;
        font-weight: 600;
        color: #475569;
        background-color: transparent;
        border-radius: 6px 6px 0 0;
        white-space: nowrap;
    }
    .stTabs [aria-selected="true"] {
        color: var(--mf-navy) !important;
        background-color: #FFFFFF !important;
        border-bottom: 2.5px solid var(--mf-navy) !important;
        font-weight: 700 !important;
    }
    .stTabs [data-baseweb="tab-panel"] {
        padding-top: 0.55rem !important;
    }

    /* 边框容器微调 */
    [data-testid="stVerticalBlockBorderWrapper"] {
        background-color: #FFFFFF;
        border-radius: 8px;
        border-color: var(--mf-border) !important;
        padding: 0.6rem 0.75rem !important;
    }

    /* 空状态欢迎看板 */
    .mf-hero {
        background: linear-gradient(135deg, #0F2C59 0%, #1B4965 65%, #0284C7 100%);
        color: #FFFFFF;
        border-radius: 10px;
        padding: 20px 24px;
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 12px;
    }
    .mf-hero-h { font-size: 22px; font-weight: 800; letter-spacing: -0.4px; margin: 0; color: #FFFFFF; }
    .mf-hero-p { font-size: 13px; color: #E2E8F0; margin: 4px 0 0 0; }
    .mf-hero-pills { display: flex; gap: 8px; flex-wrap: wrap; }
    .mf-hero-pill {
        background: rgba(255,255,255,0.14);
        border: 1px solid rgba(255,255,255,0.28);
        color: #FFFFFF;
        padding: 4px 10px;
        border-radius: 6px;
        font-size: 11.5px;
        font-weight: 600;
    }
    .mf-pipeline {
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 10px;
        margin-top: 8px;
    }
    @media (max-width: 960px) { .mf-pipeline { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
    .mf-step-card {
        background: #FFFFFF;
        border: 1px solid var(--mf-border);
        border-top: 3px solid var(--mf-accent);
        border-radius: 8px;
        padding: 12px 14px;
    }
    .mf-step-num { font-size: 10.5px; font-weight: 800; color: var(--mf-accent); letter-spacing: 0.8px; }
    .mf-step-title { font-size: 13.5px; font-weight: 700; color: var(--mf-navy); margin: 3px 0 4px 0; }
    .mf-step-desc { font-size: 12px; color: var(--mf-muted); line-height: 1.45; margin: 0; }

    .mf-format-grid {
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 10px;
        margin-top: 8px;
    }
    @media (max-width: 960px) { .mf-format-grid { grid-template-columns: 1fr; } }
    .mf-format-card {
        background: #FFFFFF;
        border: 1px solid var(--mf-border);
        border-radius: 8px;
        padding: 14px 16px;
    }
    .mf-format-h { font-size: 13.5px; font-weight: 700; color: var(--mf-navy); margin-bottom: 6px; }
    .mf-format-list { font-size: 12px; color: #475569; margin: 0; padding-left: 16px; line-height: 1.6; }

    /* 热图单屏视口锁定：完整展示整图，零纵向滚屏 */
    .mf-hm-viewport {
        display: flex;
        justify-content: center;
        align-items: center;
        background: #FFFFFF;
        min-height: 440px;
        max-height: 470px;
        overflow: hidden;
        padding: 4px;
    }
    .mf-hm-viewport img {
        max-height: 455px;
        max-width: 100%;
        width: auto;
        height: auto;
        object-fit: contain;
        border: 1px solid #E2E8F0;
        border-radius: 6px;
    }

    /* 信息诊断列表与交付卡片 */
    .mf-kv-table {
        width: 100%;
        border-collapse: collapse;
        font-size: 12px;
    }
    .mf-kv-table td {
        padding: 6px 4px;
        border-bottom: 1px solid #F1F5F9;
    }
    .mf-kv-table td:first-child { color: #64748B; font-weight: 600; width: 42%; }
    .mf-kv-table td:last-child { color: #0F2C59; font-weight: 700; text-align: right; }

    .mf-card-h {
        font-size: 13.5px;
        font-weight: 700;
        color: var(--mf-navy);
        margin-bottom: 4px;
    }
    .mf-card-sub {
        font-size: 12px;
        color: var(--mf-muted);
        margin-bottom: 10px;
        line-height: 1.45;
    }
    .mf-sec-label {
        font-size: 12px;
        font-weight: 700;
        color: var(--mf-navy);
        margin-bottom: 4px;
    }
</style>
""", unsafe_allow_html=True)

# ==========================================
# Session State 初始化（保持全部键名兼容）
# ==========================================
if 'raw_df' not in st.session_state: st.session_state.raw_df = None
if 'feature_meta' not in st.session_state: st.session_state.feature_meta = None
if 'mode_datasets' not in st.session_state: st.session_state.mode_datasets = []
if 'data_loaded' not in st.session_state: st.session_state.data_loaded = False
if 'last_params' not in st.session_state: st.session_state.last_params = {}

# ==========================================
# 通用工具函数
# ==========================================
def infer_default_mode_name(filename, idx):
    """根据文件名智能推断模式名，若文件名完全相同则按 RP+, RP-, HILIC+, HILIC- 顺序赋予默认值"""
    fn_upper = os.path.splitext(filename)[0].upper()
    if "HILIC" in fn_upper and ("POS" in fn_upper or "+" in fn_upper): return "HILIC+"
    if "HILIC" in fn_upper and ("NEG" in fn_upper or "-" in fn_upper): return "HILIC-"
    if "RP" in fn_upper and ("POS" in fn_upper or "+" in fn_upper): return "RP+"
    if "RP" in fn_upper and ("NEG" in fn_upper or "-" in fn_upper): return "RP-"
    if idx < len(DEFAULT_4_MODES): return DEFAULT_4_MODES[idx]
    return f"Mode_{idx+1}"

def safe_filename_part(s):
    """清理文件名中的非法字符，防止浏览器下载时截断后缀变成 .txt"""
    cleaned = re.sub(r'[^a-zA-Z0-9_\-\u4e00-\u9fa5]', '_', str(s).strip())
    return cleaned if cleaned else "Group"

def format_hm_row_label(name_str, mode_str, max_chem_len=46):
    """格式化热图行标签：对超长化学名做优雅截断，确保末尾 [模式] 标识绝不被裁切"""
    clean_n = str(name_str).strip()
    clean_m = str(mode_str).strip()
    if clean_m and clean_n.endswith(f"[{clean_m}]"):
        clean_n = clean_n[:-len(f"[{clean_m}]")].strip()
    if len(clean_n) > max_chem_len:
        clean_n = clean_n[:max_chem_len - 3].rstrip() + "..."
    return f"{clean_n} [{clean_m}]" if clean_m else clean_n

def apply_single_table_qc_and_serrf(df_t, meta, mode_tag, info_df, user_sample_col, user_group_col, excluded_samples, use_serrf, serrf_ready, run_order_col, sample_type_col, qc_label):
    """在单个模式表格内部独立完成分组对齐、样本黑名单剔除与 SERRF 批次校正"""
    if info_df is not None:
        info_aligned = align_sample_info(df_t, info_df, sample_col_name=user_sample_col)
        if user_group_col and user_group_col in info_aligned.columns:
            df_t['Group'] = info_aligned[user_group_col].fillna('Unknown').values

    if excluded_samples:
        ex_fps = set([re.sub(r'[^a-z0-9]', '', str(s).strip().lower()) for s in excluded_samples])
        df_t = df_t[~df_t['SampleID'].astype(str).apply(lambda s: re.sub(r'[^a-z0-9]', '', str(s).strip().lower())).isin(ex_fps)].reset_index(drop=True)

    if use_serrf and serrf_ready and has_serrf and info_df is not None:
        try:
            aligned_info = align_sample_info(df_t, info_df, sample_col_name=user_sample_col)
            num_cols = [c for c in df_t.columns if c not in ['SampleID', 'Group', 'Source_Files']]
            df_data_in = df_t[num_cols].copy()
            df_corrected, rsd_info = serrf_normalization(df_data_in, aligned_info, run_order_col, sample_type_col, qc_label)
            if df_corrected is not None:
                df_t = df_t.loc[df_corrected.index].copy()
                df_t.loc[:, num_cols] = df_corrected.values
                if meta is not None and 'Mean_Area' in meta.columns:
                    meta.loc[num_cols, 'Mean_Area'] = df_t[num_cols].mean(axis=0).values
                st.toast(f"[{mode_tag}] SERRF 完成: QC 中位 RSD {rsd_info['RSD_Before']:.1f}% → {rsd_info['RSD_After']:.1f}%")
            else:
                st.warning(f"[{mode_tag}] SERRF 跳过: {rsd_info}")
        except Exception as e:
            st.warning(f"[{mode_tag}] SERRF 异常 ({str(e)})，已保留未校正数据。")
    return df_t, meta

# ==========================================
# 1. 左侧数据控制台（3 模块一屏收拢）
# ==========================================
with st.sidebar:
    st.markdown("""
    <div class="mf-side-brand">
        <div class="mf-side-mark">MF</div>
        <div>
            <div class="mf-side-title">MetaFlow Studio <span style="font-size:10px;background:#0F2C59;color:#fff;padding:1px 5px;border-radius:4px;margin-left:3px;">PRO</span></div>
            <div class="mf-side-sub">LC-MS Metabolomics Workbench</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ---------- STEP 01: 数据流与文件上传 ----------
    st.markdown('<div class="mf-step-tag">STEP 01 · 数据接入与格式路由</div>', unsafe_allow_html=True)
    data_source = st.radio(
        "选择数据流模式",
        ["1. MA 标准单表 (自带分组)", "2. 拟靶向 MRM 宽表 (需后缀)", "3. MetDNA 原始宽表"],
        index=0,
        label_visibility="collapsed"
    )

    info_df = None
    candidate_samples = []
    user_sample_col = None
    user_group_col = None
    excluded_samples = []
    use_serrf = False
    serrf_ready = False
    run_order_col = None
    sample_type_col = None
    qc_label = "QC"
    cols = []
    cols_lower = []

    if data_source in ["2. 拟靶向 MRM 宽表 (需后缀)", "3. MetDNA 原始宽表"]:
        sample_info_file = st.file_uploader("Sample Info 表 (.csv/.xlsx) [必填]", type=["csv", "xlsx"], key="info")
        if sample_info_file:
            try:
                sample_info_file.seek(0)
                info_df = pd.read_csv(sample_info_file) if sample_info_file.name.endswith('.csv') else pd.read_excel(sample_info_file)
                cols = list(info_df.columns)
                cols_lower = [c.lower() for c in cols]
                idx_sample = next((cols_lower.index(kw) for kw in ['sample.name', 'sample_name', 'sample', 'name', 'id'] if kw in cols_lower), 0)
                idx_group = next((cols_lower.index(kw) for kw in ['group', 'class', 'type', 'condition'] if kw in cols_lower), 1 if len(cols) > 1 else 0)
                c_inf1, c_inf2 = st.columns(2)
                user_sample_col = c_inf1.selectbox("样本列", cols, index=idx_sample)
                user_group_col = c_inf2.selectbox("分组列", cols, index=idx_group)
                if user_sample_col:
                    candidate_samples = info_df[user_sample_col].astype(str).unique().tolist()
            except Exception as e:
                st.error(f"Info 读取失败: {e}")

    feature_scope = "全部特征"
    dedup_within_file = True
    dict_files = None
    custom_mode_tags = []
    suffix = " : 面积"

    if data_source == "1. MA 标准单表 (自带分组)":
        uploaded_files = st.file_uploader("上传 MA 格式单表 (.csv/.xlsx)", type=["csv", "xlsx"], accept_multiple_files=True, key="data")
        dict_files = st.file_uploader("关联 MetDNA 字典 (可选)", type=["csv", "xlsx"], accept_multiple_files=True, key="dict_files")
    elif data_source == "2. 拟靶向 MRM 宽表 (需后缀)":
        suffix = st.text_input("提取指标后缀", value=" : 面积")
        uploaded_files = st.file_uploader("上传 MRM 宽表 (.csv/.xlsx)", type=["csv", "xlsx"], accept_multiple_files=True, key="data")
        dict_files = st.file_uploader("关联 MetDNA 字典 (可选)", type=["csv", "xlsx"], accept_multiple_files=True, key="dict_files")
    else:
        uploaded_files = st.file_uploader("上传 MetDNA 宽表 (支持 4 模式同传)", type=["csv", "xlsx"], accept_multiple_files=True, key="data")
        c_ms1, c_ms2 = st.columns([1.05, 1.0])
        feature_scope = c_ms1.selectbox("特征范围", ["仅已注释特征", "全部特征"], index=0)
        with c_ms2:
            st.markdown("<div style='height:26px;'></div>", unsafe_allow_html=True)
            dedup_within_file = st.checkbox(
                "单表同名去重",
                value=True,
                help="开启后，单个模式文件内注释为同一名称的多个色谱峰将按三级漏斗保留最优峰。"
            )
        if uploaded_files:
            with st.expander(f"采集模式标识 ({len(uploaded_files)} 个文件)", expanded=(len(uploaded_files) > 1)):
                cols_m = st.columns(2)
                raw_tags = []
                for idx, f_obj in enumerate(uploaded_files):
                    default_tag = infer_default_mode_name(f_obj.name, idx)
                    with cols_m[idx % 2]:
                        t_val = st.text_input(f"F{idx+1}: {f_obj.name[:10]}", value=default_tag, key=f"mode_tag_{idx}")
                        raw_tags.append(t_val.strip() if t_val.strip() else f"Mode_{idx+1}")
                custom_mode_tags = make_unique(raw_tags)

    # ---------- STEP 02: 样本剔除与 SERRF 批次校正 (折叠抽屉) ----------
    with st.expander("STEP 02 · 样本黑名单与 SERRF 校正", expanded=False):
        if data_source in ["2. 拟靶向 MRM 宽表 (需后缀)", "3. MetDNA 原始宽表"]:
            excluded_samples = st.multiselect("样本剔除 (黑名单)", options=candidate_samples, default=[])
            use_serrf = st.checkbox("启用 SERRF 批次校正 (按单表独立执行)", value=False)
            if use_serrf:
                if not has_serrf:
                    st.warning("缺失 serrf_module.py")
                elif info_df is not None and len(cols) > 0:
                    idx_order = next((i for i, c in enumerate(cols_lower) if any(x in c for x in ['order', 'run', 'idx', 'seq'])), 0)
                    run_order_col = st.selectbox("进样顺序列", cols, index=idx_order)
                    sc2, sc3 = st.columns(2)
                    sample_type_col = sc2.selectbox("样本类型列", cols, index=cols.index(user_group_col) if user_group_col in cols else 0)
                    default_qc = next((v for v in info_df[sample_type_col].unique().astype(str) if 'qc' in v.lower()), "QC")
                    qc_label = sc3.text_input("QC 标识", value=default_qc)
                    serrf_ready = True
                else:
                    st.caption("请先上传 Sample Info 表以配置进样顺序。")
        else:
            ex_str = st.text_input("样本剔除 (选填，逗号分隔)")
            if ex_str:
                excluded_samples = [s.strip() for s in ex_str.split(',') if s.strip()]

    # ---------- STEP 03: KEGG 物种与专项通路库 (折叠抽屉，标题实时显示就绪状态) ----------
    _prev_sp_label = st.session_state.get("sidebar_species_select", list(SPECIES_OPTIONS.keys())[0])
    _prev_sp_code = SPECIES_OPTIONS.get(_prev_sp_label, "hsa")
    if _prev_sp_code == "custom":
        _prev_sp_code = re.sub(r'[^a-z0-9]', '', st.session_state.get("sidebar_custom_sp", "gga").strip().lower()) or "hsa"
    _kegg_ready_tag = "就绪" if os.path.exists(f"kegg_{_prev_sp_code}.csv") else "待同步"

    with st.expander(f"STEP 03 · KEGG 通路库 ({_prev_sp_code.upper()} · {_kegg_ready_tag})", expanded=False):
        species_label = st.selectbox(
            "选择研究物种或专项库",
            list(SPECIES_OPTIONS.keys()),
            index=0,
            key="sidebar_species_select"
        )
        selected_code = SPECIES_OPTIONS[species_label]
        if selected_code == "custom":
            custom_sp_input = st.text_input(
                "KEGG 物种代码 (如 gga / cit / xla)",
                value="gga",
                key="sidebar_custom_sp"
            )
            species_code = re.sub(r'[^a-z0-9]', '', custom_sp_input.strip().lower()) or "hsa"
        else:
            species_code = selected_code

        db_filename = f"kegg_{species_code}.csv"
        custom_pathway_file = st.file_uploader("自定义通路库 (.csv/.gmt)", type=["csv", "gmt"], key="pathway_db")

        db_sync_msg = st.session_state.get('_db_sync_msg', '')
        if st.button(f"同步 {species_code.upper()} 通路库 (3线程)", width='stretch'):
            with st.spinner(f"正在并发抓取 [{species_code}] 专属通路库（约 15-25 秒）..."):
                try:
                    res_sub = subprocess.run([sys.executable, "get_kegg_db.py", species_code], capture_output=True, text=True)
                    if res_sub.returncode == 0:
                        st.session_state['_db_sync_msg'] = f"OK:{species_code} 同步成功 ({datetime.datetime.now().strftime('%H:%M:%S')})"
                        st.toast(f"{species_code.upper()} 通路库同步成功")
                        st.rerun()
                    else:
                        st.session_state['_db_sync_msg'] = f"ERR:{res_sub.stderr or res_sub.stdout}"
                except Exception as e:
                    st.session_state['_db_sync_msg'] = f"ERR:{str(e)}"

        if db_sync_msg:
            if db_sync_msg.startswith('OK:') or db_sync_msg.startswith('✅'):
                st.success(db_sync_msg.replace('OK:', ''))
            else:
                st.error(db_sync_msg.replace('ERR:', ''))

        if os.path.exists(db_filename):
            try:
                _kegg_df = pd.read_csv(db_filename)
                _n_pws = len(_kegg_df)
                _uniq_cpds = len(set(c.strip() for comp_str in _kegg_df['Compounds'].dropna() for c in str(comp_str).split(';') if c.strip()))
                if 'Category' in _kegg_df.columns:
                    _cat_s = _kegg_df['Category'].astype(str)
                    _n_sec = int(_cat_s.str.contains('Secondary', case=False).sum())
                    _n_sig = int(_cat_s.str.contains('Signaling', case=False).sum())
                    _n_prim = _n_pws - _n_sec - _n_sig
                    st.caption(f"本地就绪：`{db_filename}` · {_n_pws} 条（初级 {_n_prim} / 次生 {_n_sec} / 信号 {_n_sig}）· {_uniq_cpds} 化合物")
                else:
                    st.caption(f"本地就绪：`{db_filename}` · {_n_pws} 条通路 · {_uniq_cpds} 化合物")
            except Exception:
                st.caption(f"本地就绪：`{db_filename}`")
        else:
            st.caption(f"尚未生成 `{db_filename}`，点击上方按钮一键同步。")

    start_process = st.button("加载数据矩阵", width='stretch', type="primary")


# ==========================================
# 2. 核心路由与解析引擎调用
# ==========================================
if start_process:
    if 'analysis_res' in st.session_state:
        del st.session_state['analysis_res']

    if not uploaded_files:
        st.error("请先在左侧上传主数据文件。")
    else:
        progress_bar = st.progress(0)
        final_df = None
        final_meta = None
        mode_datasets = []

        if data_source == "1. MA 标准单表 (自带分组)":
            with st.spinner("正在解析 MA 单表数据..."):
                ext_dict = build_kegg_dictionary(dict_files) if dict_files else {}
                df_t, meta, err = parse_universal_single_table(uploaded_files, external_kegg_dict=ext_dict)
                if err:
                    st.error(err)
                else:
                    df_t, meta = apply_single_table_qc_and_serrf(df_t, meta, "MA_Single", None, None, None, excluded_samples, False, False, None, None, None)
                    final_df, final_meta = df_t, meta
                    mode_datasets = [(df_t, meta, "MA_Single")]

        elif data_source == "2. 拟靶向 MRM 宽表 (需后缀)":
            if info_df is None:
                st.error("请先上传 Sample Info 表格。")
            else:
                with st.spinner("正在解析 MRM 拟靶向宽表..."):
                    ext_dict = build_kegg_dictionary(dict_files) if dict_files else {}
                    df_t, meta, err = parse_manual_targeted_files(uploaded_files, metric_suffix=suffix, external_kegg_dict=ext_dict)
                    if err:
                        st.error(err)
                    else:
                        df_t, meta = apply_single_table_qc_and_serrf(df_t, meta, "MRM_Targeted", info_df, user_sample_col, user_group_col, excluded_samples, use_serrf, serrf_ready, run_order_col, sample_type_col, qc_label)
                        final_df, final_meta = df_t, meta
                        mode_datasets = [(df_t, meta, "MRM_Targeted")]

        else:
            if info_df is None:
                st.error("请先上传 Sample Info 表格。")
            else:
                with st.spinner("正在运行 MetDNA 分模式独立质控与三级漏斗解析引擎..."):
                    parsed_results = []
                    for i, file in enumerate(uploaded_files):
                        assigned_tag = custom_mode_tags[i] if i < len(custom_mode_tags) else infer_default_mode_name(file.name, i)
                        df_t, meta, err = parse_metdna_file(
                            file, file.name, valid_samples=candidate_samples,
                            dedup_within_file=dedup_within_file, custom_mode_tag=assigned_tag
                        )

                        if not err:
                            if feature_scope.startswith("仅已注释"):
                                anno_ids = set(meta[meta['Is_Annotated'] == True].index.astype(str).tolist())
                                keep_cols = ['SampleID', 'Group', 'Source_Files'] + [c for c in df_t.columns if str(c) in anno_ids]
                                df_t = df_t[keep_cols].copy()
                                meta = meta.loc[meta.index.astype(str).isin([str(c) for c in df_t.columns])].copy()

                            df_t, meta = apply_single_table_qc_and_serrf(
                                df_t, meta, assigned_tag, info_df, user_sample_col, user_group_col,
                                excluded_samples, use_serrf, serrf_ready, run_order_col, sample_type_col, qc_label
                            )
                            parsed_results.append((df_t, meta, assigned_tag))
                        else:
                            st.error(f"文件 {file.name} ({assigned_tag}) 解析失败: {err}")

                        progress_bar.progress((i + 1) / len(uploaded_files))

                    if parsed_results:
                        raw_df, merged_meta, err = merge_multiple_dfs(parsed_results)
                        if err:
                            st.error(err)
                        else:
                            info_aligned = align_sample_info(raw_df, info_df, sample_col_name=user_sample_col)
                            if user_group_col and user_group_col in info_aligned.columns:
                                raw_df['Group'] = info_aligned[user_group_col].fillna('Unknown').values
                            final_df, final_meta = raw_df, merged_meta
                            mode_datasets = parsed_results
                    else:
                        st.error("未能提取到有效数据，请检查 Info 表与数据表样本名格式。")

        progress_bar.empty()
        if final_df is not None:
            st.session_state.raw_df = final_df
            st.session_state.feature_meta = final_meta
            st.session_state.mode_datasets = mode_datasets
            st.session_state.data_loaded = True
            st.session_state.last_params = {}
            st.rerun()


# ==========================================
# 空状态：单屏专业科研欢迎工作台
# ==========================================
if not st.session_state.data_loaded:
    local_kegg_files = glob.glob("kegg_*.csv")
    serrf_badge = "SERRF 引擎就绪" if has_serrf else "SERRF 未加载"
    kegg_badge = f"本地 KEGG 物种库: {len(local_kegg_files)} 个"

    st.markdown(f"""
    <div class="mf-hero">
        <div>
            <div class="mf-hero-h">MetaFlow Studio Pro</div>
            <div class="mf-hero-p">多模式非靶向与拟靶向 LC-MS 代谢组学统计建模、质控评估与通路机制分析工作台</div>
        </div>
        <div class="mf-hero-pills">
            <span class="mf-hero-pill">{serrf_badge}</span>
            <span class="mf-hero-pill">{kegg_badge}</span>
            <span class="mf-hero-pill">MetaboAnalyst 算法对齐</span>
        </div>
    </div>

    <div class="mf-pipeline">
        <div class="mf-step-card">
            <div class="mf-step-num">STEP 01</div>
            <div class="mf-step-title">多模式数据接入与对齐</div>
            <div class="mf-step-desc">支持 MA 单表、MRM 拟靶向宽表及 MetDNA 4 模式（RP+/RP-/HILIC+/HILIC-）三级漏斗优选合并。</div>
        </div>
        <div class="mf-step-card">
            <div class="mf-step-num">STEP 02</div>
            <div class="mf-step-title">QC / SERRF 质控与归一化</div>
            <div class="mf-step-desc">内置跨代谢物相关性 SERRF 批次校正、QC RSD% 稳定性过滤、组内修正缺失率筛查及真实检出掩码 PQN 归一化。</div>
        </div>
        <div class="mf-step-card">
            <div class="mf-step-num">STEP 03</div>
            <div class="mf-step-title">多元与单变量联合建模</div>
            <div class="mf-step-desc">支持模式 A 全局建模与模式 B 分模式独立建模；完整输出 PCA、OPLS-DA、100 次置换检验、S-Plot、VIP 与火山图。</div>
        </div>
        <div class="mf-step-card">
            <div class="mf-step-num">STEP 04</div>
            <div class="mf-step-title">KEGG 富集与离线报告交付</div>
            <div class="mf-step-desc">覆盖哺乳动物、中药材次生代谢（TCM）、葡萄酒双界发酵（Wine）及微生物通路库，一键导出 300 DPI 热图与离线 HTML 报告。</div>
        </div>
    </div>

    <div class="mf-format-grid">
        <div class="mf-format-card">
            <div class="mf-format-h">格式 1 · MA 标准单表 (自带分组)</div>
            <ul class="mf-format-list">
                <li>第 1 行为样本名称，第 2 行为对应分组标签，第 3 行起为代谢物丰度矩阵。</li>
                <li>第 1 列为代谢物名称，支持附加 MetDNA 字典自动补充 KEGG C-number。</li>
                <li>适用于 MetaboAnalyst 标准导出表或已整理好的单矩阵宽表。</li>
            </ul>
        </div>
        <div class="mf-format-card">
            <div class="mf-format-h">格式 2 · 拟靶向 MRM 宽表 (需后缀)</div>
            <ul class="mf-format-list">
                <li>需配合 Sample Info 表（含样本名与分组列；启用 SERRF 时需含进样顺序列）。</li>
                <li>自动按指标后缀（默认 <code> : 面积</code>）抽取峰面积列并清洗正负离子模式字符。</li>
                <li>自动保留同化合物最高响应离子对，兼容本地与外部 KEGG 映射。</li>
            </ul>
        </div>
        <div class="mf-format-card">
            <div class="mf-format-h">格式 3 · MetDNA 原始宽表 (多模式)</div>
            <ul class="mf-format-list">
                <li>支持同时上传 1–4 个采集模式结果表，并自定义模式标识（RP+/RP-/HILIC+/HILIC-）。</li>
                <li>自动过滤元数据列、识别注释置信等级、保留多候选 KEGG ID 并按单表独立执行 SERRF。</li>
                <li>建议样本名以字母开头并用下划线分隔（如 <code>S01_Ctrl</code>），避免软件自动转义。</li>
            </ul>
        </div>
    </div>
    """, unsafe_allow_html=True)
    st.stop()


# ==========================================
# 辅助函数 1：构建火山图（四边框自适应单屏高度）
# ==========================================
def build_volcano_figure(stats_df, p_th, fc_th, title="Volcano Plot", show_labels=False, top_label_n=10, height=425):
    plot_df = stats_df.copy()
    if 'Source_Mode' not in plot_df.columns:
        plot_df['Source_Mode'] = 'Global'
    if 'Detected_Modes' not in plot_df.columns:
        plot_df['Detected_Modes'] = plot_df['Source_Mode']

    plot_df['Name_With_Mode'] = plot_df['Name'].astype(str) + " [" + plot_df['Source_Mode'].astype(str) + "]"

    hover_dict = {'Source_Mode': True, 'VIP': ':.2f', 'Log2_FC': ':.2f', 'P_Value': ':.2e', 'FDR': ':.2e'}
    if 'QC_RSD' in plot_df.columns and plot_df['QC_RSD'].notna().any():
        hover_dict['QC_RSD'] = ':.1f'

    unique_modes = plot_df['Source_Mode'].astype(str).unique().tolist()
    if len(unique_modes) > 1:
        hover_dict['Detected_Modes'] = True
        fig_vol = px.scatter(
            plot_df, x="Log2_FC", y="-Log10_P", color="Sig", symbol="Source_Mode",
            color_discrete_map=COLOR_PALETTE, symbol_sequence=MODE_SYMBOLS,
            hover_name="Name_With_Mode",
            hover_data=hover_dict
        )
    else:
        fig_vol = px.scatter(
            plot_df, x="Log2_FC", y="-Log10_P", color="Sig",
            color_discrete_map=COLOR_PALETTE,
            hover_name="Name_With_Mode",
            hover_data=hover_dict
        )

    fig_vol.update_traces(marker=dict(size=8.5, opacity=0.86, line=dict(width=0.5, color='#FFFFFF')))
    fig_vol.add_hline(y=-np.log10(p_th), line_dash="dash", line_color="#94A3B8", line_width=1)
    fig_vol.add_vline(x=fc_th, line_dash="dash", line_color="#94A3B8", line_width=1)
    fig_vol.add_vline(x=-fc_th, line_dash="dash", line_color="#94A3B8", line_width=1)

    if show_labels and top_label_n > 0:
        if 'Is_Biomarker' in plot_df.columns:
            sig_sub = plot_df[plot_df['Is_Biomarker'] == True].copy()
        else:
            sig_sub = plot_df[plot_df['Sig'] != 'NS'].copy()
        if sig_sub.empty:
            sig_sub = plot_df[plot_df['Sig'] != 'NS'].copy()
        if not sig_sub.empty:
            top_annot = sig_sub.sort_values(['P_Value', 'VIP'], ascending=[True, False]).head(int(top_label_n))
            for idx_r, (_, r) in enumerate(top_annot.iterrows()):
                ay_offset = -20 if idx_r % 2 == 0 else 20
                fig_vol.add_annotation(
                    x=float(r['Log2_FC']), y=float(r['-Log10_P']),
                    text=f"{r['Name']} [{r['Source_Mode']}]",
                    showarrow=True, arrowhead=1, arrowsize=0.75, arrowwidth=1,
                    arrowcolor="#64748B", ax=0, ay=ay_offset,
                    font=dict(size=9.5, color="#0F172A"),
                    bgcolor="rgba(255,255,255,0.88)",
                    bordercolor="#CBD5E1", borderwidth=0.5
                )

    fig_vol = update_layout_square(fig_vol, title, "Log2 Fold Change", "-Log10 (P-value)", height=height)
    return fig_vol


# ==========================================
# 辅助函数 2：出版级全功能热图生成器（零重叠精准坐标布局）
# ==========================================
def generate_custom_heatmap(
    df_all_unscaled, out_df, group_col, sel_grps,
    scope_mode="pairwise", hm_type="sample_sorted",
    top_n=40, show_row_mode=True, show_cell_values=False
):
    if out_df is None or out_df.empty:
        return None, None, "当前筛选阈值下无显著差异代谢物。"

    valid_mets = [m for m in out_df['Metabolite'].tolist() if m in df_all_unscaled.columns]
    if not valid_mets:
        return None, None, "未在丰度矩阵中匹配到差异代谢物特征列。"

    hm_feats = valid_mets[:min(int(top_n), len(valid_mets))]
    sub_out = out_df.set_index('Metabolite').loc[hm_feats]
    raw_names = sub_out['Name'].astype(str).tolist()
    modes_list = sub_out.get('Source_Mode', pd.Series(['Global']*len(hm_feats), index=hm_feats)).astype(str).tolist()
    display_names = make_unique([format_hm_row_label(n, m, max_chem_len=48) for n, m in zip(raw_names, modes_list)])

    df_scope = df_all_unscaled.copy()
    if scope_mode == "pairwise":
        df_scope = df_scope[df_scope[group_col].isin(sel_grps)].copy()
    elif scope_mode == "all_no_qc":
        df_scope = df_scope[~df_scope[group_col].astype(str).str.lower().str.contains('qc')].copy()

    if len(df_scope) < 2:
        return None, None, "所选样本范围内有效样本数不足 2 个，无法绘制热图。"

    all_present_grps = df_scope[group_col].astype(str).unique().tolist()
    ordered_grps = [g for g in sel_grps if g in all_present_grps] + sorted([g for g in all_present_grps if g not in sel_grps])
    df_scope['__grp_order__'] = df_scope[group_col].astype(str).map({g: idx for idx, g in enumerate(ordered_grps)})
    df_scope = df_scope.sort_values(by=['__grp_order__', 'SampleID']).drop(columns=['__grp_order__']).reset_index(drop=True)

    unique_modes = list(dict.fromkeys(modes_list))
    mode_lut = {m: MODE_COLORS[i % len(MODE_COLORS)] for i, m in enumerate(unique_modes)}
    row_colors_series = pd.Series([mode_lut[m] for m in modes_list], index=display_names) if (show_row_mode and len(unique_modes) > 1) else None

    plt.close('all')
    try:
        do_row_cluster = (len(hm_feats) >= 2)
        do_col_cluster = False
        legend_handles = []
        cbar_title = "Z-Score"

        if hm_type == "correlation":
            if len(hm_feats) < 2:
                return None, None, "至少需要 2 个差异代谢物才能计算相关性热图。"
            mat_vals = df_scope[hm_feats].astype(float)
            mat_vals.columns = display_names
            corr_df = mat_vals.corr(method='pearson').fillna(0)

            do_row_cluster = (len(hm_feats) >= 3)
            do_col_cluster = (len(hm_feats) >= 3)
            cbar_title = "Pearson r"
            fig_side = max(8.0, min(16.5, len(hm_feats) * 0.34 + 3.2))

            g = sns.clustermap(
                corr_df, cmap="RdBu_r", vmin=-1.0, vmax=1.0, center=0,
                row_colors=row_colors_series, col_colors=row_colors_series,
                figsize=(fig_side, fig_side),
                row_cluster=do_row_cluster, col_cluster=do_col_cluster,
                dendrogram_ratio=(0.11, 0.11),
                colors_ratio=0.022,
                annot=(show_cell_values and len(hm_feats) <= 25), fmt=".2f"
            )
            plt.setp(
                g.ax_heatmap.get_xticklabels(),
                rotation=45 if len(hm_feats) <= 22 else 60,
                ha="right", rotation_mode="anchor", fontsize=8.5
            )
            plt.setp(g.ax_heatmap.get_yticklabels(), rotation=0, fontsize=8.5)

            if row_colors_series is not None:
                legend_handles = [mpatches.Patch(color=mode_lut[m], label=f"Mode: {m}") for m in unique_modes]

        elif hm_type == "group_mean":
            grp_means = df_scope.groupby(group_col, sort=False)[hm_feats].mean()
            grp_means = grp_means.loc[[g for g in ordered_grps if g in grp_means.index]]
            hm_raw = grp_means.T.astype(float)
            hm_raw.index = display_names

            row_mean = hm_raw.mean(axis=1)
            row_std = hm_raw.std(axis=1).replace(0, 1.0)
            hm_z = hm_raw.sub(row_mean, axis=0).div(row_std, axis=0).replace([np.inf, -np.inf], np.nan).fillna(0)

            grp_lut = {g: GROUP_COLORS[i % len(GROUP_COLORS)] for i, g in enumerate(ordered_grps)}
            col_colors_series = pd.Series([grp_lut[g] for g in hm_z.columns], index=hm_z.columns)

            fig_w = max(7.0, min(14.0, len(ordered_grps) * 1.15 + 3.8))
            fig_h = max(6.8, min(16.5, len(hm_feats) * 0.32 + 2.8))
            g = sns.clustermap(
                hm_z, z_score=None, cmap="vlag", center=0,
                col_colors=col_colors_series, row_colors=row_colors_series,
                figsize=(fig_w, fig_h),
                row_cluster=do_row_cluster, col_cluster=False,
                dendrogram_ratio=(0.12, 0.01),
                colors_ratio=0.025,
                annot=show_cell_values, fmt=".2f"
            )
            plt.setp(g.ax_heatmap.get_xticklabels(), rotation=0, ha="center", fontsize=10, fontweight='bold')
            plt.setp(g.ax_heatmap.get_yticklabels(), rotation=0, fontsize=9)

            legend_handles = [mpatches.Patch(color=grp_lut[grp], label=f"Group: {grp}") for grp in ordered_grps]
            if row_colors_series is not None:
                legend_handles += [mpatches.Patch(color=mode_lut[m], label=f"Mode: {m}") for m in unique_modes]

        else:
            sample_col_labels = make_unique(df_scope['SampleID'].astype(str).tolist())
            hm_raw = df_scope[hm_feats].T.astype(float)
            hm_raw.columns = sample_col_labels
            hm_raw.index = display_names

            row_mean = hm_raw.mean(axis=1)
            row_std = hm_raw.std(axis=1).replace(0, 1.0)
            hm_z = hm_raw.sub(row_mean, axis=0).div(row_std, axis=0).replace([np.inf, -np.inf], np.nan).fillna(0)

            grp_lut = {g: GROUP_COLORS[i % len(GROUP_COLORS)] for i, g in enumerate(ordered_grps)}
            col_colors_series = pd.Series(
                [grp_lut[str(g)] for g in df_scope[group_col]],
                index=sample_col_labels
            )

            n_samps = len(sample_col_labels)
            do_col_cluster = (hm_type == "sample_clustered") and (n_samps >= 3)
            fig_w = max(8.5, min(19.0, n_samps * 0.34 + 4.2))
            fig_h = max(6.8, min(16.5, len(hm_feats) * 0.32 + 2.8))

            g = sns.clustermap(
                hm_z, z_score=None, cmap="vlag", center=0,
                col_colors=col_colors_series, row_colors=row_colors_series,
                figsize=(fig_w, fig_h),
                row_cluster=do_row_cluster, col_cluster=do_col_cluster,
                dendrogram_ratio=(0.11, 0.10 if do_col_cluster else 0.01),
                colors_ratio=0.024,
                annot=(show_cell_values and n_samps <= 15 and len(hm_feats) <= 25), fmt=".1f"
            )

            rot_angle = 45 if n_samps <= 18 else (60 if n_samps <= 36 else 90)
            ha_mode = "right" if rot_angle < 90 else "center"
            plt.setp(
                g.ax_heatmap.get_xticklabels(),
                rotation=rot_angle, ha=ha_mode,
                rotation_mode="anchor" if rot_angle < 90 else None,
                fontsize=8.5 if n_samps <= 28 else 7.5
            )
            plt.setp(g.ax_heatmap.get_yticklabels(), rotation=0, fontsize=9)

            legend_handles = [mpatches.Patch(color=grp_lut[grp], label=f"Group: {grp}") for grp in ordered_grps]
            if row_colors_series is not None:
                legend_handles += [mpatches.Patch(color=mode_lut[m], label=f"Mode: {m}") for m in unique_modes]

        g.ax_heatmap.set_xlabel("")
        g.ax_heatmap.set_ylabel("")
        if getattr(g, 'ax_row_colors', None) is not None:
            g.ax_row_colors.set_xticks([])
            g.ax_row_colors.set_xlabel("")
        if getattr(g, 'ax_col_colors', None) is not None:
            g.ax_col_colors.set_yticks([])
            g.ax_col_colors.set_ylabel("")
        if not do_col_cluster and getattr(g, 'ax_col_dendrogram', None) is not None:
            g.ax_col_dendrogram.set_visible(False)

        g.fig.canvas.draw()
        hm_box = g.ax_heatmap.get_position()
        left_edge = g.ax_row_dendrogram.get_position().x0 if (do_row_cluster and getattr(g, 'ax_row_dendrogram', None) is not None) else hm_box.x0

        top_edge = hm_box.y1
        if getattr(g, 'ax_col_colors', None) is not None:
            top_edge = max(top_edge, g.ax_col_colors.get_position().y1)
        if do_col_cluster and getattr(g, 'ax_col_dendrogram', None) is not None:
            top_edge = max(top_edge, g.ax_col_dendrogram.get_position().y1)

        if getattr(g, 'ax_cbar', None) is not None:
            cbar_w = 0.016
            cbar_h = min(0.26, hm_box.height * 0.42)
            cbar_x = left_edge - 0.055
            cbar_y = hm_box.y0 + (hm_box.height - cbar_h) * 0.5
            g.ax_cbar.set_position([cbar_x, cbar_y, cbar_w, cbar_h])
            g.ax_cbar.set_ylabel(cbar_title, fontsize=9.5, fontweight='bold', labelpad=6)
            g.ax_cbar.yaxis.set_ticks_position('left')
            g.ax_cbar.yaxis.set_label_position('left')
            g.ax_cbar.tick_params(labelsize=8.5)

        if legend_handles:
            ncol_leg = min(5, max(2, len(legend_handles)))
            g.fig.legend(
                handles=legend_handles,
                loc='lower left',
                bbox_to_anchor=(hm_box.x0, top_edge + 0.02),
                ncol=ncol_leg,
                frameon=True,
                facecolor='white',
                edgecolor='#cccccc',
                fontsize=9
            )

        buf_png = io.BytesIO()
        g.savefig(buf_png, format='png', dpi=300, bbox_inches='tight', pad_inches=0.25)
        png_bytes = buf_png.getvalue()

        buf_pdf = io.BytesIO()
        g.savefig(buf_pdf, format='pdf', dpi=300, bbox_inches='tight', pad_inches=0.25)
        pdf_bytes = buf_pdf.getvalue()

        plt.close(g.fig)
        return png_bytes, pdf_bytes, None
    except Exception as e:
        plt.close('all')
        return None, None, f"热图绘制异常: {str(e)}"


# ==========================================
# 辅助函数 3：单矩阵统计建模与统一四边框图表生成
# ==========================================
def run_single_matrix_modeling(
    df_proc, df_unscaled_log2, feats, meta, group_col,
    sel_grps, case, ctrl, p_th, fc_th, vip_th, vip_show_num,
    equal_var=True, mode_title=""
):
    prefix = f"[{mode_title}] " if mode_title else ""
    df_sub = df_proc[df_proc[group_col].isin(sel_grps)].copy()
    df_log_sub = df_unscaled_log2[df_unscaled_log2[group_col].isin(sel_grps)].copy()

    linear_full = df_unscaled_log2.attrs.get('linear_norm_df', None)
    df_lin_sub = linear_full[linear_full[group_col].isin(sel_grps)].copy() if linear_full is not None else None
    qc_rsd_map = df_unscaled_log2.attrs.get('qc_rsd_map', {})

    if len(df_sub) < 4:
        raise ValueError(f"{prefix}样本数太少 ({len(df_sub)}个)，无法建模。")
    if len(feats) < 2:
        raise ValueError(f"{prefix}有效特征太少 ({len(feats)}个)，无法建模。")

    stats_df = run_pairwise_statistics(
        df_sub, group_col, case, ctrl, feats,
        equal_var=equal_var, df_unscaled_log2=df_log_sub, df_linear_norm=df_lin_sub
    )

    if meta is not None and 'Clean_Name' in meta.columns:
        merge_cols = [c for c in ['Clean_Name', 'Original_Name', 'KEGG_ID', 'Source_Mode', 'Detected_Modes', 'QC_RSD'] if c in meta.columns]
        meta_dedup = meta[~meta.index.duplicated(keep='first')]
        stats_df = stats_df.merge(meta_dedup[merge_cols], left_on='Metabolite', right_index=True, how='left')
        stats_df['Name'] = stats_df['Clean_Name'].fillna(stats_df['Metabolite'])
        if 'Source_Mode' not in stats_df.columns:
            stats_df['Source_Mode'] = mode_title or 'Global'
        else:
            stats_df['Source_Mode'] = stats_df['Source_Mode'].fillna(mode_title or 'Global')
        if 'Detected_Modes' not in stats_df.columns:
            stats_df['Detected_Modes'] = stats_df['Source_Mode']
        else:
            stats_df['Detected_Modes'] = stats_df['Detected_Modes'].fillna(stats_df['Source_Mode'])

        if 'KEGG_ID' in stats_df.columns:
            kegg_str = stats_df['KEGG_ID'].fillna('').astype(str).replace('nan', '').replace('None', '')
            orig_str = stats_df['Original_Name'].fillna(stats_df['Name']).astype(str).str.split('|').str[0].str.strip()
            stats_df['Search_Name'] = np.where(kegg_str != '', orig_str + '|' + kegg_str, orig_str)
        else:
            stats_df['Search_Name'] = stats_df['Original_Name'].fillna(stats_df['Name'])
    else:
        stats_df['Name'] = stats_df['Search_Name'] = stats_df['Metabolite']
        stats_df['Source_Mode'] = mode_title or 'Global'
        stats_df['Detected_Modes'] = stats_df['Source_Mode']

    if 'QC_RSD' not in stats_df.columns:
        stats_df['QC_RSD'] = stats_df['Metabolite'].map(qc_rsd_map)
    else:
        stats_df['QC_RSD'] = stats_df['QC_RSD'].fillna(stats_df['Metabolite'].map(qc_rsd_map))

    stats_df['Sig'] = 'NS'
    stats_df.loc[(stats_df['P_Value'] < p_th) & (stats_df['Log2_FC'] > fc_th), 'Sig'] = 'Up'
    stats_df.loc[(stats_df['P_Value'] < p_th) & (stats_df['Log2_FC'] < -fc_th), 'Sig'] = 'Down'

    y_binary = np.where(df_sub[group_col] == case, 1, -1)
    X_matrix = df_sub[feats].values

    opls = OPLS_DA()
    opls.fit(X_matrix, y_binary)
    corrs, r2_perm, q2_perm, R2Y, Q2 = opls.permutation_test(X_matrix, y_binary, n_permutations=100)

    m_q2, b_q2 = np.polyfit(corrs, q2_perm, 1) if len(corrs) > 0 else (0, 0)
    m_r2, b_r2 = np.polyfit(corrs, r2_perm, 1) if len(corrs) > 0 else (0, 0)

    vip_df = pd.DataFrame({'Metabolite': feats, 'VIP': opls.vip, 'p_corr': opls.p_corr})
    stats_df = stats_df.merge(vip_df, on='Metabolite')
    stats_df['Name_With_Mode'] = stats_df['Name'].astype(str) + " [" + stats_df['Source_Mode'].astype(str) + "]"
    stats_df['Is_Biomarker'] = (stats_df['VIP'] >= vip_th) & (stats_df['P_Value'] < p_th) & (stats_df['Log2_FC'].abs() > fc_th)
    out_df = stats_df[stats_df['Is_Biomarker']].sort_values('VIP', ascending=False).copy()

    # 1. OPLS-DA 得分图
    opls_score_df = pd.DataFrame({
        't1 (Predictive)': opls.t,
        't_ortho (Orthogonal)': opls.t_ortho,
        'Group': df_sub[group_col].values,
        'SampleID': df_sub['SampleID'].values
    })
    fig_opls = px.scatter(
        opls_score_df, x='t1 (Predictive)', y='t_ortho (Orthogonal)',
        color='Group', symbol='Group', hover_data=['SampleID'],
        color_discrete_sequence=GROUP_COLORS
    )
    for i, g in enumerate(list(sel_grps)):
        sub_grp = opls_score_df[opls_score_df['Group'] == g]
        if len(sub_grp) >= 3:
            el_x, el_y = get_ellipse_coordinates(sub_grp['t1 (Predictive)'], sub_grp['t_ortho (Orthogonal)'])
            if el_x is not None:
                fig_opls.add_trace(go.Scatter(
                    x=el_x, y=el_y, mode='lines',
                    line=dict(color=GROUP_COLORS[i % len(GROUP_COLORS)], width=1.8, dash='dash'),
                    showlegend=False, hoverinfo='skip'
                ))
    fig_opls.update_traces(marker=dict(size=12, line=dict(width=1, color='#0F172A'), opacity=0.9))
    fig_opls.add_hline(y=0, line_dash="dash", line_color="#94A3B8", line_width=1)
    fig_opls.add_vline(x=0, line_dash="dash", line_color="#94A3B8", line_width=1)
    fig_opls = update_layout_square(fig_opls, f"{prefix}OPLS-DA Score Plot", "t [1] (Predictive)", "to [1] (Orthogonal)", height=430)

    # 2. 置换检验图（统一四边框）
    fig_perm = go.Figure()
    fig_perm.add_trace(go.Scatter(x=corrs, y=r2_perm, mode='markers', name='R² Perm', marker=dict(color='#0D9488', symbol='circle-open', size=7)))
    fig_perm.add_trace(go.Scatter(x=corrs, y=q2_perm, mode='markers', name='Q² Perm', marker=dict(color='#0284C7', symbol='square-open', size=7)))
    fig_perm.add_trace(go.Scatter(x=[1], y=[R2Y], mode='markers', name=f'R²Y ({R2Y:.2f})', marker=dict(color='#0D9488', symbol='circle', size=11, line=dict(width=1, color='#0F172A'))))
    fig_perm.add_trace(go.Scatter(x=[1], y=[Q2], mode='markers', name=f'Q² ({Q2:.2f})', marker=dict(color='#0284C7', symbol='square', size=11, line=dict(width=1, color='#0F172A'))))
    x_line = np.array([0, 1])
    fig_perm.add_trace(go.Scatter(x=x_line, y=m_r2*x_line + b_r2, mode='lines', name=f'R² Int ({b_r2:.2f})', line=dict(color='#0D9488', dash='dash', width=1.6)))
    fig_perm.add_trace(go.Scatter(x=x_line, y=m_q2*x_line + b_q2, mode='lines', name=f'Q² Int ({b_q2:.2f})', line=dict(color='#0284C7', dash='dash', width=1.6)))
    fig_perm.add_hline(y=0, line_dash="dot", line_color="#94A3B8", line_width=1)
    fig_perm = update_layout_standard(fig_perm, f"{prefix}Permutation Test (n=100)", "Correlation with Original Y", "R² / Q²", height=430, show_legend=True)

    # 3. S-Plot
    splot_df = stats_df.copy()
    sig_label_str = f'VIP≥{vip_th} & P<{p_th}'
    splot_df['Color'] = np.where(splot_df['Is_Biomarker'], sig_label_str, 'NS')
    fig_splot = px.scatter(
        splot_df, x='Log2_FC', y='p_corr', color='Color',
        hover_name='Name_With_Mode', hover_data=['Source_Mode', 'VIP', 'P_Value', 'QC_RSD'],
        color_discrete_map={sig_label_str: '#C81E1E', 'NS': '#CBD5E1'}
    )
    fig_splot.update_traces(marker=dict(size=8, opacity=0.88))
    fig_splot.add_hline(y=0.5, line_dash="dash", line_color="#94A3B8", line_width=1)
    fig_splot.add_hline(y=-0.5, line_dash="dash", line_color="#94A3B8", line_width=1)
    fig_splot = update_layout_square(fig_splot, f"{prefix}OPLS-DA S-Plot", "Log2 Fold Change", "p(corr)", height=430)

    # 4. Top VIP 图（统一四边框）
    top_vip_df = stats_df.sort_values('VIP', ascending=True).tail(vip_show_num).copy()
    top_vip_df['VIP_Label'] = make_unique(top_vip_df['Name_With_Mode'].tolist())
    fig_vip = px.bar(
        top_vip_df, x="VIP", y="VIP_Label", orientation='h',
        color="VIP", hover_data=['Source_Mode', 'Log2_FC', 'P_Value', 'QC_RSD'],
        color_continuous_scale="Blues"
    )
    if vip_th > 0:
        fig_vip.add_vline(x=vip_th, line_dash="dash", line_color="#C81E1E", line_width=1.4)
    fig_vip = update_layout_standard(fig_vip, f"{prefix}Top VIP Scores", "VIP Score", "", height=430, show_legend=False)
    fig_vip.update_layout(coloraxis_showscale=False, margin=dict(l=170, r=24, t=44, b=48))
    fig_vip.update_yaxes(tickfont=dict(size=10))

    # 5. PCA 图
    fig_pca = None
    if len(df_proc) >= 3:
        valid_feats_pca = df_proc[feats].var()[df_proc[feats].var() > 1e-9].index.tolist()
        if len(valid_feats_pca) >= 2:
            X_pca_input = df_proc[valid_feats_pca].values
            pca_all = PCA(n_components=2).fit(X_pca_input)
            pcs_all = pca_all.transform(X_pca_input)
            var_all = pca_all.explained_variance_ratio_
            pca_df_all = pd.DataFrame({'PC1': pcs_all[:, 0], 'PC2': pcs_all[:, 1], 'Group': df_proc[group_col].values, 'SampleID': df_proc['SampleID']})
            fig_pca = px.scatter(
                pca_df_all, x='PC1', y='PC2', color='Group', symbol='Group',
                hover_data=['SampleID'], color_discrete_sequence=GROUP_COLORS
            )
            for i, g in enumerate(sorted(df_proc[group_col].unique())):
                sub_grp = pca_df_all[pca_df_all['Group'] == g]
                if len(sub_grp) >= 3:
                    el_x, el_y = get_ellipse_coordinates(sub_grp['PC1'], sub_grp['PC2'])
                    if el_x is not None:
                        fig_pca.add_trace(go.Scatter(
                            x=el_x, y=el_y, mode='lines',
                            line=dict(color=GROUP_COLORS[i % len(GROUP_COLORS)], width=1.4, dash='dot'),
                            showlegend=False, hoverinfo='skip'
                        ))
            fig_pca.update_traces(marker=dict(size=12, line=dict(width=1, color='#0F172A'), opacity=0.9))
            fig_pca.add_hline(y=0, line_dash="dash", line_color="#94A3B8", line_width=1)
            fig_pca.add_vline(x=0, line_dash="dash", line_color="#94A3B8", line_width=1)
            fig_pca = update_layout_square(fig_pca, f"{prefix}PCA Score Plot", f"PC1 ({var_all[0]:.1%})", f"PC2 ({var_all[1]:.1%})", height=435)

    # 6. 默认火山图
    fig_vol = build_volcano_figure(stats_df, p_th, fc_th, title=f"{prefix}Volcano Plot", show_labels=False, top_label_n=10, height=425)

    return {
        'df_sub': df_sub, 'stats_df': stats_df, 'out_df': out_df,
        'R2Y': R2Y, 'Q2': Q2, 'b_q2': b_q2,
        'fig_opls': fig_opls, 'fig_perm': fig_perm, 'fig_splot': fig_splot,
        'fig_vip': fig_vip, 'fig_pca': fig_pca, 'fig_vol': fig_vol
    }


# ==========================================
# 辅助函数 4：参数配置表单渲染器（首次主区直出，出报告后收进顶栏 Popover）
# ==========================================
def render_analysis_form(raw_df, mode_count, has_qc_in_data, in_popover=False):
    lp = st.session_state.get('last_params', {})
    non_num = raw_df.select_dtypes(exclude=[np.number]).columns.tolist()
    default_grp_col = lp.get('group_col', 'Group' if 'Group' in non_num else non_num[0])
    grp_col_idx = non_num.index(default_grp_col) if default_grp_col in non_num else 0

    integ_opts = [
        "模式 A：单模式独立归一化 → 跨模式优选去重 → 全局统一建模 (临床/机器学习)",
        "模式 B：各模式独立统计建模 → 差异代谢物去重合并 → 通路富集 (JHM 经典流派)"
    ]
    bg_opts = [
        "物种全库参考背景 (同 MetaboAnalyst 默认，高灵敏度)",
        "本次实验实测背景 (严格模式，仅以检出代谢物为分母 N)"
    ]
    miss_rule_opts = [
        "组内修正过滤 (任一对比组内缺失率 ≤ 阈值即保留，推荐)",
        "对比组全局过滤 (同 MetaboAnalyst 默认)"
    ]
    impute_opts = [
        "1/5 Min (LoD, 同 MetaboAnalyst 默认)",
        "1/2 Min",
        "KNN (K近邻插补)",
        "mean (均值)",
        "zero (极小常数)"
    ]
    norm_opts = ["PQN", "Median", "Sum", "None"]
    scale_opts = ["Pareto", "Auto", "None"]
    ttest_opts = [
        "Student's t-test (方差齐性, 同 MetaboAnalyst 默认)",
        "Welch's t-test (方差不齐)"
    ]

    with st.form(key='analysis_form'):
        if not in_popover:
            st.markdown('<div class="mf-card-h">实验设计与统计参数配置</div><div class="mf-card-sub">确认对比组别与质控阈值后执行分析；分析完成后本面板将自动收纳至右上角「参数与阈值配置」按钮中，确保主屏零滚动呈现报告。</div>', unsafe_allow_html=True)

        # 第一区：核心实验对比与筛选阈值
        cur_grps = sorted(raw_df[default_grp_col].astype(str).unique()) if default_grp_col in raw_df.columns else []
        default_grps = [g for g in cur_grps if 'qc' not in g.lower()][:2]
        if len(default_grps) < 2:
            default_grps = cur_grps[:2]
        saved_sel = [g for g in lp.get('sel_grps', default_grps) if g in cur_grps]
        if len(saved_sel) < 2:
            saved_sel = default_grps

        if in_popover:
            c_g1, c_g2 = st.columns([1, 2])
            group_col = c_g1.selectbox("分组列", non_num, index=grp_col_idx)
            sel_grps = c_g2.multiselect("选择对比组 (限 2 组)", cur_grps, default=saved_sel)
            c_cc1, c_cc2 = st.columns(2)
            case_idx = list(sel_grps).index(lp['case']) if lp.get('case') in sel_grps else 0
            ctrl_idx = list(sel_grps).index(lp['ctrl']) if lp.get('ctrl') in sel_grps else (1 if len(sel_grps) > 1 else 0)
            case = c_cc1.selectbox("Case 组 (分子)", list(sel_grps), index=case_idx if sel_grps else None)
            ctrl = c_cc2.selectbox("Control 组 (分母)", list(sel_grps), index=ctrl_idx if sel_grps else None)
            c_th1, c_th2, c_th3 = st.columns(3)
            p_th = c_th1.number_input("P-value", value=float(lp.get('p_th', 0.05)), step=0.01)
            fc_th = c_th2.number_input("Log2 FC", value=float(lp.get('fc_th', 0.58)), step=0.10)
            vip_th = c_th3.number_input("VIP 阈值", value=float(lp.get('vip_th', 1.0)), min_value=0.0, step=0.10)
        else:
            c_r1, c_r2, c_r3, c_r4 = st.columns([0.9, 1.8, 1.0, 1.0])
            group_col = c_r1.selectbox("分组列", non_num, index=grp_col_idx)
            sel_grps = c_r2.multiselect("选择对比组 (限 2 组)", cur_grps, default=saved_sel)
            case_idx = list(sel_grps).index(lp['case']) if lp.get('case') in sel_grps else 0
            ctrl_idx = list(sel_grps).index(lp['ctrl']) if lp.get('ctrl') in sel_grps else (1 if len(sel_grps) > 1 else 0)
            case = c_r3.selectbox("Case 组 (分子)", list(sel_grps), index=case_idx if sel_grps else None)
            ctrl = c_r4.selectbox("Control 组 (分母)", list(sel_grps), index=ctrl_idx if sel_grps else None)

            c_th1, c_th2, c_th3, c_th4 = st.columns([1, 1, 1, 2])
            p_th = c_th1.number_input("P-value 阈值", value=float(lp.get('p_th', 0.05)), step=0.01)
            fc_th = c_th2.number_input("Log2 FC 阈值", value=float(lp.get('fc_th', 0.58)), step=0.10, help="0.58 对应 1.5 倍，1.0 对应 2.0 倍")
            vip_th = c_th3.number_input("VIP 阈值 (设0仅看单变量)", value=float(lp.get('vip_th', 1.0)), min_value=0.0, step=0.10)
            integration_mode = c_th4.selectbox(
                "多模式整合策略",
                integ_opts,
                index=lp.get('integ_idx', 0),
                disabled=(mode_count <= 1)
            )

        if in_popover:
            integration_mode = st.selectbox(
                "多模式整合策略",
                integ_opts,
                index=lp.get('integ_idx', 0),
                disabled=(mode_count <= 1)
            )

        # 第二区：数据预处理、QC 质控与 KEGG 背景
        with st.expander("数据预处理与 QC 质控参数 (已对齐 MetaboAnalyst 标准)", expanded=(not in_popover)):
            if in_popover:
                cq1, cq2 = st.columns(2)
                use_qc_rsd_filter = cq1.checkbox("启用 QC RSD% 过滤", value=lp.get('use_qc_rsd_filter', has_qc_in_data))
                qc_rsd_th = cq2.slider("QC RSD% 阈值", 5.0, 100.0, float(lp.get('qc_rsd_th', 30.0)), step=5.0)
                cm1, cm2 = st.columns(2)
                miss_th = cm1.slider("对比组缺失率阈值", 0.0, 1.0, float(lp.get('miss_th', 0.50)), step=0.05)
                miss_filter_rule = cm2.selectbox("缺失率规则", miss_rule_opts, index=lp.get('miss_rule_idx', 0))
                cn1, cn2 = st.columns(2)
                impute_label = cn1.selectbox("缺失值填充", impute_opts, index=lp.get('impute_idx', 0))
                norm_m = cn2.selectbox("样本归一化", norm_opts, index=lp.get('norm_idx', 0))
                cs1, cs2 = st.columns(2)
                scale_m = cs1.selectbox("特征缩放", scale_opts, index=lp.get('scale_idx', 0))
                ttest_var_label = cs2.selectbox("T 检验方差假设", ttest_opts, index=lp.get('ttest_idx', 0))
                do_log = st.checkbox("Log2 对数转化 (FC 仍在线性归一化尺度计算)", value=lp.get('do_log', True))
            else:
                cq1, cq2, cq3, cq4 = st.columns([1.15, 1.25, 1.25, 1.45])
                use_qc_rsd_filter = cq1.checkbox("启用 QC RSD% 过滤", value=lp.get('use_qc_rsd_filter', has_qc_in_data), help="要求在 QC 中检出率 ≥ 50% 且 RSD% ≤ 阈值。")
                qc_rsd_th = cq2.slider("QC RSD% 阈值 (%)", 5.0, 100.0, float(lp.get('qc_rsd_th', 30.0)), step=5.0)
                miss_th = cq3.slider("对比组缺失率阈值", 0.0, 1.0, float(lp.get('miss_th', 0.50)), step=0.05)
                miss_filter_rule = cq4.selectbox("缺失率评估规则", miss_rule_opts, index=lp.get('miss_rule_idx', 0))

                cp1, cp2, cp3, cp4 = st.columns(4)
                impute_label = cp1.selectbox("缺失值填充方法", impute_opts, index=lp.get('impute_idx', 0))
                norm_m = cp2.selectbox("样本归一化", norm_opts, index=lp.get('norm_idx', 0))
                scale_m = cp3.selectbox("多变量特征缩放", scale_opts, index=lp.get('scale_idx', 0))
                ttest_var_label = cp4.selectbox("T 检验方差假设", ttest_opts, index=lp.get('ttest_idx', 0))
                do_log = st.checkbox("Log2 对数转化 (Log2_FC 严格在归一化线性尺度计算算术均值比值，与 MetaboAnalyst 一致)", value=lp.get('do_log', True))

        # 第三区：KEGG 富集与图表细节设置
        with st.expander("KEGG 通路背景与图表展示参数", expanded=False):
            kegg_bg_option = st.radio("KEGG 超几何富集背景 (Universe)", bg_opts, index=lp.get('bg_idx', 0))
            include_signaling_pw = st.checkbox(
                "纳入生理/信号/转运相关代谢通路 (如铁死亡、胆固醇代谢、ABC转运、植物激素信号等)",
                value=lp.get('include_signaling_pw', True)
            )
            ct1, ct2, ct3 = st.columns(3)
            vip_show_num = ct1.slider("VIP 展示数", 10, 50, int(lp.get('vip_show_num', 25)))
            nomo_num = ct2.slider("列线图标志物数", 2, 8, int(lp.get('nomo_num', 4)))
            pw_show_num = ct3.slider("网络图通路数", 5, 30, int(lp.get('pw_show_num', 15)))

        submit_lbl = "应用参数并重新分析" if in_popover else "执行综合代谢组学分析"
        submit_button = st.form_submit_button(label=submit_lbl, width='stretch')

    params = {
        'group_col': group_col, 'sel_grps': sel_grps, 'case': case, 'ctrl': ctrl,
        'p_th': p_th, 'fc_th': fc_th, 'vip_th': vip_th,
        'integration_mode': integration_mode, 'integ_idx': integ_opts.index(integration_mode),
        'kegg_bg_option': kegg_bg_option, 'bg_idx': bg_opts.index(kegg_bg_option),
        'include_signaling_pw': include_signaling_pw,
        'use_qc_rsd_filter': use_qc_rsd_filter, 'qc_rsd_th': qc_rsd_th,
        'miss_th': miss_th, 'miss_filter_rule': miss_filter_rule, 'miss_rule_idx': miss_rule_opts.index(miss_filter_rule),
        'impute_label': impute_label, 'impute_idx': impute_opts.index(impute_label),
        'norm_m': norm_m, 'norm_idx': norm_opts.index(norm_m),
        'scale_m': scale_m, 'scale_idx': scale_opts.index(scale_m),
        'ttest_var_label': ttest_var_label, 'ttest_idx': ttest_opts.index(ttest_var_label),
        'do_log': do_log,
        'vip_show_num': vip_show_num, 'nomo_num': nomo_num, 'pw_show_num': pw_show_num
    }
    return submit_button, params


# ==========================================
# 3. 顶部单行命令栏 + 参数表单路由
# ==========================================
raw_df = st.session_state.raw_df
mode_datasets = st.session_state.get('mode_datasets', [])
mode_count = len(mode_datasets)
has_analysis = 'analysis_res' in st.session_state

_default_gcol = st.session_state.last_params.get('group_col', 'Group' if 'Group' in raw_df.columns else raw_df.select_dtypes(exclude=[np.number]).columns[0])
all_grp_vals = raw_df[_default_gcol].astype(str).unique().tolist() if _default_gcol in raw_df.columns else []
has_qc_in_data = any('qc' in g.lower() for g in all_grp_vals)

# 构造顶部状态胶囊
mode_names_str = " / ".join([m_name for _, _, m_name in mode_datasets]) if mode_count > 1 else (mode_datasets[0][2] if mode_datasets else "Single")
n_samples_tot = len(raw_df)
n_feats_tot = len(raw_df.columns) - 3

if has_analysis:
    res_head = st.session_state['analysis_res']
    mode_tag_str = "模式 B · 独立建模" if res_head.get('use_mode_b') else "模式 A · 全局建模"
    topbar_pills = (
        f'<span class="mf-meta-pill-blue">{res_head["case"]} vs {res_head["ctrl"]}</span>'
        f'<span class="mf-meta-pill">{mode_tag_str}</span>'
        f'<span class="mf-meta-pill">{n_samples_tot} 样本 × {n_feats_tot} 唯一特征</span>'
        f'<span class="mf-meta-pill">KEGG: {species_code.upper()}</span>'
    )
    c_top1, c_top2, c_top3 = st.columns([4.6, 1.25, 1.05])
else:
    topbar_pills = (
        f'<span class="mf-meta-pill-blue">{n_samples_tot} 样本 × {n_feats_tot} 唯一代谢物</span>'
        f'<span class="mf-meta-pill">采集模式 ({mode_count}): {mode_names_str}</span>'
        f'<span class="mf-meta-pill">KEGG: {species_code.upper()}</span>'
    )
    c_top1, c_top3 = st.columns([5.85, 1.05])
    c_top2 = None

with c_top1:
    st.markdown(
        f'<div class="mf-topbar">'
        f'<span class="mf-topbar-title">MetaFlow Studio</span>'
        f'<span class="mf-pro-pill">PRO</span>'
        f'{topbar_pills}'
        f'</div>',
        unsafe_allow_html=True
    )

submit_button = False
form_params = None

if has_analysis and c_top2 is not None:
    with c_top2:
        with st.popover("参数与阈值配置", width='stretch'):
            submit_button, form_params = render_analysis_form(raw_df, mode_count, has_qc_in_data, in_popover=True)

with c_top3:
    st.download_button(
        "导出合并矩阵",
        raw_df.to_csv(index=False).encode('utf-8-sig'),
        "MetaFlow_Merged_Matrix.csv",
        "text/csv",
        width='stretch'
    )

if not has_analysis:
    with st.container(border=True):
        submit_button, form_params = render_analysis_form(raw_df, mode_count, has_qc_in_data, in_popover=False)


# ==========================================
# 4. 执行核心分析计算（模式 A / 模式 B 双轨）
# ==========================================
if submit_button and form_params is not None:
    group_col = form_params['group_col']
    sel_grps = form_params['sel_grps']
    case = form_params['case']
    ctrl = form_params['ctrl']
    p_th = form_params['p_th']
    fc_th = form_params['fc_th']
    vip_th = form_params['vip_th']
    integration_mode = form_params['integration_mode']
    kegg_bg_option = form_params['kegg_bg_option']
    include_signaling_pw = form_params['include_signaling_pw']
    use_qc_rsd_filter = form_params['use_qc_rsd_filter']
    qc_rsd_th = form_params['qc_rsd_th']
    miss_th = form_params['miss_th']
    miss_filter_rule = form_params['miss_filter_rule']
    impute_label = form_params['impute_label']
    norm_m = form_params['norm_m']
    scale_m = form_params['scale_m']
    ttest_var_label = form_params['ttest_var_label']
    do_log = form_params['do_log']
    vip_show_num = form_params['vip_show_num']
    nomo_num = form_params['nomo_num']
    pw_show_num = form_params['pw_show_num']

    st.session_state['last_params'] = form_params

    if len(sel_grps) != 2 or case == ctrl:
        st.error("必须选择 2 个不同的对比组。")
        st.stop()

    plt.close('all')
    use_mode_b = integration_mode.startswith("模式 B") and (len(mode_datasets) > 1)
    bg_mode_key = "reference" if kegg_bg_option.startswith("物种全库") else "experimental"
    filter_mode_code = 'per_group' if miss_filter_rule.startswith("组内修正") else 'global'
    equal_var_flag = ttest_var_label.startswith("Student")
    impute_code_map = {
        "1/5 Min (LoD, 同 MetaboAnalyst 默认)": "lod_1_5",
        "1/2 Min": "min",
        "KNN (K近邻插补)": "KNN",
        "mean (均值)": "mean",
        "zero (极小常数)": "zero"
    }
    impute_m = impute_code_map.get(impute_label, "lod_1_5")

    analysis_succeeded = False
    with st.spinner("正在运行代谢组学质控、统计建模与 KEGG 通路分析引擎..."):
        try:
            mode_results = {}
            mode_summary_rows = []
            combined_all_stats = None
            total_qc_removed = 0

            if not use_mode_b:
                # 轨道 A：单模式独立质控与归一化 -> 跨模式优选去重 -> 全局统一建模
                if len(mode_datasets) > 1:
                    normed_mode_list = []
                    for m_df, m_meta, m_tag in mode_datasets:
                        m_norm, m_feats = data_cleaning_pipeline(
                            m_df, group_col, missing_thresh=miss_th,
                            impute_method=impute_m, norm_method=norm_m,
                            log_transform=False, scale_method='None',
                            target_groups=sel_grps, filter_mode=filter_mode_code,
                            use_qc_rsd=use_qc_rsd_filter, qc_rsd_thresh=qc_rsd_th, qc_label=qc_label
                        )
                        total_qc_removed += m_norm.attrs.get('qc_filtered_out_count', 0)
                        m_rsd_map = m_norm.attrs.get('qc_rsd_map', {})
                        m_meta_sub = m_meta.loc[m_meta.index.intersection(m_feats)].copy()
                        m_meta_sub['QC_RSD'] = m_meta_sub.index.map(m_rsd_map)
                        normed_mode_list.append((m_norm, m_meta_sub, m_tag))

                    merged_norm_df, meta, err = merge_multiple_dfs(normed_mode_list)
                    if err:
                        raise RuntimeError(err)
                    grp_map = dict(zip(st.session_state.raw_df['SampleID'], st.session_state.raw_df[group_col]))
                    merged_norm_df[group_col] = merged_norm_df['SampleID'].map(grp_map).fillna('Unknown')
                    df_proc, feats, df_unscaled_log2 = data_cleaning_pipeline(
                        merged_norm_df, group_col, missing_thresh=1.0,
                        impute_method=impute_m, norm_method='None',
                        log_transform=do_log, scale_method=scale_m,
                        return_unscaled=True, target_groups=sel_grps, filter_mode=filter_mode_code,
                        use_qc_rsd=False
                    )
                else:
                    raw_df_cur = st.session_state.raw_df
                    meta = st.session_state.feature_meta
                    df_proc, feats, df_unscaled_log2 = data_cleaning_pipeline(
                        raw_df_cur, group_col, missing_thresh=miss_th,
                        impute_method=impute_m, norm_method=norm_m,
                        log_transform=do_log, scale_method=scale_m,
                        return_unscaled=True, target_groups=sel_grps, filter_mode=filter_mode_code,
                        use_qc_rsd=use_qc_rsd_filter, qc_rsd_thresh=qc_rsd_th, qc_label=qc_label
                    )
                    total_qc_removed = df_unscaled_log2.attrs.get('qc_filtered_out_count', 0)

                global_res = run_single_matrix_modeling(
                    df_proc, df_unscaled_log2, feats, meta, group_col,
                    sel_grps, case, ctrl, p_th, fc_th, vip_th, vip_show_num,
                    equal_var=equal_var_flag
                )
                df_sub = global_res['df_sub']
                df_all_unscaled = df_unscaled_log2.copy()
                stats_df = global_res['stats_df']
                out_df = global_res['out_df']
                R2Y, Q2, b_q2 = global_res['R2Y'], global_res['Q2'], global_res['b_q2']
                fig_opls, fig_perm = global_res['fig_opls'], global_res['fig_perm']
                fig_splot, fig_vip = global_res['fig_splot'], global_res['fig_vip']
                fig_pca, fig_vol = global_res['fig_pca'], global_res['fig_vol']
                bg_universe_list = stats_df['Search_Name'].unique().tolist()
                integration_label = "模式 A：单模式独立质控与归一化 ➔ 跨模式优选去重 ➔ 全局统一建模"
                best_mode_name = "全局模型"

            else:
                # 轨道 B：各模式独立质控与统计建模 -> 差异物去重合并 -> 通路富集
                all_mode_out_dfs = []
                all_mode_stats_dfs = []
                all_mode_bg_names = set()
                scaled_sub_dfs = []
                unscaled_all_dfs = []

                for m_df, m_meta, m_tag in mode_datasets:
                    n_raw_m = len([c for c in m_df.columns if c not in ['SampleID', 'Group', 'Source_Files']])
                    m_proc, m_feats, m_unscaled_log2 = data_cleaning_pipeline(
                        m_df, group_col, missing_thresh=miss_th,
                        impute_method=impute_m, norm_method=norm_m,
                        log_transform=do_log, scale_method=scale_m,
                        return_unscaled=True, target_groups=sel_grps, filter_mode=filter_mode_code,
                        use_qc_rsd=use_qc_rsd_filter, qc_rsd_thresh=qc_rsd_th, qc_label=qc_label
                    )
                    m_qc_removed = m_unscaled_log2.attrs.get('qc_filtered_out_count', 0)
                    total_qc_removed += m_qc_removed

                    m_res = run_single_matrix_modeling(
                        m_proc, m_unscaled_log2, m_feats, m_meta, group_col,
                        sel_grps, case, ctrl, p_th, fc_th, vip_th, vip_show_num,
                        equal_var=equal_var_flag, mode_title=m_tag
                    )
                    mode_results[m_tag] = m_res

                    n_up = int((m_res['out_df']['Log2_FC'] > 0).sum()) if not m_res['out_df'].empty else 0
                    n_down = int((m_res['out_df']['Log2_FC'] < 0).sum()) if not m_res['out_df'].empty else 0
                    diag_str = "优秀" if (m_res['b_q2'] < 0.05 and m_res['Q2'] > 0.5) else ("局部差异(未过拟合)" if m_res['b_q2'] < 0.05 else "过拟合风险")
                    mode_summary_rows.append({
                        '采集模式': m_tag,
                        '原始特征数': n_raw_m,
                        'QC剔除': m_qc_removed,
                        '清洗保留特征数': len(m_feats),
                        '显著差异物总数': len(m_res['out_df']),
                        '上调 (Up)': n_up,
                        '下调 (Down)': n_down,
                        'R2Y': m_res['R2Y'],
                        'Q2': m_res['Q2'],
                        'Q2截距': m_res['b_q2'],
                        '模型诊断': diag_str
                    })
                    all_mode_bg_names.update(m_res['stats_df']['Search_Name'].dropna().unique().tolist())
                    all_mode_stats_dfs.append(m_res['stats_df'])
                    if not m_res['out_df'].empty:
                        all_mode_out_dfs.append(m_res['out_df'])

                    m_sub_idx = m_res['df_sub'].drop_duplicates(subset=['SampleID']).set_index('SampleID')
                    scaled_sub_dfs.append((m_sub_idx, m_feats))

                    m_all_idx = m_unscaled_log2.drop_duplicates(subset=['SampleID']).set_index('SampleID')
                    unscaled_all_dfs.append((m_all_idx, m_feats))

                if all_mode_stats_dfs:
                    combined_all_stats = pd.concat(all_mode_stats_dfs, ignore_index=True)

                if all_mode_out_dfs:
                    combined_sig = pd.concat(all_mode_out_dfs, ignore_index=True)
                    sig_modes_map = combined_sig.groupby('Name')['Source_Mode'].apply(lambda s: ", ".join(list(dict.fromkeys(s.astype(str))))).to_dict()
                    combined_sig = combined_sig.sort_values(['P_Value', 'VIP'], ascending=[True, False])
                    out_df = combined_sig.drop_duplicates(subset=['Name'], keep='first').copy()
                    out_df['Detected_Modes'] = out_df['Name'].map(sig_modes_map)
                    out_df['Name_With_Mode'] = out_df['Name'].astype(str) + " [" + out_df['Source_Mode'].astype(str) + "]"
                    out_df = out_df.sort_values('VIP', ascending=False).reset_index(drop=True)
                else:
                    out_df = pd.DataFrame(columns=['Metabolite', 'Name', 'Name_With_Mode', 'Search_Name', 'Source_Mode', 'Detected_Modes', 'QC_RSD', 'Log2_FC', 'P_Value', 'FDR', 'VIP', 'p_corr'])

                base_sub = mode_results[list(mode_results.keys())[0]]['df_sub'][['SampleID', group_col]].drop_duplicates(subset=['SampleID']).set_index('SampleID')
                feat_frames = [s_df[s_feats] for s_df, s_feats in scaled_sub_dfs]
                df_sub = pd.concat([base_sub] + feat_frames, axis=1, join='outer').fillna(0).reset_index()

                base_all = st.session_state.raw_df[['SampleID', group_col]].drop_duplicates(subset=['SampleID']).set_index('SampleID')
                all_feat_frames = [u_df[u_feats] for u_df, u_feats in unscaled_all_dfs]
                df_all_unscaled = pd.concat([base_all] + all_feat_frames, axis=1, join='outer').fillna(0).reset_index()
                stats_df = combined_all_stats if combined_all_stats is not None else pd.DataFrame()

                best_m = max(mode_results.keys(), key=lambda k: mode_results[k]['Q2'])
                best_mode_name = best_m
                R2Y, Q2, b_q2 = mode_results[best_m]['R2Y'], mode_results[best_m]['Q2'], mode_results[best_m]['b_q2']
                fig_opls, fig_perm = mode_results[best_m]['fig_opls'], mode_results[best_m]['fig_perm']
                fig_splot, fig_pca = mode_results[best_m]['fig_splot'], mode_results[best_m]['fig_pca']
                fig_vol = build_volcano_figure(combined_all_stats, p_th, fc_th, title="Combined Volcano Plot (All Modes)", show_labels=False) if combined_all_stats is not None else mode_results[best_m]['fig_vol']

                if not out_df.empty:
                    top_vip_merged = out_df.sort_values('VIP', ascending=True).tail(vip_show_num).copy()
                    top_vip_merged['Display_Name'] = make_unique(top_vip_merged['Name_With_Mode'].tolist())
                    fig_vip = px.bar(
                        top_vip_merged, x="VIP", y="Display_Name", orientation='h',
                        color="VIP", hover_data=['Detected_Modes', 'Log2_FC', 'P_Value', 'QC_RSD'],
                        color_continuous_scale="Blues"
                    )
                    if vip_th > 0:
                        fig_vip.add_vline(x=vip_th, line_dash="dash", line_color="#C81E1E", line_width=1.4)
                    fig_vip = update_layout_standard(fig_vip, "Merged Top Biomarkers VIP (Across Modes)", "VIP Score", "", height=430, show_legend=False)
                    fig_vip.update_layout(coloraxis_showscale=False, margin=dict(l=170, r=24, t=44, b=48))
                    fig_vip.update_yaxes(tickfont=dict(size=10))
                else:
                    fig_vip = mode_results[best_m]['fig_vip']

                bg_universe_list = list(all_mode_bg_names)
                integration_label = "模式 B：各采集模式独立质控与统计建模 ➔ 差异代谢物去重合并 (JHM 经典流派)"

            mode_summary_df = pd.DataFrame(mode_summary_rows) if mode_summary_rows else None

            # 下游 1：默认热图（嵌入离线 HTML 报告）
            hm_base64 = ""
            png_bytes_init, _, _ = generate_custom_heatmap(
                df_all_unscaled, out_df, group_col, sel_grps,
                scope_mode="pairwise", hm_type="sample_sorted", top_n=40, show_row_mode=True
            )
            if png_bytes_init:
                hm_base64 = base64.b64encode(png_bytes_init).decode('utf-8')

            # 下游 2：诊断列线图 (Nomogram)
            fig_nomogram = None
            nomo_panel_df = pd.DataFrame()
            sig_mets = [m for m in out_df['Metabolite'].tolist() if m in df_sub.columns]
            if len(sig_mets) >= 2:
                try:
                    nomo_sub_df = out_df[out_df['Metabolite'].isin(sig_mets)].head(min(nomo_num, len(sig_mets)))
                    nomo_panel_df = nomo_sub_df.copy()
                    nomo_labels = nomo_sub_df.get('Name_With_Mode', nomo_sub_df['Name']).tolist()
                    fig_nomogram = plot_nomogram(df_sub, nomo_sub_df['Metabolite'].tolist(), nomo_labels, group_col, case)
                except Exception:
                    pass

            # 下游 3：KEGG 通路富集与机制网络图
            pathway_df, filtered_db_df, fig_pathway, fig_network = pd.DataFrame(), pd.DataFrame(), None, None
            sig_mets_fullnames = out_df['Search_Name'].dropna().unique().tolist()
            if sig_mets_fullnames:
                pathway_df, filtered_db_df = run_pathway_enrichment(
                    sig_mets_fullnames, bg_universe_list,
                    custom_db_source=custom_pathway_file if custom_pathway_file else db_filename,
                    bg_mode=bg_mode_key,
                    include_signaling=include_signaling_pw
                )
                if not pathway_df.empty and 'Error' not in pathway_df.columns:
                    plot_pw_df = pathway_df[pathway_df['Hits'] > 0].head(pw_show_num)
                    pw_hover = {'Hit_Metabolites': True, 'P_Value': ':.4f', 'FDR': ':.4f'}
                    if 'Category' in plot_pw_df.columns:
                        pw_hover['Category'] = True
                    fig_pathway = px.scatter(
                        plot_pw_df, x='Enrichment_Factor', y='-Log10_P', size='Hits', color='P_Value',
                        hover_name='Pathway', hover_data=pw_hover,
                        color_continuous_scale='Reds_r', size_max=34
                    )
                    fig_pathway.update_traces(marker=dict(line=dict(width=1, color='#0F172A'), opacity=0.82))
                    fig_pathway.add_hline(y=-np.log10(0.05), line_dash="dash", line_color="#94A3B8", line_width=1)
                    fig_pathway = update_layout_standard(
                        fig_pathway,
                        f"KEGG Pathway Enrichment ({species_code.upper()})",
                        "Enrichment Factor", "-Log10 (P-value)",
                        height=430, show_legend=False
                    )
                    fig_pathway.update_layout(margin=dict(l=64, r=60, t=44, b=48))

                    sig_pws = pathway_df[pathway_df['P_Value'] < 0.05].head(pw_show_num)
                    if sig_pws.empty:
                        sig_pws = pathway_df.head(min(5, len(pathway_df)))
                    if not sig_pws.empty:
                        G = nx.Graph()
                        fc_dict = {}
                        mode_dict = {}
                        for _, r_row in out_df.iterrows():
                            k1 = str(r_row['Name']).split(';')[0].strip()
                            k2 = str(r_row['Search_Name']).split('|')[0].split(';')[0].strip()
                            fc_dict[k1] = r_row['Log2_FC']
                            fc_dict[k2] = r_row['Log2_FC']
                            mode_dict[k1] = r_row.get('Source_Mode', '')
                            mode_dict[k2] = r_row.get('Source_Mode', '')

                        for _, row in sig_pws.iterrows():
                            pw_name = row['Pathway']
                            G.add_node(pw_name, node_type='pathway', size=max(16, min(34, -np.log10(row['P_Value']) * 9)), disp_name=pw_name)
                            if pd.notna(row['Hit_Metabolites']) and str(row['Hit_Metabolites']).strip() != "":
                                for hit in [m.strip() for m in str(row['Hit_Metabolites']).split(',') if m.strip()]:
                                    fc_val = fc_dict.get(hit, 0.0)
                                    m_tag_str = mode_dict.get(hit, '')
                                    disp_label = f"{hit} [{m_tag_str}]" if m_tag_str else hit
                                    G.add_node(hit, node_type='metabolite', size=11, fc=fc_val, disp_name=disp_label)
                                    G.add_edge(pw_name, hit)

                        if len(G.nodes) > 0:
                            pos = nx.spring_layout(G, k=0.75, seed=42)
                            edge_x, edge_y = [], []
                            for e0, e1 in G.edges():
                                edge_x.extend([pos[e0][0], pos[e1][0], None])
                                edge_y.extend([pos[e0][1], pos[e1][1], None])

                            edge_trace = go.Scatter(x=edge_x, y=edge_y, mode='lines', line=dict(width=1.2, color='#CBD5E1'), hoverinfo='none')
                            node_trace = go.Scatter(
                                x=[pos[n][0] for n in G.nodes()],
                                y=[pos[n][1] for n in G.nodes()],
                                mode='markers+text',
                                text=[G.nodes[n].get('disp_name', n) for n in G.nodes()],
                                textposition="top center",
                                textfont=dict(size=10, color='#1E293B'),
                                marker=dict(
                                    symbol=['square' if G.nodes[n]['node_type'] == 'pathway' else 'circle' for n in G.nodes()],
                                    color=['#F59E0B' if G.nodes[n]['node_type'] == 'pathway' else ('#C81E1E' if G.nodes[n]['fc'] >= 0 else '#1D4ED8') for n in G.nodes()],
                                    size=[G.nodes[n]['size'] for n in G.nodes()],
                                    line_width=1.2, line_color='#0F172A'
                                )
                            )
                            fig_network = go.Figure(data=[edge_trace, node_trace])
                            fig_network.update_layout(
                                template="simple_white",
                                autosize=True,
                                height=445,
                                margin=dict(l=20, r=20, t=44, b=20),
                                title={'text': "<b>Mechanism Network (Pathway - Metabolite [Mode])</b>", 'y': 0.96, 'x': 0.5, 'xanchor': 'center', 'font': {'size': 13.5, 'color': '#0F2C59'}},
                                showlegend=False,
                                xaxis=dict(showgrid=False, zeroline=False, showticklabels=False, mirror=True, showline=True, linecolor='#E2E8F0'),
                                yaxis=dict(showgrid=False, zeroline=False, showticklabels=False, mirror=True, showline=True, linecolor='#E2E8F0'),
                                paper_bgcolor='#FFFFFF',
                                plot_bgcolor='#FFFFFF'
                            )

            if mode_summary_df is not None and '清洗保留特征数' in mode_summary_df.columns:
                mode_summary_df['特征数'] = mode_summary_df['清洗保留特征数']

            html_report = generate_offline_html(
                case, ctrl, feats if not use_mode_b else [], p_th, fc_th, norm_m, scale_m, R2Y, Q2, b_q2,
                out_df, pathway_df, fig_opls, fig_perm, fig_splot, fig_vip, fig_vol, fig_pca,
                hm_base64, fig_nomogram, fig_pathway, fig_network, vip_show_num, pw_show_num, nomo_num,
                mode_results=mode_results if use_mode_b else None,
                mode_summary_df=mode_summary_df,
                integration_label=integration_label
            )
            prompt_md = generate_ai_prompt(case, ctrl, norm_m, scale_m, R2Y, Q2, b_q2, p_th, fc_th, out_df, pathway_df, mode_summary_df=mode_summary_df)

            st.session_state['analysis_res'] = {
                'case': case, 'ctrl': ctrl, 'sel_grps': sel_grps, 'group_col': group_col,
                'p_th': p_th, 'fc_th': fc_th, 'vip_th': vip_th,
                'norm_m': norm_m, 'scale_m': scale_m, 'impute_label': impute_label,
                'qc_rsd_used': use_qc_rsd_filter, 'qc_rsd_th': qc_rsd_th, 'miss_th': miss_th,
                'best_mode_name': best_mode_name,
                'retained_count': len(stats_df), 'total_qc_removed': total_qc_removed,
                'R2Y': R2Y, 'Q2': Q2, 'b_q2': b_q2,
                'use_mode_b': use_mode_b, 'mode_results': mode_results, 'mode_summary_df': mode_summary_df,
                'stats_df': stats_df, 'combined_all_stats': combined_all_stats,
                'df_all_unscaled': df_all_unscaled,
                'fig_opls': fig_opls, 'fig_perm': fig_perm, 'fig_splot': fig_splot,
                'fig_vip': fig_vip, 'fig_pca': fig_pca, 'fig_vol': fig_vol,
                'hm_base64': hm_base64, 'out_df': out_df, 'pathway_df': pathway_df,
                'filtered_db_df': filtered_db_df, 'nomo_panel_df': nomo_panel_df,
                'fig_nomogram': fig_nomogram, 'fig_pathway': fig_pathway, 'fig_network': fig_network,
                'html_report': html_report, 'prompt_md': prompt_md
            }
            analysis_succeeded = True
        except Exception as e:
            st.error(f"分析计算失败: {str(e)}")
            with st.expander("查看详细报错堆栈"):
                st.code(traceback.format_exc())

    if analysis_succeeded:
        st.rerun()


# ==========================================
# 5. 单屏零滚动报告驾驶舱（5-KPI 条 + 6 大联动工作台）
# ==========================================
if 'analysis_res' in st.session_state:
    res = st.session_state['analysis_res']
    safe_case_str = safe_filename_part(res['case'])
    safe_ctrl_str = safe_filename_part(res['ctrl'])

    out_df = res['out_df']
    n_sig_tot = len(out_df)
    n_up_tot = int((out_df['Log2_FC'] > 0).sum()) if (not out_df.empty and 'Log2_FC' in out_df.columns) else 0
    n_down_tot = int((out_df['Log2_FC'] < 0).sum()) if (not out_df.empty and 'Log2_FC' in out_df.columns) else 0

    b_q2_val, q2_val = res['b_q2'], res['Q2']
    if b_q2_val < 0.05 and q2_val > 0.5:
        verdict_badge = '<span class="mf-badge-ok">通过 · 预测强</span>'
        verdict_border = "#16A34A"
    elif b_q2_val < 0.05:
        verdict_badge = '<span class="mf-badge-info">通过 · 局部差异</span>'
        verdict_border = "#0284C7"
    else:
        verdict_badge = '<span class="mf-badge-warn">过拟合风险</span>'
        verdict_border = "#DC2626"

    qc_sub_str = f"QC 滤除 {res.get('total_qc_removed', 0)} 个高噪特征" if res.get('total_qc_removed', 0) > 0 else "未触发 QC 剔除"
    r2_sub_str = f"代表模式: {res.get('best_mode_name', 'Global')}" if res.get('use_mode_b') else f"P<{res['p_th']} | VIP≥{res['vip_th']}"

    # ---------- 5-KPI 超紧凑诊断条 ----------
    st.markdown(f"""
    <div class="mf-kpi-grid">
        <div class="mf-kpi-card">
            <div class="mf-kpi-label">清洗保留特征数</div>
            <div class="mf-kpi-val">{res.get('retained_count', len(res['stats_df']))}</div>
            <div class="mf-kpi-sub">{qc_sub_str}</div>
        </div>
        <div class="mf-kpi-card" style="border-left-color:#0284C7;">
            <div class="mf-kpi-label">显著差异代谢物 (去重)</div>
            <div class="mf-kpi-val">{n_sig_tot}</div>
            <div class="mf-kpi-sub"><span style="color:#C81E1E;font-weight:700;">↑ 上调 {n_up_tot}</span> &nbsp;|&nbsp; <span style="color:#1D4ED8;font-weight:700;">↓ 下调 {n_down_tot}</span></div>
        </div>
        <div class="mf-kpi-card" style="border-left-color:#0D9488;">
            <div class="mf-kpi-label">模型解释度 R²Y</div>
            <div class="mf-kpi-val">{res['R2Y']:.3f}</div>
            <div class="mf-kpi-sub">{r2_sub_str}</div>
        </div>
        <div class="mf-kpi-card" style="border-left-color:#1B4965;">
            <div class="mf-kpi-label">交叉验证预测度 Q²</div>
            <div class="mf-kpi-val">{res['Q2']:.3f}</div>
            <div class="mf-kpi-sub">7-fold Cross-Validation</div>
        </div>
        <div class="mf-kpi-card" style="border-left-color:{verdict_border};">
            <div class="mf-kpi-label">置换检验诊断 (n=100)</div>
            <div>{verdict_badge}</div>
            <div class="mf-kpi-sub">Q² 回归截距 = {b_q2_val:.3f} (阈值 &lt; 0.05)</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ---------- 6 大科学分析工作台 ----------
    tabs = st.tabs([
        "01 总览与 PCA",
        "02 OPLS-DA 建模",
        "03 火山图与清单",
        "04 聚类热图",
        "05 通路与机制",
        "06 交付中心"
    ])

    # ==========================================================
    # Tab 1: 01 总览与 PCA（左表/诊断卡 + 右 PCA 图，一屏对照）
    # ==========================================================
    with tabs[0]:
        if res.get('use_mode_b') and res.get('mode_summary_df') is not None:
            col_ov1, col_ov2 = st.columns([1.08, 1.12])
            with col_ov1:
                with st.container(border=True):
                    st.markdown('<div class="mf-card-h">多采集模式独立建模汇总诊断表</div>', unsafe_allow_html=True)
                    disp_sum_df = res['mode_summary_df'].drop(columns=['特征数'], errors='ignore')
                    st.dataframe(
                        disp_sum_df.style.format({"R2Y": "{:.3f}", "Q2": "{:.3f}", "Q2截距": "{:.3f}"}),
                        width='stretch',
                        height=388,
                        hide_index=True
                    )
                    st.caption(f"策略：各模式独立质控与统计建模后按最小 P 值合并去重，共获 {n_sig_tot} 个唯一差异代谢物。")
            with col_ov2:
                with st.container(border=True):
                    m_names = list(res['mode_results'].keys())
                    sel_pca_mode = st.radio(
                        "PCA 采集模式",
                        m_names,
                        horizontal=True,
                        label_visibility="collapsed",
                        key="pca_mode_sel"
                    )
                    fig_pca_cur = res['mode_results'][sel_pca_mode].get('fig_pca')
                    if fig_pca_cur:
                        st.plotly_chart(fig_pca_cur, width='stretch', theme=None, key=f"pca_tab_{sel_pca_mode}")
                    else:
                        st.warning("当前模式样本或有效特征不足，未能生成 PCA 图。")
        else:
            col_ov1, col_ov2 = st.columns([0.75, 1.45])
            with col_ov1:
                with st.container(border=True):
                    st.markdown('<div class="mf-card-h">实验参数与模型诊断摘要</div>', unsafe_allow_html=True)
                    qc_desc = f"已启用 (≤ {res.get('qc_rsd_th', 30.0):.0f}%)" if res.get('qc_rsd_used') else "未启用 / 无 QC 样本"
                    st.markdown(f"""
                    <table class="mf-kv-table">
                        <tr><td>对比组别</td><td>{res['case']} vs {res['ctrl']}</td></tr>
                        <tr><td>整合策略</td><td>模式 A (全局统一建模)</td></tr>
                        <tr><td>QC 稳定性过滤</td><td>{qc_desc}</td></tr>
                        <tr><td>缺失率阈值</td><td>≤ {res.get('miss_th', 0.50):.2f}</td></tr>
                        <tr><td>样本归一化</td><td>{res.get('norm_m', 'PQN')}</td></tr>
                        <tr><td>特征缩放</td><td>{res.get('scale_m', 'Pareto')}</td></tr>
                        <tr><td>显著性阈值</td><td>P &lt; {res['p_th']} | |Log2FC| &gt; {res['fc_th']} | VIP ≥ {res['vip_th']}</td></tr>
                        <tr><td>显著差异物</td><td>{n_sig_tot} 个 (↑ {n_up_tot} / ↓ {n_down_tot})</td></tr>
                        <tr><td>OPLS-DA R²Y / Q²</td><td>{res['R2Y']:.3f} / {res['Q2']:.3f}</td></tr>
                        <tr><td>置换检验截距</td><td>{res['b_q2']:.3f}</td></tr>
                    </table>
                    """, unsafe_allow_html=True)
                    st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)
                    if b_q2_val < 0.05 and q2_val > 0.5:
                        st.success("OPLS-DA 模型预测能力强且未过拟合，组间全局代谢差异清晰可靠。")
                    elif b_q2_val < 0.05:
                        st.info("模型未过拟合，但 Q² < 0.5，提示组间属局部代谢改变，请聚焦双显著标志物。")
                    else:
                        st.warning("置换检验截距 ≥ 0.05，存在过拟合风险，请谨慎解读 VIP 值。")
            with col_ov2:
                with st.container(border=True):
                    if res.get('fig_pca'):
                        st.plotly_chart(res['fig_pca'], width='stretch', theme=None, key="pca_tab_global")
                    else:
                        st.warning("有效样本或特征不足，未能生成 PCA 图。")

    # ==========================================================
    # Tab 2: 02 OPLS-DA 建模（1×2 并排双图 + 顶部组图切换，零滚动）
    # ==========================================================
    with tabs[1]:
        c_op_bar1, c_op_bar2 = st.columns([1.2, 1.3])
        with c_op_bar1:
            opls_view_pair = st.radio(
                "OPLS-DA 视图组",
                ["得分图 + 置换检验", "S-Plot + Top VIP"],
                horizontal=True,
                label_visibility="collapsed",
                key="opls_pair_toggle"
            )

        active_opls_mode = None
        if res.get('use_mode_b') and res.get('mode_results'):
            m_names = list(res['mode_results'].keys())
            with c_op_bar2:
                active_opls_mode = st.radio(
                    "切换采集模式",
                    m_names,
                    horizontal=True,
                    label_visibility="collapsed",
                    key="opls_mode_toggle"
                )
            cur_mod = res['mode_results'][active_opls_mode]
        else:
            cur_mod = res

        c_op_left, c_op_right = st.columns(2)
        if opls_view_pair == "得分图 + 置换检验":
            with c_op_left:
                with st.container(border=True):
                    if cur_mod.get('fig_opls'):
                        st.plotly_chart(cur_mod['fig_opls'], width='stretch', theme=None, key=f"opls_score_{active_opls_mode}")
                    else:
                        st.warning("OPLS-DA 得分图生成失败。")
            with c_op_right:
                with st.container(border=True):
                    if cur_mod.get('fig_perm'):
                        st.plotly_chart(cur_mod['fig_perm'], width='stretch', theme=None, key=f"opls_perm_{active_opls_mode}")
                    else:
                        st.warning("置换检验图生成失败。")
        else:
            with c_op_left:
                with st.container(border=True):
                    if cur_mod.get('fig_splot'):
                        st.plotly_chart(cur_mod['fig_splot'], width='stretch', theme=None, key=f"opls_splot_{active_opls_mode}")
                    else:
                        st.warning("S-Plot 生成失败。")
            with c_op_right:
                with st.container(border=True):
                    if res.get('use_mode_b') and res.get('mode_results'):
                        vip_scope = st.radio(
                            "VIP 排序范围",
                            ["跨模式合并 Top VIP", f"仅 {active_opls_mode} 模式"],
                            horizontal=True,
                            label_visibility="collapsed",
                            key="vip_scope_toggle"
                        )
                        fig_vip_show = res['fig_vip'] if vip_scope.startswith("跨模式") else cur_mod.get('fig_vip')
                    else:
                        fig_vip_show = cur_mod.get('fig_vip')
                    if fig_vip_show:
                        st.plotly_chart(fig_vip_show, width='stretch', theme=None, key=f"opls_vip_{active_opls_mode}")
                    else:
                        st.warning("VIP 图生成失败。")

    # ==========================================================
    # Tab 3: 03 火山图与清单（左图右表，同屏搜索与导出）
    # ==========================================================
    with tabs[2]:
        col_vol, col_tbl = st.columns([1.02, 1.0])

        # 确定当前查看的模式数据
        vol_mode_choice = "全部汇总"
        if res.get('use_mode_b') and res.get('mode_results'):
            m_names = list(res['mode_results'].keys())
            vol_mode_opts = ["全部汇总"] + m_names
        else:
            vol_mode_opts = ["全局"]

        with col_vol:
            with st.container(border=True):
                cv_top1, cv_top2 = st.columns([2.4, 1.0])
                with cv_top1:
                    if len(vol_mode_opts) > 1:
                        vol_mode_choice = st.selectbox("查看模式", vol_mode_opts, index=0, label_visibility="collapsed", key="vol_mode_select")
                    else:
                        st.markdown('<div class="mf-sec-label" style="padding-top:6px;">交互式差异火山图 (Volcano Plot)</div>', unsafe_allow_html=True)
                with cv_top2:
                    with st.popover("标签设置", width='stretch'):
                        show_vol_labels = st.checkbox(
                            "显示 Top 差异物名称",
                            value=False,
                            key="toggle_vol_labels"
                        )
                        vol_top_n = st.slider(
                            "标注数量",
                            min_value=1, max_value=30, value=10,
                            disabled=(not show_vol_labels),
                            key="slider_vol_top_n"
                        )

                p_th_val = res.get('p_th', 0.05)
                fc_th_val = res.get('fc_th', 0.58)
                if res.get('use_mode_b') and res.get('mode_results'):
                    if vol_mode_choice == "全部汇总":
                        vol_df_src = res['combined_all_stats'] if res.get('combined_all_stats') is not None else res['stats_df']
                        vol_title = "Combined Volcano Plot (All Modes)"
                    else:
                        vol_df_src = res['mode_results'][vol_mode_choice]['stats_df']
                        vol_title = f"[{vol_mode_choice}] Volcano Plot"
                else:
                    vol_df_src = res['stats_df']
                    vol_title = "Volcano Plot"

                fig_v_cur = build_volcano_figure(
                    vol_df_src, p_th_val, fc_th_val,
                    title=vol_title, show_labels=show_vol_labels,
                    top_label_n=vol_top_n, height=415
                )
                st.plotly_chart(fig_v_cur, width='stretch', theme=None, key=f"vol_dyn_{vol_mode_choice}_{show_vol_labels}_{vol_top_n}")

        with col_tbl:
            with st.container(border=True):
                ct_f1, ct_f2, ct_f3 = st.columns([1.6, 1.0, 1.0])
                search_q = ct_f1.text_input("搜索代谢物", placeholder="按代谢物名称筛选...", label_visibility="collapsed", key="bio_search_q")
                tbl_scope = ct_f2.selectbox("数据范围", ["显著差异物", "全部特征"], index=0, label_visibility="collapsed", key="bio_tbl_scope")
                dir_filter = ct_f3.selectbox("变化方向", ["全部方向", "仅上调 Up", "仅下调 Down"], index=0, label_visibility="collapsed", key="bio_dir_filter")

                if res.get('use_mode_b') and res.get('mode_results') and vol_mode_choice != "全部汇总":
                    base_sig_df = res['mode_results'][vol_mode_choice]['out_df']
                    base_all_df = res['mode_results'][vol_mode_choice]['stats_df']
                    dl_tag = safe_filename_part(vol_mode_choice)
                else:
                    base_sig_df = res['out_df']
                    base_all_df = res['stats_df']
                    dl_tag = "Merged" if res.get('use_mode_b') else "Global"

                disp_df = base_sig_df.copy() if tbl_scope == "显著差异物" else base_all_df.copy()
                if search_q.strip() and 'Name' in disp_df.columns:
                    disp_df = disp_df[disp_df['Name'].astype(str).str.contains(search_q.strip(), case=False, na=False)]
                if dir_filter == "仅上调 Up" and 'Log2_FC' in disp_df.columns:
                    disp_df = disp_df[disp_df['Log2_FC'] > 0]
                elif dir_filter == "仅下调 Down" and 'Log2_FC' in disp_df.columns:
                    disp_df = disp_df[disp_df['Log2_FC'] < 0]

                show_cols = [c for c in ['Name', 'Source_Mode', 'QC_RSD', 'Log2_FC', 'P_Value', 'FDR', 'VIP', 'p_corr'] if c in disp_df.columns]
                fmt_dict = {"QC_RSD": "{:.1f}%", "Log2_FC": "{:.2f}", "P_Value": "{:.2e}", "FDR": "{:.2e}", "VIP": "{:.2f}", "p_corr": "{:.2f}"}

                st.dataframe(
                    disp_df[show_cols].style.format(fmt_dict, na_rep="-").background_gradient(subset=['VIP'], cmap="Blues") if ('VIP' in show_cols and not disp_df.empty) else disp_df[show_cols],
                    width='stretch',
                    height=355,
                    hide_index=True
                )

                c_dl1, c_dl2 = st.columns(2)
                export_sig_cols = [c for c in ['Name', 'Source_Mode', 'Detected_Modes', 'QC_RSD', 'Log2_FC', 'P_Value', 'FDR', 'VIP', 'p_corr'] if c in base_sig_df.columns]
                export_all_cols = [c for c in ['Name', 'Source_Mode', 'Detected_Modes', 'QC_RSD', 'Log2_FC', 'P_Value', 'FDR', 'VIP', 'p_corr', 'Sig'] if c in base_all_df.columns]
                with c_dl1:
                    st.download_button(
                        f"导出显著清单 ({len(base_sig_df)})",
                        base_sig_df[export_sig_cols].to_csv(index=False).encode('utf-8-sig'),
                        f"Biomarkers_{dl_tag}_{safe_case_str}_vs_{safe_ctrl_str}.csv",
                        "text/csv",
                        width='stretch',
                        key=f"dl_bio_tab_{dl_tag}"
                    )
                with c_dl2:
                    st.download_button(
                        f"导出全特征统计 ({len(base_all_df)})",
                        base_all_df[export_all_cols].to_csv(index=False).encode('utf-8-sig'),
                        f"All_Stats_{dl_tag}_{safe_case_str}_vs_{safe_ctrl_str}.csv",
                        "text/csv",
                        width='stretch',
                        key=f"dl_all_tab_{dl_tag}"
                    )

    # ==========================================================
    # Tab 4: 04 聚类热图（左 26% 控制栏 + 右 74% 单屏自适应预览）
    # ==========================================================
    with tabs[3]:
        col_hm_ctrl, col_hm_view = st.columns([0.28, 0.72])

        scope_map = {
            "当前对比两组 (Case vs Control)": "pairwise",
            "全部实验组 (剔除 QC)": "all_no_qc",
            "全部样本 (含 QC)": "all_with_qc"
        }
        type_map = {
            "1. 单样本明细热图 (按组排序)": "sample_sorted",
            "2. 双向无监督聚类热图": "sample_clustered",
            "3. 各组均值汇总热图": "group_mean",
            "4. 差异物 Pearson 相关性热图": "correlation"
        }

        with col_hm_ctrl:
            with st.container(border=True):
                st.markdown('<div class="mf-card-h">热图参数控制台</div>', unsafe_allow_html=True)
                hm_scope_label = st.selectbox("样本与组别范围", list(scope_map.keys()), index=0, key="hm_scope_radio")
                hm_type_label = st.selectbox("热图类型", list(type_map.keys()), index=0, key="hm_type_radio")
                hm_top_n = st.slider("展示 Top 差异物数", 5, 100, 40, step=5, key="hm_top_n_slider")
                hm_show_mode_bar = st.checkbox("左侧显示采集模式颜色条", value=True, key="hm_mode_bar_chk")
                hm_show_vals = st.checkbox("色块内标注数值", value=False, key="hm_annot_chk")

                cur_scope_code = scope_map[hm_scope_label]
                cur_type_code = type_map[hm_type_label]

                png_bytes, pdf_bytes, hm_err = generate_custom_heatmap(
                    res['df_all_unscaled'], res['out_df'], res['group_col'], res['sel_grps'],
                    scope_mode=cur_scope_code, hm_type=cur_type_code,
                    top_n=hm_top_n, show_row_mode=hm_show_mode_bar, show_cell_values=hm_show_vals
                )

                st.markdown("<div style='height:4px;'></div>", unsafe_allow_html=True)
                if png_bytes:
                    clean_fname_base = f"Heatmap_{cur_type_code}_{cur_scope_code}_{safe_case_str}_vs_{safe_ctrl_str}"
                    st.download_button(
                        "下载 300 DPI 高清图 (.png)",
                        data=png_bytes,
                        file_name=f"{clean_fname_base}.png",
                        mime="image/png",
                        type="primary",
                        width='stretch',
                        key=f"dl_hm_png_{cur_type_code}_{cur_scope_code}_{hm_top_n}_{hm_show_mode_bar}_{hm_show_vals}"
                    )
                    st.download_button(
                        "下载出版级矢量图 (.pdf)",
                        data=pdf_bytes,
                        file_name=f"{clean_fname_base}.pdf",
                        mime="application/pdf",
                        width='stretch',
                        key=f"dl_hm_pdf_{cur_type_code}_{cur_scope_code}_{hm_top_n}_{hm_show_mode_bar}_{hm_show_vals}"
                    )

        with col_hm_view:
            with st.container(border=True):
                if png_bytes:
                    b64_inline = base64.b64encode(png_bytes).decode('utf-8')
                    st.markdown(
                        f'<div class="mf-hm-viewport">'
                        f'<img src="data:image/png;base64,{b64_inline}" alt="Clustered Heatmap">'
                        f'</div>',
                        unsafe_allow_html=True
                    )
                else:
                    st.info(hm_err or "当前筛选阈值下无显著差异代谢物，无法生成热图。")

    # ==========================================================
    # Tab 5: 05 通路与机制（KEGG 富集 / 机制网络 / 诊断列线图）
    # ==========================================================
    with tabs[4]:
        mech_view = st.radio(
            "机制分析视图",
            ["KEGG 通路富集 (气泡图 + 明细表)", "代谢机制网络图", "生物标志物诊断列线图 (Nomogram)"],
            horizontal=True,
            label_visibility="collapsed",
            key="mech_subview_toggle"
        )

        if mech_view.startswith("KEGG"):
            if res['pathway_df'].empty:
                st.warning("未能匹配到富集通路。请确认左侧已同步对应物种 KEGG 库，或数据中包含 KEGG ID。")
            else:
                col_pw1, col_pw2 = st.columns([1.05, 1.0])
                with col_pw1:
                    with st.container(border=True):
                        if res['fig_pathway']:
                            st.plotly_chart(res['fig_pathway'], width='stretch', theme=None, key="pw_main")
                with col_pw2:
                    with st.container(border=True):
                        pw_disp = res['pathway_df'].drop(columns=['-Log10_P'], errors='ignore')
                        st.dataframe(
                            pw_disp.style.format({"P_Value": "{:.3e}", "FDR": "{:.3e}", "Enrichment_Factor": "{:.2f}"}).background_gradient(subset=['P_Value'], cmap="Reds_r", vmin=0, vmax=0.05),
                            width='stretch',
                            height=385,
                            hide_index=True
                        )
                        c_pw_dl1, c_pw_dl2 = st.columns(2)
                        with c_pw_dl1:
                            st.download_button(
                                "导出通路富集表 (.csv)",
                                pw_disp.to_csv(index=False).encode('utf-8-sig'),
                                f"KEGG_Pathways_{safe_case_str}_vs_{safe_ctrl_str}.csv",
                                "text/csv",
                                width='stretch',
                                key="dl_pw_csv"
                            )
                        with c_pw_dl2:
                            if 'filtered_db_df' in res and not res['filtered_db_df'].empty:
                                st.download_button(
                                    "导出专属 MA 背景库 (.csv)",
                                    res['filtered_db_df'].to_csv(index=False, header=False, quoting=csv.QUOTE_ALL).encode('utf-8'),
                                    f"MA_Background_{safe_case_str}_{safe_ctrl_str}.csv",
                                    "text/csv",
                                    width='stretch',
                                    key="dl_ma_bg_pw"
                                )

        elif mech_view == "代谢机制网络图":
            with st.container(border=True):
                if res['fig_network']:
                    st.plotly_chart(res['fig_network'], width='stretch', theme=None, key="net_main")
                else:
                    st.info("没有找到通路与差异代谢物的有效映射，无法绘制机制网络图。")

        else:
            if res['fig_nomogram']:
                col_nm1, col_nm2 = st.columns([0.75, 1.45])
                with col_nm1:
                    with st.container(border=True):
                        st.markdown('<div class="mf-card-h">联合诊断 Panel 标志物</div>', unsafe_allow_html=True)
                        st.markdown(f'<div class="mf-card-sub">基于 L2 正则化逻辑回归（C=1.0）构建，预测目标组别为 <b>{res["case"]}</b>。</div>', unsafe_allow_html=True)
                        nm_df = res.get('nomo_panel_df', pd.DataFrame())
                        if not nm_df.empty:
                            nm_cols = [c for c in ['Name', 'Source_Mode', 'VIP', 'Log2_FC', 'P_Value'] if c in nm_df.columns]
                            st.dataframe(
                                nm_df[nm_cols].style.format({"VIP": "{:.2f}", "Log2_FC": "{:.2f}", "P_Value": "{:.2e}"}),
                                width='stretch',
                                height=340,
                                hide_index=True
                            )
                with col_nm2:
                    with st.container(border=True):
                        st.plotly_chart(res['fig_nomogram'], width='stretch', theme=None, key="nomo_main")
            else:
                st.warning("显著差异代谢物不足 2 个或分组异常，无法构建列线图。")

    # ==========================================================
    # Tab 6: 06 交付中心（2×2 卡片网格，一屏交付全部成果）
    # ==========================================================
    with tabs[5]:
        d_r1c1, d_r1c2 = st.columns(2)
        with d_r1c1:
            with st.container(border=True):
                st.markdown('<div class="mf-card-h">离线交互式综合分析报告 (.html)</div>', unsafe_allow_html=True)
                st.markdown('<div class="mf-card-sub">单文件内嵌全部交互式 Plotly 图表、300 DPI 热图下载按钮、各模式模型汇总与 Top 50 显著标志物表，适合脱机归档与课题组汇报。</div>', unsafe_allow_html=True)
                st.download_button(
                    "下载离线网页报告 (.html)",
                    res['html_report'].encode('utf-8'),
                    f"Report_{safe_case_str}_vs_{safe_ctrl_str}.html",
                    "text/html",
                    type="primary",
                    width='stretch',
                    key="dl_deliver_html"
                )
        with d_r1c2:
            with st.container(border=True):
                st.markdown('<div class="mf-card-h">AI 论文解读结构化提示词 (.md)</div>', unsafe_allow_html=True)
                st.markdown('<div class="mf-card-sub">自动汇总实验预处理规范、SIMCA 诊断结论、Top 差异代谢物与显著富集通路，可直接用于辅助撰写学术论文 Results 与 Discussion 段落。</div>', unsafe_allow_html=True)
                st.download_button(
                    "下载 AI 论文解读 Prompt (.md)",
                    res['prompt_md'].encode('utf-8'),
                    f"Prompt_{safe_case_str}_vs_{safe_ctrl_str}.md",
                    "text/markdown",
                    width='stretch',
                    key="dl_deliver_md"
                )

        d_r2c1, d_r2c2 = st.columns(2)
        with d_r2c1:
            with st.container(border=True):
                st.markdown('<div class="mf-card-h">核心差异标志物与全特征统计表 (.csv)</div>', unsafe_allow_html=True)
                st.markdown('<div class="mf-card-sub">含 UTF-8-SIG 编码防止 Excel 中文乱码，完整保留采集模式溯源、QC_RSD(%)、Log2_FC、P-value、FDR、VIP 与 p(corr)。</div>', unsafe_allow_html=True)
                dc1, dc2 = st.columns(2)
                bio_cols = [c for c in ['Name', 'Source_Mode', 'Detected_Modes', 'QC_RSD', 'Log2_FC', 'P_Value', 'FDR', 'VIP', 'p_corr'] if c in res['out_df'].columns]
                all_cols = [c for c in ['Name', 'Source_Mode', 'Detected_Modes', 'QC_RSD', 'Log2_FC', 'P_Value', 'FDR', 'VIP', 'p_corr', 'Sig'] if c in res['stats_df'].columns]
                with dc1:
                    st.download_button(
                        f"显著差异物清单 ({len(res['out_df'])})",
                        res['out_df'][bio_cols].to_csv(index=False).encode('utf-8-sig'),
                        f"Biomarkers_{safe_case_str}_vs_{safe_ctrl_str}.csv",
                        "text/csv",
                        width='stretch',
                        key="dl_deliver_bio"
                    )
                with dc2:
                    st.download_button(
                        f"全特征统计表 ({len(res['stats_df'])})",
                        res['stats_df'][all_cols].to_csv(index=False).encode('utf-8-sig'),
                        f"All_Stats_{safe_case_str}_vs_{safe_ctrl_str}.csv",
                        "text/csv",
                        width='stretch',
                        key="dl_deliver_all"
                    )
        with d_r2c2:
            with st.container(border=True):
                st.markdown('<div class="mf-card-h">合并丰度矩阵与 MetaboAnalyst 背景库 (.csv)</div>', unsafe_allow_html=True)
                st.markdown('<div class="mf-card-sub">支持导出跨模式去重后的原始丰度总表，以及基于本次检出代谢物生成的专属 MA 通路背景库，用于第三方平台复核。</div>', unsafe_allow_html=True)
                dc3, dc4 = st.columns(2)
                with dc3:
                    st.download_button(
                        "导出跨模式合并矩阵 (.csv)",
                        raw_df.to_csv(index=False).encode('utf-8-sig'),
                        "MetaFlow_Merged_Matrix.csv",
                        "text/csv",
                        width='stretch',
                        key="dl_deliver_mat"
                    )
                with dc4:
                    if 'filtered_db_df' in res and not res['filtered_db_df'].empty:
                        st.download_button(
                            "导出专属 MA 背景库 (.csv)",
                            res['filtered_db_df'].to_csv(index=False, header=False, quoting=csv.QUOTE_ALL).encode('utf-8'),
                            f"MA_Background_{safe_case_str}_{safe_ctrl_str}.csv",
                            "text/csv",
                            width='stretch',
                            key="dl_deliver_mabg"
                        )
                    else:
                        st.button("暂无 MA 背景库", disabled=True, width='stretch', key="dl_deliver_mabg_dis")

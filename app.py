"""Streamlit UI for the RFX Accelerator pipeline."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Load .env file automatically when running locally (no-op on Cloud Run)
try:
    from dotenv import load_dotenv
    load_dotenv(override=False)  # override=False: real env vars always win
except ImportError:
    pass

import google.auth
import streamlit as st
from google.auth.exceptions import DefaultCredentialsError
from google.cloud import storage

from exporter import build_word_document
from src.matching.gemini_client import resolve_settings
from src.utils.helpers import get_project_root


PROJECT_ROOT = get_project_root()
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
OUTPUT_DIR = DATA_DIR / "outputs"
REQUIREMENTS_OUTPUT = OUTPUT_DIR / "requirements.json"
RESPONSES_OUTPUT = OUTPUT_DIR / "requirement_responses.json"
RESPONSES_MARKDOWN_OUTPUT = OUTPUT_DIR / "requirement_responses.md"
FINAL_OUTPUT = OUTPUT_DIR / "final_output.json"
DEFAULT_PROJECT_ID = os.getenv("PROJECT_ID") or resolve_settings().project_id or "rfx-accelerator-parth"
DEFAULT_LOCATION = os.getenv("LOCATION") or os.getenv("DOCUMENTAI_LOCATION", "asia-south1")
DEFAULT_BUCKET = os.getenv("BUCKET_NAME") or os.getenv("RFX_RAW_DOCS_BUCKET", "rfx-raw-docs")
DEFAULT_ENDPOINT_ID = os.getenv("VERTEX_ENDPOINT_ID") or os.getenv("RFX_VERTEX_ENDPOINT_ID", "7863856695435329536")
DEFAULT_DEPLOYED_INDEX_ID = os.getenv("DEPLOYED_INDEX_ID") or os.getenv(
    "RFX_VERTEX_DEPLOYED_INDEX_ID", "rfx-capability-deployment"
)
MODEL_OPTIONS = {
    "Gemini Flash": os.getenv("RFX_GEMINI_FLASH_MODEL", "gemini-2.5-flash"),
    "Gemini Pro": os.getenv("RFX_GEMINI_PRO_MODEL", "gemini-2.5-pro"),
}


def sentence_case(value: str) -> str:
    text = " ".join((value or "").split()).strip()
    if not text:
        return ""

    first_alpha_index = next((index for index, char in enumerate(text) if char.isalpha()), None)
    if first_alpha_index is None:
        return text

    if text[first_alpha_index].islower():
        text = text[:first_alpha_index] + text[first_alpha_index].upper() + text[first_alpha_index + 1 :]
    return text


def humanize_model_name(model_name: str) -> str:
    model_map = {
        "gemini-2.5-flash": "Gemini Flash",
        "gemini-2.5-pro": "Gemini Pro",
        "gemini-1.5-flash": "Gemini Flash",
        "gemini-1.5-pro": "Gemini Pro",
    }
    return model_map.get(model_name, model_name)


def has_application_default_credentials() -> bool:
    try:
        google.auth.default()
        return True
    except DefaultCredentialsError:
        return False


def badge_html(label: str, value: str) -> str:
    normalized = (value or "").strip().lower()
    if "low" in normalized:
        background = "rgba(248, 113, 113, 0.16)"
        border = "rgba(248, 113, 113, 0.38)"
        color = "#fecaca"
    elif "medium" in normalized:
        background = "rgba(251, 191, 36, 0.16)"
        border = "rgba(251, 191, 36, 0.34)"
        color = "#fde68a"
    else:
        background = "rgba(74, 222, 128, 0.16)"
        border = "rgba(74, 222, 128, 0.34)"
        color = "#bbf7d0"

    return (
        f"<span style='display:inline-block;padding:0.28rem 0.62rem;border-radius:999px;"
        f"background:{background};border:1px solid {border};color:{color};font-weight:600;"
        f"font-size:0.82rem;margin-right:0.5rem;margin-bottom:0.35rem;'>{label}: {value}</span>"
    )


def stage_totals(payload: Dict[str, Any]) -> Dict[str, float]:
    timing_summary = payload.get("timing_summary", {})
    return {
        "Classification": float(timing_summary.get("classification_total_seconds", 0.0)),
        "Retrieval + Rerank": float(timing_summary.get("retrieval_total_seconds", 0.0))
        + float(timing_summary.get("rerank_total_seconds", 0.0)),
        "Generation": float(timing_summary.get("generation_total_seconds", 0.0)),
    }


def stage_percentages(payload: Dict[str, Any]) -> Dict[str, float]:
    totals = stage_totals(payload)
    grand_total = sum(totals.values()) or 1.0
    return {name: round((value / grand_total) * 100, 1) for name, value in totals.items()}


def prettify_log_line(line: str) -> str:
    if line.startswith("[matching]"):
        return line.replace("[matching] ", "Matching: ")
    return line


def inject_global_styles() -> None:
    st.markdown(
        """
        <style>
            @import url('https://fonts.googleapis.com/css2?family=Google+Sans:wght@400;500;700&display=swap');

            :root {
                color-scheme: dark;
                --app-bg: #0b1324;
                --panel-bg: rgba(19, 28, 51, 0.92);
                --panel-strong: rgba(14, 21, 40, 0.98);
                --panel-soft: rgba(27, 38, 68, 0.9);
                --border: rgba(139, 157, 255, 0.2);
                --text: #e8eeff;
                --muted: #a9b5dc;
                --accent: #7ba2ff;
                --accent-soft: #9b8cff;
                --success: #163c39;
            }

            html, body, .stApp, button, input, textarea, select {
                font-family: "Google Sans", "Segoe UI", sans-serif !important;
            }

            html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stSidebar"] {
                background: var(--app-bg) !important;
                color: var(--text) !important;
            }

            [data-testid="stHeader"] {
                background:
                    linear-gradient(180deg, rgba(13, 20, 38, 0.98), rgba(13, 20, 38, 0.9)) !important;
                border-bottom: 1px solid var(--border) !important;
            }

            [data-testid="stAppViewContainer"] > .main {
                background:
                    radial-gradient(circle at top right, rgba(123, 162, 255, 0.12), transparent 30%),
                    radial-gradient(circle at top left, rgba(155, 140, 255, 0.1), transparent 28%),
                    var(--app-bg) !important;
            }

            .block-container {
                max-width: 1240px !important;
                padding-top: 3.25rem !important;
                padding-bottom: 4rem !important;
                padding-left: 2.25rem !important;
                padding-right: 2.25rem !important;
            }

            [data-testid="stSidebar"] > div:first-child {
                background:
                    linear-gradient(180deg, rgba(18, 28, 52, 0.98), rgba(12, 18, 34, 0.98)) !important;
                border-right: 1px solid var(--border);
            }

            h1, h2, h3, h4, p, label, li {
                color: var(--text);
            }

            [data-testid="stMarkdownContainer"] p,
            [data-testid="stMarkdownContainer"] li,
            [data-testid="stWidgetLabel"] p,
            [data-testid="stCaptionContainer"] {
                overflow-wrap: anywhere;
                word-break: break-word;
                line-height: 1.6;
            }

            [data-testid="stExpander"] summary,
            [data-testid="stSidebar"] summary,
            [data-testid="stExpander"] summary p,
            [data-testid="stSidebar"] summary p {
                white-space: normal !important;
                overflow-wrap: normal !important;
                word-break: normal !important;
                line-height: 1.35 !important;
            }

            [data-testid="stFileUploaderDropzone"] {
                background: var(--panel-bg) !important;
                border: 1px dashed rgba(123, 162, 255, 0.48) !important;
                border-radius: 20px !important;
            }

            [data-testid="stMetric"] {
                background: var(--panel-bg);
                border: 1px solid var(--border);
                border-radius: 18px;
                padding: 0.8rem;
            }

            [data-testid="metric-container"] {
                background: transparent !important;
                border: none !important;
                box-shadow: none !important;
            }

            [data-testid="stMetricLabel"] {
                color: var(--muted) !important;
                font-size: 0.9rem !important;
            }

            [data-testid="stMetricValue"] {
                font-size: 2.15rem !important;
                line-height: 1.15 !important;
                overflow-wrap: anywhere !important;
                word-break: break-word !important;
            }

            [data-testid="stExpander"] {
                background: var(--panel-bg);
                border: 1px solid var(--border);
                border-radius: 20px;
                overflow: hidden;
            }

            [data-testid="stExpanderDetails"] {
                background: transparent !important;
            }

            [data-testid="stSidebar"] [data-testid="stExpander"] {
                border-radius: 16px;
            }

            [data-testid="stSidebar"] .block-container,
            [data-testid="stSidebar"] [data-testid="stVerticalBlock"] {
                gap: 0.65rem !important;
            }

            [data-testid="stSidebarNav"] {
                display: none !important;
            }

            [data-testid="stTextInput"] input,
            [data-testid="stNumberInput"] input,
            [data-baseweb="input"] input,
            [data-baseweb="select"] > div {
                background: rgba(16, 24, 44, 0.96) !important;
                color: var(--text) !important;
                border-radius: 14px !important;
            }

            [data-baseweb="select"] span,
            [data-baseweb="input"] input {
                overflow: hidden !important;
                text-overflow: ellipsis !important;
            }

            [data-testid="stHorizontalBlock"] {
                align-items: stretch !important;
            }

            .stButton > button, .stDownloadButton > button {
                border-radius: 14px !important;
                border: 1px solid rgba(123, 162, 255, 0.32) !important;
                background: linear-gradient(180deg, rgba(32, 43, 78, 0.96), rgba(18, 28, 52, 0.96)) !important;
                color: var(--text) !important;
                font-weight: 500 !important;
            }

            .stButton > button:hover, .stDownloadButton > button:hover {
                border-color: rgba(155, 140, 255, 0.68) !important;
                background: linear-gradient(180deg, rgba(44, 57, 100, 0.96), rgba(22, 34, 62, 0.96)) !important;
                color: white !important;
            }

            .stSlider [data-baseweb="slider"] div[role="slider"] {
                background: linear-gradient(180deg, var(--accent-soft), var(--accent)) !important;
                box-shadow: 0 0 0 4px rgba(139, 157, 255, 0.16) !important;
            }

            .stSlider [data-baseweb="slider"] > div > div {
                background: linear-gradient(90deg, var(--accent-soft), var(--accent)) !important;
            }

            [data-testid="stAlert"] {
                border-radius: 18px;
                border: 1px solid var(--border);
            }

            [data-testid="stAlertContainer"] p {
                color: inherit !important;
            }

            [data-testid="stCodeBlock"], pre, code {
                white-space: pre-wrap !important;
                overflow-wrap: anywhere !important;
                word-break: break-word !important;
            }

            [data-testid="stTabs"] [role="tablist"] {
                gap: 0.5rem;
            }

            [data-testid="stTabs"] [role="tab"] {
                background: var(--panel-soft);
                border: 1px solid var(--border);
                border-radius: 999px;
                color: var(--muted);
                padding-inline: 1rem;
            }

            [data-testid="stTabs"] [aria-selected="true"] {
                background: rgba(139, 157, 255, 0.16);
                border-color: rgba(155, 140, 255, 0.42);
                color: white;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_hero() -> None:
    st.markdown(
        """
        <div style="
            background: linear-gradient(135deg, rgba(24,34,62,0.96), rgba(14,22,42,0.98));
            border: 1px solid rgba(139,157,255,0.16);
            border-radius: 28px;
            padding: 1.6rem 1.8rem;
            margin-top: 0.4rem;
            margin-bottom: 1.5rem;
            box-shadow: 0 18px 48px rgba(10, 16, 31, 0.28);
        ">
            <div style="font-size: 3rem; font-weight: 700; line-height: 1.05; margin-bottom: 0.35rem;">
                RFX Accelerator
            </div>
            <div style="color: #a9b5dc; font-size: 1rem; max-width: 58rem;">
                Upload an RFP, run OCR, retrieve the best capability evidence, and generate grounded proposal responses with stage-level diagnostics.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def ensure_directory(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def build_run_paths() -> Dict[str, Path]:
    run_dir = Path(tempfile.mkdtemp(prefix="rfx-run-"))
    return {
        "run_dir": run_dir,
        "final_output": run_dir / "final_output.json",
        "requirements_output": run_dir / "requirements.json",
        "requirements_markdown_output": run_dir / "requirements.md",
        "classification_output": run_dir / "requirements_classified.json",
        "matching_output": run_dir / "requirement_responses.json",
        "matching_markdown_output": run_dir / "requirement_responses.md",
    }


def load_last_pipeline_defaults() -> Dict[str, str]:
    if not FINAL_OUTPUT.exists():
        return {}

    try:
        payload = json.loads(FINAL_OUTPUT.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}

    defaults: Dict[str, str] = {}
    for key in ("project_id", "location", "processor_id", "bucket_name"):
        value = payload.get(key)
        if isinstance(value, str) and value.strip():
            defaults[key] = value
    return defaults


LAST_PIPELINE_DEFAULTS = load_last_pipeline_defaults()
DEFAULT_PROCESSOR_ID = os.getenv("DOCUMENTAI_PROCESSOR_ID") or LAST_PIPELINE_DEFAULTS.get("processor_id", "")


def save_uploaded_file(uploaded_file: Any) -> Path:
    if uploaded_file is None:
        raise ValueError("Please upload an RFX document before starting the pipeline.")

    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf", prefix="uploaded-", dir=tempfile.gettempdir()) as temp_file:
        temp_file.write(uploaded_file.getvalue())
        return Path(temp_file.name)


_UPLOAD_PREFIX = os.getenv("RFX_UPLOAD_PREFIX", "streamlit-uploads").strip("/")


def upload_pdf_to_gcs(local_path: Path, *, project_id: str, bucket_name: str) -> str:
    client = storage.Client(project=project_id)
    blob_name = f"{_UPLOAD_PREFIX}/{uuid.uuid4().hex[:12]}_{local_path.name}"
    blob = client.bucket(bucket_name).blob(blob_name)
    blob.upload_from_filename(str(local_path))
    return f"gs://{bucket_name}/{blob_name}"


def run_full_pipeline(
    *,
    gcs_uri: str,
    project_id: str,
    location: str,
    processor_id: str,
    bucket_name: str,
    gemini_model: str,
    tone: str,
    coverage_threshold: float,
    requirement_limit: int,
    endpoint_id: str,
    deployed_index_id: str,
    run_paths: Dict[str, Path],
    log_callback=None,
) -> subprocess.CompletedProcess[str]:
    command = [
        sys.executable,
        str(PROJECT_ROOT / "scripts" / "run_pipeline.py"),
        "--gcs-uri",
        gcs_uri,
        "--project-id",
        project_id,
        "--location",
        location,
        "--processor-id",
        processor_id,
        "--bucket-name",
        bucket_name,
        "--output",
        str(run_paths["final_output"]),
        "--requirements-output",
        str(run_paths["requirements_output"]),
        "--requirements-markdown-output",
        str(run_paths["requirements_markdown_output"]),
        "--classification-output",
        str(run_paths["classification_output"]),
        "--matching-output",
        str(run_paths["matching_output"]),
        "--matching-markdown-output",
        str(run_paths["matching_markdown_output"]),
        "--run-extractor",
        "--run-matching",
        "--retrieval-backend",
        "vertex",
        "--vertex-endpoint-id",
        endpoint_id,
        "--vertex-deployed-index-id",
        deployed_index_id,
        "--gemini-model",
        gemini_model,
        "--tone",
        tone,
        "--coverage-threshold",
        str(coverage_threshold),
        "--requirement-limit",
        str(requirement_limit),
    ]
    process = subprocess.Popen(
        command,
        cwd=PROJECT_ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    collected_output: List[str] = []
    assert process.stdout is not None
    for line in process.stdout:
        cleaned = line.rstrip()
        collected_output.append(cleaned)
        if log_callback:
            log_callback(cleaned)

    returncode = process.wait()
    stdout = "\n".join(collected_output).strip()
    return subprocess.CompletedProcess(command, returncode=returncode, stdout=stdout, stderr="")


def load_responses(path: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    target = path or RESPONSES_OUTPUT
    if not target.exists():
        return None
    return json.loads(target.read_text(encoding="utf-8"))


def results_for_display(payload: Dict[str, Any]) -> List[Dict[str, Any]]:
    return payload.get("results", []) if isinstance(payload, dict) else []


def format_seconds(value: float) -> str:
    return f"{value:.2f}s"


def build_requirement_timing_rows(payload: Dict[str, Any]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for item in results_for_display(payload):
        timing = item.get("timing", {})
        rows.append(
            {
                "Requirement": item.get("block_id", ""),
                "Classification": format_seconds(float(timing.get("classification_seconds", 0.0))),
                "Retrieval": format_seconds(float(timing.get("retrieval_seconds", 0.0))),
                "Rerank": format_seconds(float(timing.get("rerank_seconds", 0.0))),
                "Generation": format_seconds(float(timing.get("generation_seconds", 0.0))),
                "Total": format_seconds(float(timing.get("total_seconds", 0.0))),
            }
        )
    return rows


def render_diagnostics(payload: Dict[str, Any]) -> None:
    timing_summary = payload.get("timing_summary", {})
    requirement_rows = build_requirement_timing_rows(payload)
    pipeline_stdout = st.session_state.get("last_pipeline_stdout", "")
    pipeline_stderr = st.session_state.get("last_pipeline_stderr", "")
    last_elapsed_seconds = st.session_state.get("last_elapsed_seconds")
    totals = stage_totals(payload)
    percentages = stage_percentages(payload)
    bottleneck_name = max(totals, key=totals.get) if totals else None

    with st.expander("Diagnostics", expanded=False):
        summary_tab, requirements_tab, output_tab = st.tabs(
            ["Stage Summary", "Per-Requirement Timing", "Pipeline Output"]
        )

        with summary_tab:
            if bottleneck_name:
                st.warning(
                    f"{bottleneck_name} is the slowest stage at "
                    f"{format_seconds(totals[bottleneck_name])} ({percentages[bottleneck_name]}%)."
                )
            col1, col2, col3 = st.columns(3)
            col1.metric(
                f"Classification ({percentages['Classification']}%)",
                format_seconds(totals["Classification"]),
            )
            col2.metric(
                f"Retrieval + Rerank ({percentages['Retrieval + Rerank']}%)",
                format_seconds(totals["Retrieval + Rerank"]),
            )
            col3.metric(
                f"Generation ({percentages['Generation']}%)",
                format_seconds(totals["Generation"]),
            )

            col4, col5, col6 = st.columns(3)
            col4.metric(
                "Matching Total",
                format_seconds(float(timing_summary.get("matching_total_seconds", 0.0))),
            )
            col5.metric(
                "End-to-End AI Total",
                format_seconds(float(timing_summary.get("end_to_end_total_seconds", 0.0))),
            )
            col6.metric(
                "Last UI Run",
                format_seconds(float(last_elapsed_seconds or 0.0)) if last_elapsed_seconds is not None else "N/A",
            )

        with requirements_tab:
            if requirement_rows:
                st.dataframe(requirement_rows, use_container_width=True, hide_index=True)
            else:
                st.info("Per-requirement timing will appear after a successful run.")

        with output_tab:
            if pipeline_stderr:
                st.caption("stderr")
                st.code(pipeline_stderr, language="text")
            if pipeline_stdout:
                st.caption("stdout")
                st.code(pipeline_stdout, language="text")
            if not pipeline_stdout and not pipeline_stderr:
                st.info("Pipeline output will appear here after a run.")


def render_outputs(payload: Dict[str, Any]) -> None:
    results = results_for_display(payload)
    if not results:
        st.info("No requirement responses found yet.")
        return

    st.subheader("Requirements")
    top_col1, top_col2, top_col3, top_col4 = st.columns(4)
    top_col1.metric("Processed", payload.get("requirement_count", len(results)))
    top_col2.metric("Model", humanize_model_name(payload.get("generation", {}).get("model", "Gemini")))
    top_col3.metric("Mode", payload.get("retrieval_mode", "hybrid").title())
    top_col4.metric(
        "AI Total",
        format_seconds(float(payload.get("timing_summary", {}).get("end_to_end_total_seconds", 0.0))),
    )

    render_diagnostics(payload)

    for index, item in enumerate(results, start=1):
        generated = item.get("generated_response", {})
        classification = item.get("classification", {})
        coverage = item.get("coverage", {})
        timing = item.get("timing", {})
        title_text = sentence_case(item.get("text", ""))
        title = f"{index}. {title_text[:88]}{'...' if len(title_text) > 88 else ''}"
        fit_value = generated.get("fit", "Unknown")

        with st.expander(title, expanded=(index == 1)):
            col1, col2, col3 = st.columns(3)
            col1.metric("Type", classification.get("category", "Unknown"))
            col2.metric("Complexity", classification.get("complexity", ""))
            col3.metric("Fit", fit_value)

            st.markdown(
                badge_html("Coverage", coverage.get("flag", "OK"))
                + badge_html("Confidence", coverage.get("confidence", "LOW"))
                + badge_html("Fit", fit_value),
                unsafe_allow_html=True,
            )

            st.markdown("### Requirement")
            st.write(item.get("text", ""))

            st.markdown("### Top Matches")
            for capability in item.get("retrieved_capabilities", []):
                st.write(
                    f"- {capability.get('topic') or capability.get('id')} "
                    f"(score: {capability.get('score', 0.0):.3f})"
                )

            st.markdown("### Response")
            st.write(generated.get("response", ""))

            if generated.get("key_capabilities"):
                st.markdown("### Key Capabilities")
                for capability in generated["key_capabilities"]:
                    st.write(f"- {capability}")

            analysis = generated.get("analysis", {})
            if analysis.get("gaps"):
                st.markdown("### Gaps")
                for gap in analysis["gaps"]:
                    st.write(f"- {gap}")

            if generated.get("gap"):
                st.markdown("### Gap Statement")
                st.write(generated["gap"])

            with st.expander("Stage Timing", expanded=False):
                timing_col1, timing_col2, timing_col3, timing_col4, timing_col5 = st.columns(5)
                timing_col1.metric("Classification", format_seconds(float(timing.get("classification_seconds", 0.0))))
                timing_col2.metric("Retrieval", format_seconds(float(timing.get("retrieval_seconds", 0.0))))
                timing_col3.metric("Rerank", format_seconds(float(timing.get("rerank_seconds", 0.0))))
                timing_col4.metric("Generation", format_seconds(float(timing.get("generation_seconds", 0.0))))
                timing_col5.metric("Total", format_seconds(float(timing.get("total_seconds", 0.0))))

    markdown_text = st.session_state.get("current_markdown")
    if markdown_text:
        st.download_button(
            "Download Markdown",
            markdown_text,
            file_name="rfx_output.md",
            mime="text/markdown",
        )
    elif RESPONSES_MARKDOWN_OUTPUT.exists():
        st.download_button(
            "Download Markdown",
            RESPONSES_MARKDOWN_OUTPUT.read_text(encoding="utf-8"),
            file_name="rfx_output.md",
            mime="text/markdown",
        )

    st.download_button(
        "Download Word",
        build_word_document(results),
        file_name="rfx_response.docx",
        mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    )


def main() -> None:
    st.set_page_config(page_title="RFX Accelerator", layout="wide", initial_sidebar_state="expanded")
    inject_global_styles()
    render_hero()

    if "last_run_succeeded" not in st.session_state:
        st.session_state["last_run_succeeded"] = False
    if "show_saved_results" not in st.session_state:
        st.session_state["show_saved_results"] = False
    if "current_payload" not in st.session_state:
        st.session_state["current_payload"] = None
    if "current_markdown" not in st.session_state:
        st.session_state["current_markdown"] = None

    st.sidebar.markdown("## Controls")
    model_label = st.sidebar.selectbox("Model", list(MODEL_OPTIONS.keys()))
    tone = st.sidebar.selectbox("Tone", ["Formal", "Technical", "Concise"])
    confidence_threshold = st.sidebar.slider("Confidence Threshold", 0.0, 1.0, 0.75, 0.05)
    requirement_limit = st.sidebar.number_input(
        "Demo Mode (Fast Processing)",
        min_value=1,
        max_value=50,
        value=5,
        step=1,
        help="Limits processing to the first N requirements for faster results.",
    )
    with st.sidebar.expander("Advanced Settings", expanded=False):
        project_id = st.text_input("Project ID", value=LAST_PIPELINE_DEFAULTS.get("project_id", DEFAULT_PROJECT_ID))
        location = st.text_input("Location", value=LAST_PIPELINE_DEFAULTS.get("location", DEFAULT_LOCATION))
        processor_id = st.text_input("Processor ID", value=DEFAULT_PROCESSOR_ID)
        bucket_name = st.text_input("Raw Docs Bucket", value=LAST_PIPELINE_DEFAULTS.get("bucket_name", DEFAULT_BUCKET))
        endpoint_id = st.text_input("Endpoint ID", value=DEFAULT_ENDPOINT_ID)
        deployed_index_id = st.text_input("Deployed Index ID", value=DEFAULT_DEPLOYED_INDEX_ID)

    selected_model = MODEL_OPTIONS[model_label]
    st.sidebar.info(f"Using: {selected_model}")
    if model_label == "Gemini Pro":
        st.sidebar.caption(
            "If Pro is unavailable in this project or region, the pipeline will fall back to Gemini Flash."
        )

    st.markdown("### Upload RFP PDF")
    uploaded_file = st.file_uploader("", type=["pdf"], label_visibility="collapsed")
    process_ready = bool(uploaded_file and project_id and location and processor_id and bucket_name)
    running_on_cloud_run = bool(os.getenv("K_SERVICE"))
    adc_ready = running_on_cloud_run or has_application_default_credentials()

    if not uploaded_file:
        st.info("Upload an RFX document to start OCR, retrieval, and response generation.")
    elif not adc_ready:
        st.warning(
            "Authentication is required before processing. Set up Application Default Credentials locally, "
            "or run this app on Cloud Run with an attached service account."
        )
        with st.expander("Authentication Setup", expanded=False):
            st.markdown("Run this once on your local machine:")
            st.code("gcloud auth application-default login", language="powershell")
            st.markdown("Then refresh the app and try again.")

    if uploaded_file:
        st.caption(f"Selected file: {uploaded_file.name}")
        if not processor_id:
            st.warning(
                "Add the Document AI processor id to enable OCR. "
                "The app can reuse the one from your last successful run when available."
            )

    if st.button("Process RFP", disabled=not process_ready):
        if uploaded_file is None:
            st.warning("Upload an RFX document before clicking Process RFP.")
            return
        if not adc_ready:
            st.error(
                "Application Default Credentials are not configured. "
                "Run `gcloud auth application-default login`, then refresh and try again."
            )
            return

        progress = st.progress(0, text="Preparing upload...")
        status = st.empty()
        stage_text = st.empty()
        logs_title = st.empty()
        with st.expander("Live Pipeline Logs", expanded=True):
            logs_placeholder = st.empty()
        start_time = time.time()
        local_pdf = save_uploaded_file(uploaded_file)
        run_paths = build_run_paths()
        streamed_logs: List[str] = []
        stage_state: Dict[str, int] = {"total_requirements": int(requirement_limit), "current_requirement": 0}

        def update_live_progress(line: str) -> None:
            pretty_line = prettify_log_line(line)
            streamed_logs.append(pretty_line)
            logs_placeholder.code("\n".join(streamed_logs[-60:]), language="text")
            logs_title.caption(f"{len(streamed_logs)} log lines captured.")

            if "[matching] Classification started for" in line:
                try:
                    stage_state["total_requirements"] = int(line.split("for", 1)[1].split("requirements", 1)[0].strip())
                except Exception:
                    pass
                stage_text.write("Running classification...")
                progress.progress(55, text="Running classification...")
                status.caption("Stage 1 of 3: classifying extracted requirements.")
                return

            if "[matching] Classification complete." in line:
                progress.progress(68, text="Classification complete.")
                return

            if "[matching] Requirement " in line:
                try:
                    requirement_token = line.split("Requirement ", 1)[1].split(":", 1)[0]
                    current_requirement, total_requirements = requirement_token.split("/")
                    stage_state["current_requirement"] = int(current_requirement)
                    stage_state["total_requirements"] = int(total_requirements)
                except Exception:
                    pass

                current = stage_state.get("current_requirement", 0)
                total = max(stage_state.get("total_requirements", 1), 1)
                ratio = current / total

                if ": retrieval." in line or ": rerank." in line:
                    stage_text.write("Running retrieval and reranking...")
                    progress.progress(min(88, int(68 + (ratio * 18))), text="Running retrieval and reranking...")
                    status.caption(f"Stage 2 of 3: retrieving evidence for requirement {current} of {total}.")
                elif ": generation." in line or ": complete." in line:
                    stage_text.write("Generating responses...")
                    progress.progress(min(98, int(86 + (ratio * 12))), text="Generating responses...")
                    status.caption(f"Stage 3 of 3: generating response {current} of {total}.")
                return

        with st.spinner("Uploading PDF and running OCR + RAG pipeline..."):
            try:
                progress.progress(10, text="Saving uploaded PDF...")
                stage_text.write("Saving uploaded PDF...")
                status.caption("Preparing the uploaded file locally.")

                progress.progress(25, text="Uploading PDF to Google Cloud Storage...")
                stage_text.write("Uploading PDF to Google Cloud Storage...")
                status.caption("Sending the source PDF to Cloud Storage.")
                gcs_uri = upload_pdf_to_gcs(local_pdf, project_id=project_id, bucket_name=bucket_name)

                progress.progress(40, text="Running OCR and extraction...")
                stage_text.write("Running OCR and extraction...")
                status.caption("Processing document chunks and extracting requirement candidates.")
                completed = run_full_pipeline(
                    gcs_uri=gcs_uri,
                    project_id=project_id,
                    location=location,
                    processor_id=processor_id,
                    bucket_name=bucket_name,
                    gemini_model=selected_model,
                    tone=tone,
                    coverage_threshold=confidence_threshold,
                    requirement_limit=int(requirement_limit),
                    endpoint_id=endpoint_id,
                    deployed_index_id=deployed_index_id,
                    run_paths=run_paths,
                    log_callback=update_live_progress,
                )
            except Exception as exc:
                st.session_state["last_run_succeeded"] = False
                st.session_state["current_payload"] = None
                st.session_state["current_markdown"] = None
                progress.empty()
                status.empty()
                stage_text.empty()
                if isinstance(exc, DefaultCredentialsError):
                    st.error(
                        "Processing failed before pipeline launch because Application Default Credentials "
                        "were not found."
                    )
                    with st.expander("Authentication Setup", expanded=True):
                        st.markdown("Run this once on your local machine:")
                        st.code("gcloud auth application-default login", language="powershell")
                        st.markdown("Then refresh the app and try again.")
                else:
                    st.error(f"Processing failed before pipeline launch: {exc}")
            else:
                elapsed_seconds = round(time.time() - start_time, 2)
                if completed.returncode != 0:
                    st.session_state["last_run_succeeded"] = False
                    st.session_state["current_payload"] = None
                    st.session_state["current_markdown"] = None
                    st.session_state["last_pipeline_stdout"] = completed.stdout
                    st.session_state["last_pipeline_stderr"] = completed.stderr
                    st.session_state["last_elapsed_seconds"] = elapsed_seconds
                    progress.empty()
                    status.empty()
                    stage_text.empty()
                    st.error("Pipeline execution failed.")
                    st.write(f"Total time: {elapsed_seconds} sec")
                    if completed.stdout:
                        st.caption("Pipeline output")
                        st.code(completed.stdout, language="text")
                else:
                    payload = load_responses(run_paths["matching_output"])
                    markdown_text = (
                        run_paths["matching_markdown_output"].read_text(encoding="utf-8")
                        if run_paths["matching_markdown_output"].exists()
                        else None
                    )
                    st.session_state["last_run_succeeded"] = True
                    st.session_state["show_saved_results"] = True
                    st.session_state["current_payload"] = payload
                    st.session_state["current_markdown"] = markdown_text
                    st.session_state["last_pipeline_stdout"] = completed.stdout
                    st.session_state["last_pipeline_stderr"] = completed.stderr
                    st.session_state["last_elapsed_seconds"] = elapsed_seconds
                    stage_text.write("Generating responses...")
                    progress.progress(100, text="Pipeline complete.")
                    status.caption("Results saved and ready to review.")
                    st.success("Pipeline completed successfully.")
                    st.write(f"Total time: {elapsed_seconds} sec")

    payload = st.session_state.get("current_payload") or load_responses()
    if payload and st.session_state.get("show_saved_results"):
        run_summary = (
            f"Processed {payload.get('requirement_count', 0)} requirements | "
            f"Model: {humanize_model_name(payload.get('generation', {}).get('model', selected_model))} | "
            f"Mode: {payload.get('retrieval_mode', 'hybrid').title()} | "
            f"Time: {format_seconds(float(st.session_state.get('last_elapsed_seconds') or 0.0))}"
        )
        st.caption(run_summary)
        render_outputs(payload)
    elif payload and not os.getenv("K_SERVICE"):
        st.caption("Saved results are available from a previous run, but they are hidden until you choose to open them.")
        col1, col2 = st.columns([1, 4])
        with col1:
            if st.button("Load Last Results"):
                st.session_state["show_saved_results"] = True
                st.rerun()
        with col2:
            st.caption("Run a new PDF or open the last saved output.")
    else:
        st.info("Run the pipeline to populate requirement responses here.")


if __name__ == "__main__":
    main()

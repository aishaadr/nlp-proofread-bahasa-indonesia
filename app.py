"""
📝 Sistem Koreksi Dokumen Akademik
====================================
Aplikasi Streamlit untuk mendeteksi dan mengoreksi kesalahan penulisan
pada dokumen akademik berbahasa Indonesia.

Pipeline:
1. Document Acquisition → 2. Text Extraction → 3. Preprocessing →
4. Error Detection → 5. Correction Module → 6. Context Validation →
7. Generate Output → 8. Evaluation
"""

import streamlit as st
import pandas as pd
import sys
import os

# Tambahkan root directory ke path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import (
    APP_TITLE, APP_DESCRIPTION, APP_ICON,
    SUPPORTED_EXTENSIONS, ACCURACY_THRESHOLD,
)
from utils.text_extraction import extract_text, get_paragraphs, get_statistics
from utils.preprocessing import preprocess_text
from utils.error_detection import detect_errors, errors_to_dataframe
from utils.correction import correct_errors, corrections_to_dataframe, get_module_status
from utils.context_validation import validate_context, get_validation_status
from utils.output_generator import generate_revised_docx, generate_annotated_docx, generate_summary
from utils.evaluation import evaluate_corrections, format_evaluation_report


# ============================================================
# Page Config
# ============================================================
st.set_page_config(
    page_title="Sistem Koreksi Dokumen Akademik",
    page_icon=APP_ICON,
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================
# Custom CSS
# ============================================================
st.markdown("""
<style>
    /* Main header */
    .main-header {
        background: linear-gradient(135deg, #0a1628 0%, #1a3a5c 50%, #2563eb 100%);
        padding: 1.5rem 2rem;
        border-radius: 12px;
        color: white;
        margin-bottom: 1.5rem;
        box-shadow: 0 4px 20px rgba(10, 22, 40, 0.5);
    }
    .main-header h1 {
        margin: 0;
        font-size: 1.8rem;
        font-weight: 700;
    }
    .main-header p {
        margin: 0.5rem 0 0 0;
        opacity: 0.9;
        font-size: 0.95rem;
    }

    /* Sidebar styling — dark blue/black theme */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0b1120 0%, #111b2e 40%, #0f172a 100%) !important;
    }
    [data-testid="stSidebar"] * {
        color: #e2e8f0 !important;
    }
    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3 {
        color: #ffffff !important;
    }
    [data-testid="stSidebar"] hr {
        border-color: #1e3a5f !important;
    }
    [data-testid="stSidebar"] .stButton > button {
        border: 1px solid #2563eb !important;
        color: #ffffff !important;
        background: transparent !important;
    }
    [data-testid="stSidebar"] .stButton > button:hover {
        background: rgba(37, 99, 235, 0.15) !important;
        border-color: #3b82f6 !important;
    }
    [data-testid="stSidebar"] .stButton > button[kind="primary"],
    [data-testid="stSidebar"] .stButton > button[data-testid="stBaseButton-primary"] {
        background: linear-gradient(135deg, #1d4ed8, #2563eb) !important;
        border: none !important;
        color: #ffffff !important;
    }
    [data-testid="stSidebar"] .stButton > button[kind="primary"]:hover,
    [data-testid="stSidebar"] .stButton > button[data-testid="stBaseButton-primary"]:hover {
        background: linear-gradient(135deg, #2563eb, #3b82f6) !important;
    }
    /* Sidebar file uploader */
    [data-testid="stSidebar"] [data-testid="stFileUploader"] {
        background: rgba(15, 23, 42, 0.6) !important;
        border: 1px dashed #2563eb !important;
        border-radius: 10px !important;
        padding: 0.5rem !important;
    }
    [data-testid="stSidebar"] .stAlert {
        background: rgba(37, 99, 235, 0.1) !important;
        border: 1px solid #1e3a5f !important;
        color: #93c5fd !important;
    }

    /* Pipeline steps — blue/black theme */
    .pipeline-step {
        padding: 0.6rem 0.8rem;
        margin: 0.3rem 0;
        border-radius: 8px;
        font-size: 0.85rem;
        border-left: 4px solid;
        transition: all 0.2s ease;
    }
    .pipeline-step:hover {
        transform: translateX(3px);
    }
    .step-done {
        background: rgba(37, 99, 235, 0.15) !important;
        border-color: #3b82f6 !important;
        color: #93c5fd !important;
    }
    .step-active {
        background: rgba(59, 130, 246, 0.25) !important;
        border-color: #60a5fa !important;
        color: #bfdbfe !important;
        font-weight: 600;
    }
    .step-pending {
        background: rgba(255, 255, 255, 0.04) !important;
        border-color: #334155 !important;
        color: #64748b !important;
    }
    .step-placeholder {
        background: rgba(255, 255, 255, 0.04) !important;
        border-color: #475569 !important;
        color: #94a3b8 !important;
    }

    /* Status badges */
    .status-badge {
        display: inline-block;
        padding: 0.2rem 0.6rem;
        border-radius: 12px;
        font-size: 0.75rem;
        font-weight: 600;
    }
    .badge-success { background: rgba(37, 99, 235, 0.2); color: #93c5fd; }
    .badge-warning { background: rgba(234, 179, 8, 0.15); color: #fde68a; }
    .badge-error { background: rgba(239, 68, 68, 0.15); color: #fca5a5; }
    .badge-info { background: rgba(59, 130, 246, 0.15); color: #93c5fd; }

    /* Metric cards */
    .metric-card {
        background: linear-gradient(135deg, #0f172a, #1e293b);
        padding: 1.2rem;
        border-radius: 10px;
        border: 1px solid #1e3a5f;
        text-align: center;
        box-shadow: 0 2px 10px rgba(0,0,0,0.2);
        transition: transform 0.2s ease;
    }
    .metric-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 15px rgba(37, 99, 235, 0.15);
        border-color: #2563eb;
    }
    .metric-value {
        font-size: 2rem;
        font-weight: 700;
        color: #60a5fa;
    }
    .metric-label {
        font-size: 0.85rem;
        color: #94a3b8;
        margin-top: 0.3rem;
    }

    /* Section headers */
    .section-header {
        padding: 0.8rem 1rem;
        background: linear-gradient(90deg, rgba(37, 99, 235, 0.1), transparent);
        border-left: 4px solid #2563eb;
        border-radius: 4px;
        margin: 1rem 0;
        font-weight: 600;
        color: #e2e8f0;
    }

    /* Tab styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px 8px 0 0;
        padding: 0.5rem 1rem;
    }
</style>
""", unsafe_allow_html=True)


# ============================================================
# Header
# ============================================================
st.markdown(f"""
<div class="main-header">
    <h1>{APP_TITLE}</h1>
    <p>{APP_DESCRIPTION}</p>
</div>
""", unsafe_allow_html=True)


# ============================================================
# Session State Initialization
# ============================================================
if "pipeline_state" not in st.session_state:
    st.session_state.pipeline_state = {
        "raw_text": None,
        "preprocessed": None,
        "errors": None,
        "corrections": None,
        "validated_corrections": None,
        "evaluation": None,
        "current_step": 0,  # 0=idle, 1-7=pipeline steps
    }


def reset_pipeline():
    """Reset semua state pipeline."""
    st.session_state.pipeline_state = {
        "raw_text": None,
        "preprocessed": None,
        "errors": None,
        "corrections": None,
        "validated_corrections": None,
        "evaluation": None,
        "current_step": 0,
    }


# ============================================================
# Sidebar
# ============================================================
with st.sidebar:
    st.markdown("## 📁 Upload Dokumen")

    uploaded_file = st.file_uploader(
        "Pilih file dokumen",
        type=["docx", "txt"],
        help="Format yang didukung: .docx, .txt",
    )

    if uploaded_file:
        st.success(f"📄 **{uploaded_file.name}** ({uploaded_file.size / 1024:.1f} KB)")

    st.markdown("---")

    # Tombol Proses
    col1, col2 = st.columns(2)
    with col1:
        process_btn = st.button(
            "🚀 Proses",
            type="primary",
            use_container_width=True,
            disabled=not uploaded_file,
        )
    with col2:
        reset_btn = st.button(
            "🔄 Reset",
            use_container_width=True,
        )

    if reset_btn:
        reset_pipeline()
        st.rerun()

    st.markdown("---")

    # Pipeline Status
    st.markdown("## 📋 Pipeline Status")

    pipeline_steps = [
        ("1. Document Acquisition", "upload"),
        ("2. Text Extraction", "extraction"),
        ("3. Preprocessing", "preprocessing"),
        ("4. Error Detection", "detection"),
        ("5. Correction Module", "correction"),
        ("6. Context Validation", "validation"),
        ("7. Generate Output", "output"),
        ("8. Evaluation", "evaluation"),
    ]

    current = st.session_state.pipeline_state["current_step"]

    for i, (name, key) in enumerate(pipeline_steps):
        step_num = i + 1
        if step_num < current:
            css_class = "step-done"
            icon = "✅"
        elif step_num == current:
            css_class = "step-active"
            icon = "⏳"
        elif key in ("correction", "validation"):
            css_class = "step-placeholder"
            icon = "🔴"
        else:
            css_class = "step-pending"
            icon = "⬜"

        st.markdown(
            f'<div class="pipeline-step {css_class}">{icon} {name}</div>',
            unsafe_allow_html=True,
        )

    st.markdown("---")

    # Module Status
    st.markdown("## ⚙️ Status Modul")
    module_status = get_module_status()
    for method, status in module_status.items():
        st.markdown(f"- **{method}**: ✅ {status}")

    val_status = get_validation_status()
    if val_status.get("loaded"):
        st.markdown(f"- **IndoBERT**: ✅ {val_status['status']}")
    else:
        st.markdown(f"- **IndoBERT**: ⏳ {val_status['status']}")


# ============================================================
# Main Pipeline Execution
# ============================================================
if process_btn and uploaded_file:
    state = st.session_state.pipeline_state

    # ---- Step 1 & 2: Document Acquisition + Text Extraction ----
    state["current_step"] = 2
    with st.spinner("📄 Mengekstrak teks dari dokumen..."):
        try:
            raw_text = extract_text(uploaded_file, uploaded_file.name)
            state["raw_text"] = raw_text
            st.toast("✅ Teks berhasil diekstrak!", icon="📄")
        except Exception as e:
            st.error(f"❌ Gagal mengekstrak teks: {str(e)}")
            st.stop()

    # ---- Step 3: Preprocessing ----
    state["current_step"] = 3
    with st.spinner("🔧 Memproses teks..."):
        preprocessed = preprocess_text(raw_text)
        state["preprocessed"] = preprocessed
        st.toast("✅ Preprocessing selesai!", icon="🔧")

    # ---- Step 4: Error Detection ----
    state["current_step"] = 4
    with st.spinner("🔍 Mendeteksi kesalahan..."):
        errors = detect_errors(
            preprocessed["sentences"],
            preprocessed["tokens"],
        )
        state["errors"] = errors
        st.toast(f"✅ Ditemukan {len(errors)} error!", icon="🔍")

    # ---- Step 5: Correction Module ----
    state["current_step"] = 5
    with st.spinner("✏️ Menerapkan koreksi..."):
        corrections = correct_errors(
            errors,
            preprocessed["sentences"],
            preprocessed["tokens"],
        )
        state["corrections"] = corrections
        st.toast(f"✅ {len(corrections)} koreksi dihasilkan!", icon="✏️")

    # ---- Step 6: Context Validation (IndoBERT) ----
    state["current_step"] = 6
    with st.spinner("🧠 Loading IndoBERT & validasi konteks..."):
        progress_bar = st.progress(0, text="Memuat model IndoBERT...")

        def update_progress(current, total):
            progress_bar.progress(
                current / total,
                text=f"Validasi koreksi {current}/{total} dengan IndoBERT..."
            )

        validated = validate_context(
            corrections, preprocessed["sentences"],
            progress_callback=update_progress
        )
        state["validated_corrections"] = validated
        progress_bar.empty()
        st.toast("✅ Validasi konteks selesai!", icon="🧠")

    # ---- Step 7 & 8: Evaluation ----
    state["current_step"] = 8
    with st.spinner("📊 Mengevaluasi hasil..."):
        eval_results = evaluate_corrections(errors, validated)
        state["evaluation"] = eval_results
        st.toast("✅ Evaluasi selesai!", icon="📊")

    st.success("🎉 Pipeline selesai! Lihat hasil di tab-tab di bawah.")
    st.rerun()


# ============================================================
# Main Content — Tabs
# ============================================================
state = st.session_state.pipeline_state

if state["raw_text"] is None:
    # Empty state
    st.markdown("""
    <div style="text-align: center; padding: 3rem 1rem; color: #888;">
        <div style="font-size: 4rem; margin-bottom: 1rem;">📄</div>
        <h3 style="color: #555;">Belum ada dokumen yang diproses</h3>
        <p>Upload file <code>.docx</code> atau <code>.txt</code> di sidebar, lalu klik <strong>🚀 Proses</strong></p>
    </div>
    """, unsafe_allow_html=True)

else:
    # Tabs
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📄 Teks Asli",
        "🔍 Deteksi Error",
        "✏️ Koreksi",
        "📊 Evaluasi",
        "📥 Download",
    ])

    # ---- Tab 1: Teks Asli ----
    with tab1:
        st.markdown('<div class="section-header">📄 Teks Asli & Statistik</div>', unsafe_allow_html=True)

        stats = get_statistics(state["raw_text"])

        # Metric cards
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value">{stats['jumlah_paragraf']}</div>
                <div class="metric-label">Paragraf</div>
            </div>""", unsafe_allow_html=True)
        with col2:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value">{stats['jumlah_kalimat']}</div>
                <div class="metric-label">Kalimat</div>
            </div>""", unsafe_allow_html=True)
        with col3:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value">{stats['jumlah_kata']}</div>
                <div class="metric-label">Kata</div>
            </div>""", unsafe_allow_html=True)
        with col4:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value">{stats['jumlah_karakter']}</div>
                <div class="metric-label">Karakter</div>
            </div>""", unsafe_allow_html=True)

        st.markdown("")

        # Teks asli
        st.text_area(
            "Teks yang diekstrak:",
            value=state["raw_text"],
            height=400,
            disabled=True,
        )

        # Preprocessing info
        if state["preprocessed"]:
            with st.expander("🔧 Detail Preprocessing"):
                st.markdown(f"**Jumlah kalimat (setelah split):** {len(state['preprocessed']['sentences'])}")
                st.markdown(f"**Total token:** {len(state['preprocessed']['all_tokens'])}")

                st.markdown("**Kalimat-kalimat:**")
                for i, sent in enumerate(state["preprocessed"]["sentences"][:20], 1):
                    st.markdown(f"{i}. {sent}")
                if len(state["preprocessed"]["sentences"]) > 20:
                    st.info(f"... dan {len(state['preprocessed']['sentences']) - 20} kalimat lagi.")

    # ---- Tab 2: Deteksi Error ----
    with tab2:
        st.markdown('<div class="section-header">🔍 Hasil Deteksi Error</div>', unsafe_allow_html=True)

        if state["errors"] is not None:
            errors = state["errors"]

            if len(errors) == 0:
                st.success("🎉 Tidak ada error yang terdeteksi!")
            else:
                # Summary cards
                error_types_count = {}
                for e in errors:
                    error_types_count[e.error_type] = error_types_count.get(e.error_type, 0) + 1

                cols = st.columns(min(len(error_types_count) + 1, 5))
                with cols[0]:
                    st.metric("Total Error", len(errors))
                for i, (etype, count) in enumerate(error_types_count.items(), 1):
                    if i < len(cols):
                        from config import ERROR_TYPES
                        with cols[i]:
                            st.metric(ERROR_TYPES.get(etype, etype), count)

                st.markdown("")

                # Error table
                df_errors = errors_to_dataframe(errors)
                st.dataframe(
                    df_errors,
                    use_container_width=True,
                    hide_index=True,
                )
        else:
            st.info("Jalankan pipeline terlebih dahulu.")

    # ---- Tab 3: Koreksi ----
    with tab3:
        st.markdown('<div class="section-header">✏️ Hasil Koreksi</div>', unsafe_allow_html=True)

        # Module status info
        val_status = get_validation_status()
        if val_status.get("loaded"):
            st.success(
                f"✅ **Context Validation IndoBERT** aktif — "
                "koreksi sudah divalidasi secara kontekstual."
            )
        elif "Error" in val_status.get("status", ""):
            st.warning(
                f"⚠️ **IndoBERT** gagal dimuat: {val_status['status']}. "
                "Koreksi tetap ditampilkan tanpa validasi konteks."
            )

        if state["corrections"] is not None:
            corrections = state["validated_corrections"] or state["corrections"]

            if len(corrections) == 0:
                st.info("Tidak ada koreksi yang dihasilkan.")
            else:
                st.metric("Total Koreksi", len(corrections))

                # Corrections table
                df_corrections = corrections_to_dataframe(corrections)
                st.dataframe(
                    df_corrections,
                    use_container_width=True,
                    hide_index=True,
                )

                # Preview teks terkoreksi
                st.markdown("---")
                st.markdown("### 📝 Preview Teks Terkoreksi")
                from utils.output_generator import apply_corrections_to_text
                corrected_text = apply_corrections_to_text(state["raw_text"], corrections)
                st.text_area(
                    "Teks setelah koreksi:",
                    value=corrected_text,
                    height=300,
                    disabled=True,
                )
        else:
            st.info("Jalankan pipeline terlebih dahulu.")

    # ---- Tab 4: Evaluasi ----
    with tab4:
        st.markdown('<div class="section-header">📊 Evaluasi Hasil Koreksi</div>', unsafe_allow_html=True)

        if state["evaluation"] is not None:
            eval_results = state["evaluation"]

            # Status banner
            if eval_results["is_acceptable"]:
                st.success(f"✅ **ACCEPTABLE** — Hasil memenuhi threshold ({ACCURACY_THRESHOLD:.0%})")
            else:
                st.error(f"❌ **BELUM ACCEPTABLE** — Perlu perbaikan (threshold: {ACCURACY_THRESHOLD:.0%})")

            # Metric cards
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric(
                    "Correction Coverage",
                    f"{eval_results['correction_coverage']:.1%}",
                )
            with col2:
                if eval_results["correction_accuracy"] is not None:
                    st.metric(
                        "Correction Accuracy",
                        f"{eval_results['correction_accuracy']:.1%}",
                    )
                else:
                    st.metric("Correction Accuracy", "N/A")
                    st.caption("⚠️ Ground truth belum tersedia")
            with col3:
                st.metric(
                    "Avg Confidence",
                    f"{eval_results['average_confidence']:.1%}",
                )

            # Full report
            st.markdown("---")
            report = format_evaluation_report(eval_results)
            st.markdown(report)

            # Revision summary
            if state["errors"] and (state["validated_corrections"] or state["corrections"]):
                st.markdown("---")
                corrections = state["validated_corrections"] or state["corrections"]
                summary = generate_summary(corrections, state["errors"])
                st.markdown(summary)
        else:
            st.info("Jalankan pipeline terlebih dahulu.")

    # ---- Tab 5: Download ----
    with tab5:
        st.markdown('<div class="section-header">📥 Download Hasil</div>', unsafe_allow_html=True)

        if state["corrections"] is not None:
            corrections = state["validated_corrections"] or state["corrections"]

            if len(corrections) == 0:
                st.info("Tidak ada koreksi — tidak ada file yang perlu di-download.")
            else:
                col1, col2, col3 = st.columns(3)

                with col1:
                    st.markdown("### 📄 Revised Document")
                    st.markdown("Dokumen final yang sudah dikoreksi.")
                    try:
                        revised_buffer = generate_revised_docx(state["raw_text"], corrections)
                        st.download_button(
                            label="📥 Download Revised .docx",
                            data=revised_buffer,
                            file_name="revised_document.docx",
                            mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                            use_container_width=True,
                        )
                    except Exception as e:
                        st.error(f"Gagal generate revised .docx: {e}")

                with col2:
                    st.markdown("### 📝 Annotated Document")
                    st.markdown("Dokumen dengan anotasi perubahan.")
                    try:
                        annotated_buffer = generate_annotated_docx(state["raw_text"], corrections)
                        st.download_button(
                            label="📥 Download Annotated .docx",
                            data=annotated_buffer,
                            file_name="annotated_document.docx",
                            mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                            use_container_width=True,
                        )
                    except Exception as e:
                        st.error(f"Gagal generate annotated .docx: {e}")

                with col3:
                    st.markdown("### 📊 Revision Summary")
                    st.markdown("Ringkasan revisi dalam format teks.")
                    summary_text = generate_summary(corrections, state["errors"])
                    st.download_button(
                        label="📥 Download Summary .md",
                        data=summary_text,
                        file_name="revision_summary.md",
                        mime="text/markdown",
                        use_container_width=True,
                    )
        else:
            st.info("Jalankan pipeline terlebih dahulu untuk menghasilkan file output.")


# ============================================================
# Footer
# ============================================================
st.markdown("---")
st.markdown(
    """
    <div style="text-align: center; color: #888; font-size: 0.8rem; padding: 1rem;">
        📝 Sistem Koreksi Dokumen Akademik | Pipeline: Document Acquisition → Text Extraction →
        Preprocessing → Error Detection → Correction → Context Validation → Output Generation → Evaluation
    </div>
    """,
    unsafe_allow_html=True,
)

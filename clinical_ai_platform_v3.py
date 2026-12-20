from io import BytesIO, StringIO
from docx import Document
from docx.shared import Inches
import numpy as np
import re
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from pypdf import PdfReader
from google import genai
from google.genai import types


st.set_page_config(page_title="Clinical AI Platform v3 (True RAG: SAP + aCRF)", layout="wide")
st.title("🏥 Clinical AI Platform v3 (True RAG + Multi-Agent)")
st.markdown("**`SAP.pdf` & `aCRF.pdf` (Chunking RAG)** + **Programmer Agent** + **Independent QC Reviewer Agent**")


st.sidebar.header("⚙️ Configuration")
api_key = st.sidebar.text_input("Enter your Gemini API Key:", type="password")
use_sample = st.sidebar.checkbox("Use built-in sample DM & AE data", value=True)

# ==========================================================
# 1. TRUE CHUNKING RAG ENGINE (53 & 123 PDF  pages)
# ==========================================================
def extract_pdf_chunks(uploaded_file, doc_name: str, chunk_size: int = 1500):
   
    chunks = []
    reader = PdfReader(uploaded_file)
    for page_num, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        text = re.sub(r"\s+", " ", text).strip()
        if not text:
            continue
        for i in range(0, len(text), chunk_size):
            chunk_text = text[i : i + chunk_size]
            chunks.append({
                "source": doc_name,
                "page": page_num,
                "text": chunk_text,
            })
    return chunks, len(reader.pages)

def get_embedding(text: str, api_key: str):
    """టెక్స్ట్‌ను Gemini text-embedding-004 ఉపయోగించి Vector (సంఖ్యల లిస్ట్) గా మారుస్తుంది."""
    client = genai.Client(api_key=api_key)
    res = client.models.embed_content(
        model="text-embedding-004",
        contents=text,
    )
    return np.array(res.embeddings[0].values, dtype=np.float32)

def cosine_similarity(vec_a, vec_b) -> float:
    """రెండు వెక్టర్స్ మధ్య ఎంత అర్థ-సామ్యం (semantic similarity) ఉందో లెక్కిస్తుంది."""
    denom = np.linalg.norm(vec_a) * np.linalg.norm(vec_b)
    if denom == 0:
        return 0.0
    return float(np.dot(vec_a, vec_b) / denom)

def search_semantic_rag_chunks(query: str, chunks: list, api_key: str, top_k: int = 5) -> str:
    """Semantic Vector Search: ప్రశ్న అర్థం ఆధారంగా టాప్ రిలవెంట్ SAP/aCRF పేజీలను వెతుకుతుంది."""
    if not chunks:
        return "No PDF uploaded. Using default Study DEMO-001 rules: SAFFL='Y' for non-missing RFSTDTC."
    try:
        query_vec = get_embedding(query, api_key)
        # ప్రతి chunk కి embedding ఒకేసారి తయారు చేసి cached ఉంచుకోవడం (ఫాస్ట్ రన్ కోసం)
        scored = []
        for c in chunks:
            if "embedding" not in c:
                c["embedding"] = get_embedding(c["text"], api_key)
            score = cosine_similarity(query_vec, c["embedding"])
            scored.append((score, c))
        scored.sort(key=lambda x: x[0], reverse=True)
        top_chunks = scored[:top_k]

        results = []
        for score, c in top_chunks:
            results.append(f"[{c['source']} | Page {c['page']} | Similarity: {score:.2f}]\n{c['text']}")
        return "\n\n---\n\n".join(results)
    except Exception as e:
        # ఏదైనా Embedding API సమస్య వస్తే సేఫ్‌గా Keyword Search కి ఫాల్‌బ్యాక్ అవుతుంది
        return f"Semantic search fallback ({e}). Please ensure API key is valid."

# ==========================================================
# 2. SDTM.DM & SDTM.AE load data 
# ==========================================================
dm_df, ae_df = None, None
if use_sample:
    dm_data = """USUBJID,ARM,AGE,SEX,RACE,COUNTRY,RFSTDTC
SUBJ-001,Drug A,45,M,ASIAN,IND,2026-01-05
SUBJ-002,Drug A,52,F,ASIAN,IND,2026-01-07
SUBJ-003,Drug A,68,M,WHITE,USA,2026-01-10
SUBJ-004,Drug A,39,F,ASIAN,IND,2026-01-12
SUBJ-005,Placebo,41,M,ASIAN,IND,2026-01-06
SUBJ-006,Placebo,58,F,BLACK,USA,2026-01-08
SUBJ-007,Placebo,65,M,WHITE,USA,2026-01-11
SUBJ-008,Placebo,49,F,ASIAN,IND,2026-01-15
SUBJ-009,Placebo,33,M,ASIAN,IND,"""

    ae_data = """USUBJID,ARM,AEDECOD,AESEV,AESER,AEREL
SUBJ-001,Drug A,Headache,MILD,N,RELATED
SUBJ-002,Drug A,Nausea,MODERATE,N,POSSIBLY RELATED
SUBJ-003,Drug A,Hepatotoxicity,SEVERE,Y,RELATED
SUBJ-004,Placebo,Fatigue,MILD,N,NOT RELATED
SUBJ-005,Drug A,Rash,MILD,N,RELATED
SUBJ-006,Placebo,Headache,MODERATE,N,NOT RELATED"""

    adtte_data = """USUBJID,ARM,PARAMCD,AVAL,CNSR
SUBJ-001,Drug A,PFS,12.5,0
SUBJ-002,Drug A,PFS,15.2,1
SUBJ-003,Drug A,PFS,8.4,0
SUBJ-004,Drug A,PFS,18.0,1
SUBJ-005,Placebo,PFS,5.1,0
SUBJ-006,Placebo,PFS,7.3,0
SUBJ-007,Placebo,PFS,9.0,1
SUBJ-008,Placebo,PFS,4.2,0"""

    adtte_df = pd.read_csv(StringIO(adtte_data))
    dm_df = pd.read_csv(StringIO(dm_data))
    ae_df = pd.read_csv(StringIO(ae_data))
else:
    col_u1, col_u2 = st.columns(2)
    with col_u1:
        dm_file = st.file_uploader("Upload SDTM DM CSV", type=["csv"])
        if dm_file is not None:
            dm_df = pd.read_csv(dm_file)
    with col_u2:
        ae_file = st.file_uploader("Upload SDTM AE CSV", type=["csv"])
        if ae_file is not None:
            ae_df = pd.read_csv(ae_file)

if dm_df is not None and ae_df is not None:
    with st.expander("📄 Preview Raw Datasets (DM & AE)"):
        c1, c2 = st.columns(2)
        with c1:
            st.caption("SDTM.DM")
            st.dataframe(dm_df, width='stretch')
        with c2:
            st.caption("SDTM.AE")
            st.dataframe(ae_df, width='stretch')

# ==========================================================
# 3. Deterministic Python Tools (Zero Hallucination)
# ==========================================================
def retrieve_study_docs(query: str) -> str:
    """Semantic Vector RAG Tool: Searches SAP.pdf and aCRF.pdf by meaning using Gemini Embeddings."""
    return search_semantic_rag_chunks(query, all_chunks, api_key, top_k=5)

def run_adsl_safety_check() -> str:
    """Derives ADSL from DM using SAFFL rule (non-missing RFSTDTC) and returns Safety Set counts and excluded subjects."""
    adsl = dm_df.copy()
    adsl["SAFFL"] = adsl["RFSTDTC"].apply(
        lambda x: "Y" if pd.notna(x) and str(x).strip() != "" else "N"
    )
    saf = adsl[adsl["SAFFL"] == "Y"]
    excluded = adsl[adsl["SAFFL"] == "N"]["USUBJID"].tolist()
    arm_counts = saf["ARM"].value_counts().to_dict()
    return f"Safety Set N={len(saf)}. By Arm: {arm_counts}. Excluded (SAFFL='N'): {excluded}"

def get_demographics_stats(arm: str = "ALL") -> str:
    """Calculates exact AGE statistics (n, Mean, SD, Median, Min, Max) and Sex/Race counts for Safety Set."""
    adsl = dm_df[dm_df["RFSTDTC"].notna() & (dm_df["RFSTDTC"].astype(str).str.strip() != "")]
    if arm != "ALL":
        adsl = adsl[adsl["ARM"] == arm]
    if adsl.empty:
        return f"No subjects found for arm: {arm}"
    s = adsl["AGE"]
    return (
        f"Arm={arm}, n={len(s)}, Mean={s.mean():.1f}, SD={s.std():.2f}, "
        f"Median={s.median():.1f}, Min={s.min()}, Max={s.max()}, "
        f"Sex={adsl['SEX'].value_counts().to_dict()}, Race={adsl['RACE'].value_counts().to_dict()}"
    )

def get_ae_safety_summary() -> str:
    """Calculates exact Adverse Events (Table 14.3/14.4) metrics: total AEs, arm counts, SAEs."""
    total_ae = len(ae_df)
    uniq_subj = ae_df["USUBJID"].nunique()
    arm_counts = ae_df.groupby("ARM")["USUBJID"].count().to_dict()
    sae_df = ae_df[ae_df["AESER"] == "Y"]
    sae_text = sae_df[["USUBJID", "ARM", "AEDECOD", "AESEV", "AEREL"]].to_dict(orient="records")
    return (
        f"Total AEs={total_ae}, Unique Subjects with AE={uniq_subj}, "
        f"Events by Arm={arm_counts}, Serious AEs (AESER='Y')={sae_text}"
    )

def compute_km_curve(df_arm: pd.DataFrame):
    """Pure Python/Pandas Kaplan-Meier Survival Curve calculator (CNSR: 0=Event, 1=Censored)."""
    df_sorted = df_arm.sort_values("AVAL")
    n_at_risk = len(df_sorted)
    times = [0.0]
    surv_probs = [1.0]
    current_surv = 1.0

    for t, group in df_sorted.groupby("AVAL"):
        events = (group["CNSR"] == 0).sum()
        if events > 0:
            current_surv *= (1 - events / n_at_risk)
            times.append(float(t))
            surv_probs.append(float(current_surv))
        n_at_risk -= len(group)

    # Median Survival Time (50% survival threshold)
    median_time = None
    for t, s in zip(times, surv_probs):
        if s <= 0.5:
            median_time = t
            break
    return times, surv_probs, median_time

def plot_kaplan_meier(adtte_df: pd.DataFrame):
    """Generates a matplotlib Kaplan-Meier PFS survival plot by Treatment Arm."""
    fig, ax = plt.subplots(figsize=(7, 4))
    for arm in sorted(adtte_df["ARM"].unique()):
        arm_df = adtte_df[adtte_df["ARM"] == arm]
        times, probs, med = compute_km_curve(arm_df)
        label = f"{arm} (Median: {med:.1f} mo)" if med is not None else f"{arm} (Median: NR)"
        ax.step(times, probs, where="post", linewidth=2, label=label)

    ax.axhline(0.5, color="gray", linestyle="--", linewidth=0.8, alpha=0.7)
    ax.set_title("Kaplan-Meier Plot: Progression-Free Survival (PFS)")
    ax.set_xlabel("Time (Months)")
    ax.set_ylabel("Survival Probability")
    ax.set_ylim(0, 1.05)
    ax.legend()
    ax.grid(True, linestyle=":", alpha=0.5)
    plt.tight_layout()
    return fig

def get_adtte_survival_summary() -> str:
    """Calculates exact ADTTE (PFS) survival metrics: Events, Censored, and Median PFS by Treatment Arm."""
    lines = []
    for arm in sorted(adtte_df["ARM"].unique()):
        arm_df = adtte_df[adtte_df["ARM"] == arm]
        events = int((arm_df["CNSR"] == 0).sum())
        censored = int((arm_df["CNSR"] == 1).sum())
        _, _, med = compute_km_curve(arm_df)
        med_str = f"{med:.1f} months" if med is not None else "Not Reached (NR)"
        lines.append(f"Arm={arm}: n={len(arm_df)}, Events(CNSR=0)={events}, Censored(CNSR=1)={censored}, Median PFS={med_str}")
    return " | ".join(lines)


def generate_docx_report(prog_text: str, qc_text: str, km_fig=None) -> bytes:
    """Programmer Agent CSR output & QC Audit report in professinol Word (.docx) change to file"""
    doc = Document()
    doc.add_heading("Clinical Study Report (CSR) & QC Audit", level=0)
    doc.add_paragraph("Generated by Clinical AI Multi-Agent Platform (RAG: SAP & aCRF)")

    doc.add_heading("1. Clinical Programmer Agent Output (CSR Summary)", level=1)
    for line in prog_text.splitlines():
        clean_line = line.strip()
        if clean_line:
            doc.add_paragraph(clean_line)
        
    if km_fig is not None:
        img_buf = BytesIO()
        km_fig.savefig(img_buf, format="png", dpi=150, bbox_inches="tight")
        img_buf.seek(0)
        doc.add_heading("Efficacy: Kaplan-Meier Plot (PFS)", level=2)
        doc.add_picture(img_buf, width=Inches(6.0))        

    doc.add_page_break()

    doc.add_heading("2. Independent QC Reviewer Audit Report", level=1)
    for line in qc_text.splitlines():
        clean_line = line.strip()
        if clean_line:
            doc.add_paragraph(clean_line)

    buffer = BytesIO()
    doc.save(buffer)
    buffer.seek(0)
    return buffer.getvalue()
# ==========================================================
# 4. Multi-Agent Execution UI
# ==========================================================
st.subheader("💬 Give a Task to the Multi-Agent Clinical Team")
user_task = st.text_area(
    "Instruction:",
    value=(
        "1. Search SAP.pdf and aCRF.pdf for Safety Population (SAFFL), AE grading/relationship (SUPPAE, AEREL), and DLT rules. "
        "2. Derive the Safety Population and present Table 14.1 Demographics SEPARATELY for Drug A, Placebo, and Overall Total. "
        "3. Summarize Adverse Events (total, by arm, and exact SAE subject ID). "
        "4. Write a CSR-ready executive summary."
    ),
    height=100,
)


if "prog_output" not in st.session_state:
    st.session_state.prog_output = None
if "qc_output" not in st.session_state:
    st.session_state.qc_output = None

if st.button("🚀 Run Multi-Agent True RAG Analysis"):
    if not api_key:
        st.error(" Gemini API Key ")
    elif dm_df is None or ae_df is None:
        st.error("please DM and AE CSV file uplode")
    else:
        client = genai.Client(api_key=api_key)

        with st.spinner("Programmer Agent SAP/aCRF scearch the page  , DM & AE టూrun the tool "):
            try:
                prog_chat = client.chats.create(
                    model="gemini-3.5-flash-lite",
                    config=types.GenerateContentConfig(
                        tools=[
                            retrieve_study_docs,
                            run_adsl_safety_check,
                            get_demographics_stats,
                            get_ae_safety_summary,
                            get_adtte_survival_summary,
                        ],
                        system_instruction=(
                            "You are an expert Clinical SAS Programmer Agent. "
                            "Always call retrieve_study_docs for SAP/aCRF rules (cite page numbers), "
                            "run_adsl_safety_check, get_demographics_stats separately for 'Drug A', 'Placebo', and 'ALL', "
                            "and get_ae_safety_summary. "
                            "CRITICAL: Always present Demographics (Age Mean, SD, Median, Min-Max, Sex, Race) "
                            "separately for EACH treatment arm ('Drug A' and 'Placebo') AND overall total."
                        ),
                    ),
                )
                st.session_state.prog_output = prog_chat.send_message(user_task).text
            except Exception as e:
                st.error(f"Programmer Agent Error: {e}")
                st.stop()

        with st.spinner("QC Reviewer Agent "):
            try:
                qc_prompt = f"""
You are a Senior Independent Clinical QC Reviewer Agent.
Audit the Programmer Agent's output below against the verified ground truth.

GROUND TRUTH (PYTHON PANDAS):
- Safety Set: {run_adsl_safety_check()}
- Drug A Demographics: {get_demographics_stats('Drug A')}
- Placebo Demographics: {get_demographics_stats('Placebo')}
- Overall Total Demographics: {get_demographics_stats('ALL')}
- Adverse Events: {get_ae_safety_summary()}
- ADTTE Survival (PFS): {get_adtte_survival_summary()}

PROGRAMMER AGENT OUTPUT:
{st.session_state.prog_output}

Provide a structured QC Audit Report:
1. Overall Status: PASS or FAIL
2. Verification Checklist (SAFFL exclusion, Demographics reported separately by Arm + Overall, AE totals by arm, SAE Subject ID & Event)
3. Discrepancies Found (list any, or 'None')
"""
                qc_chat = client.chats.create(
                    model="gemini-3.5-flash-lite",
                    config=types.GenerateContentConfig(
                        system_instruction="You are a strict Clinical QC Auditor. Compare exact digits and arm-by-arm presentation."
                    ),
                )
                st.session_state.qc_output = qc_chat.send_message(qc_prompt).text
            except Exception as e:
                st.error(f"QC Agent Error: {e}")


if st.session_state.prog_output and st.session_state.qc_output:
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("### 👨‍💻 Agent 1: Clinical Programmer")
        st.success("Programmer Agent Completed!")
        st.markdown(st.session_state.prog_output)
    with col2:
        st.markdown("### 🕵️ Agent 2: QC Reviewer")
        st.info("QC Audit Completed!")
        st.markdown(st.session_state.qc_output)

    st.subheader("📈 Efficacy: Kaplan-Meier Plot (PFS)")
    km_fig = plot_kaplan_meier(adtte_df)
    st.pyplot(km_fig)

    st.divider()
    docx_bytes = generate_docx_report(
        st.session_state.prog_output,
        st.session_state.qc_output,
        km_fig=km_fig,
    )
    st.download_button(
        label="📄 Download Automated CSR, Plot & QC Report (.docx)",
        data=docx_bytes,
        file_name="Clinical_CSR_and_QC_Report.docx",
        mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    )
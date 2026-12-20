# Clinical-AI-Multi-Agent-Platform-
Clinical AI Multi-Agent Platform (RAG + CDISC + Automated QC)
# 🏥 Clinical AI Multi-Agent Platform (RAG + CDISC + Automated QC)

An end-to-end **Generative AI & Multi-Agent System** for Clinical Trials that automates **SDTM/ADaM safety analysis**, **Table 14.1 Demographics**, **Adverse Event summaries**, **CSR narrative generation**, and **Independent QC Auditing**—grounded by **True Chunking RAG** over Study Protocol/SAP and aCRF PDFs.

## 🚀 Key Features
- **Zero-Hallucination Architecture:** All counting, population flags (`SAFFL`), descriptive statistics (`Mean`, `SD`, `Median`, `Min–Max`), and SAE filtering are computed deterministically via **Python Pandas**. The LLM (`gemini-3.5-flash-lite`) is used strictly for RAG reasoning, CSR-ready narrative drafting, and QC auditing.
- **True Chunking PDF RAG:** Parses and searches across large **SAP** and **aCRF** PDFs (`pypdf`) to retrieve relevant rules (`SAFFL`, `SUPPAE`, `AEREL`, `DLT`) with page citations.
- **Multi-Agent Workflow (Gemini Function Calling):**
  - **Agent 1 (Clinical Programmer Agent):** Calls RAG and deterministic Python tools to generate Table 14.1 Demographics (by arm & overall), AE summaries, and a CSR executive summary.
  - **Agent 2 (Independent QC Reviewer Agent):** Audits Agent 1's output digit-by-digit against Pandas ground truth and issues a formal **PASS / FAIL** QC Audit Report.
- **Streamlit Web UI & Automated `.docx` Export:** Upload custom CSV/PDF files, run the multi-agent pipeline interactively, and download a formatted **CSR & QC Audit Word report (`.docx`)** using `python-docx`.

## 🛠️ Tech Stack
- **Language:** Python 3.x
- **AI / LLM:** Google Gemini API (`google-genai`, `gemini-3.5-flash-lite`) with Function Calling
- **Data Processing:** Pandas
- **RAG / PDF Parsing:** `pypdf`
- **UI & Reporting:** Streamlit, `python-docx`

## ⚙️ How to Run Locally
1. Install dependencies:
   ```bash
   pip install google-genai pandas streamlit pypdf python-docx

# Loan Application Credit Assessment — Governed Agentic Underwriting System

An enterprise-grade, governed agentic AI system for automated loan underwriting and credit risk assessment. Built using a **5-Module Governed Agentic Architecture** (**Google ADK + CrewAI + MCP + Hybrid RAG + LangGraph**) integrated with a **Java / Spring Boot** Core Banking & Credit Bureau backend.

## Architecture Overview

The system combines deterministic financial engines, strict PII redaction, indirect prompt-injection defenses, policy-grounded RAG, and Human-in-the-Loop (Maker-Checker) governance:

```text
[ADK Web UI / Loan Officer]
         │
         ▼
1. loan_underwriting_agent/agent.py  (Google ADK Root Agent)
         │
         ▼
2. m3_underwriting_crew.py           (CrewAI 3-Agent Sequential Underwriting)
   ├── Financial & Ratio Analyst
   ├── Policy Compliance Officer
   └── Credit Risk Assessor ──► Structured CreditAssessmentBrief (Pydantic)
         │
         ├───────────────────────────┬───────────────────────────┐
         ▼                           ▼                           ▼
3. m2_bureau_mcp.py          4. m1_policy_rag.py         [Java Spring Boot :8080]
   (MCP Server / stdio)         (Hybrid BM25 + Vector)    ├── /api/v1/bureau
   ├── PII Masking              └── Policy Citations      ├── /api/v1/statements
   └── <untrusted> Isolation        [POL-DTI-04], etc.    ├── /api/v1/kyc
                                                          └── /api/v1/ratios
         │
         ▼
5. m4_governance_graph.py            (LangGraph State Machine)
   ├── policy_gate (Verifies mandatory policy citations)
   └── human_approval_node (interrupt() for Maker-Checker Sign-Off)
```

## Core Modules

| Module | File | Responsibility |
| :--- | :--- | :--- |
| **Root Orchestrator** | `agent/agent.py` | Google ADK `root_agent` (`gemini-2.5-flash`) acting as the conversational entry point and routing evaluation requests. |
| **MCP Data & Security Bridge** | `agent/m2_bureau_mcp.py` | Model Context Protocol (`stdio`) server connecting agents to Java Spring Boot banking endpoints with automated PII masking and `<untrusted>` tag wrapping. |
| **Hybrid Policy RAG** | `agent/m1_policy_rag.py` | Hybrid search (BM25 keyword + Vector embeddings with Reciprocal Rank Fusion) over internal credit policies to enforce exact rule citations. |
| **Multi-Agent Crew** | `agent/m3_underwriting_crew.py` | Sequential 3-agent CrewAI pipeline producing a validated `CreditAssessmentBrief` (`GRADE_A`, `GRADE_B`, `GRADE_C`, or `REJECT`). |
| **Governance & HITL Gate** | `agent/m4_governance_graph.py` | LangGraph workflow enforcing deterministic policy citation checks and pausing via `interrupt()` for Senior Credit Manager (Checker) approval. |

## Security & Governance Controls

1. **Automated Regex PII Redaction (`m2_bureau_mcp.py`)**
   * **Indian PAN:** `ABCDE1234F` $\rightarrow$ `XXXXX1234X`
   * **US SSN:** `123-45-6789` $\rightarrow$ `XXX-XX-6789`
   * **Aadhaar Number:** `1234 5678 9012` $\rightarrow$ `XXXX-XXXX-9012`
   * **Bank Account Numbers:** `918273645012` $\rightarrow$ `XXXXXX5012`

2. **Indirect Prompt Injection Isolation**
   * Free-text external fields (`bureau_remarks`, `recent_narrations`, `employer_verification_notes`) are stripped of tag-breakout attempts and wrapped in `<untrusted>...</untrusted>` boundaries before entering LLM context windows.

3. **Deterministic Financial Calculations**
   * EMI, Debt-to-Income (DTI), and FOIR calculations are offloaded from the LLM to deterministic formulas / Java `BigDecimal` endpoints (`/api/v1/ratios`) to eliminate arithmetic drift.

4. **Maker-Checker Human-in-the-Loop**
   * No loan sanction is finalized without passing `policy_gate` citation verification and receiving explicit human sign-off at the LangGraph `interrupt()` checkpoint.

## Project Structure

```text
Loan-Application-Credit-Assessment/
├── README.md
└── Loan Application Credit Assessment/
    ├── agent/
    │   ├── __init__.py
    │   ├── agent.py                 # ADK root_agent entry point
    │   ├── m2_bureau_mcp.py         # MCP server (Bureau, Bank, KYC, Ratios)
    │   ├── m1_policy_rag.py         # (Planned) Hybrid BM25 + Vector RAG
    │   ├── m3_underwriting_crew.py  # (Planned) CrewAI underwriting pipeline
    │   └── m4_governance_graph.py   # (Planned) LangGraph Maker-Checker gate
    └── test/
        └── test_m2_mcp.py           # Local stdio MCP client integration test
```

## Getting Started

### Prerequisites
* **Python 3.11+**
* **Java 17+ & Spring Boot** (for live core banking backend on port `8080`, optional when using mock mode)

### Installation
```bash
pip install mcp httpx pydantic
```
*(Note: If using `mcp` v2.x, ensure `from mcp.server.mcpserver import MCPServer` is used; for `mcp<2`, use `from mcp.server.fastmcp import FastMCP`.)*

### Environment Variables

| Variable | Default | Description |
| :--- | :--- | :--- |
| `USE_MOCK_BACKEND` | `true` | Uses built-in mock banking/bureau payloads when `true`; connects to Spring Boot when `false`. |
| `JAVA_CORE_BASE_URL` | `http://localhost:8080/api/v1` | Base URL for the Java Spring Boot Core Banking service. |

## Running Local Tests

Verify the MCP server (`m2_bureau_mcp.py`), tool registration, PII redaction, and `<untrusted>` tag isolation using the test client:

```bash
cd "Loan Application Credit Assessment/test"
python test_m2_mcp.py
```

### Expected Output
* Discovers all 4 tools: `get_credit_bureau_report`, `get_bank_statement_summary`, `get_kyc_record`, and `calculate_financial_ratios`.
* Confirms PAN/account numbers are masked and hostile narrations are wrapped in `<untrusted>...</untrusted>`.
* Computes proposed EMI (`48753.67`) and DTI (`46.38%`) for sample application `APP-2091`.

## Roadmap

- [x] **Module 2 (`m2_bureau_mcp.py`)**: MCP server with Java REST integration, PII masking, and `<untrusted>` payload wrapping.
- [ ] **Module 1 (`m1_policy_rag.py`)**: Hybrid BM25 + Vector RRF policy retriever.
- [ ] **Module 3 (`m3_underwriting_crew.py`)**: CrewAI 3-agent sequential underwriting workflow.
- [ ] **Module 4 (`m4_governance_graph.py`)**: LangGraph `policy_gate` and `interrupt()` Maker-Checker checkpointing.
- [ ] **Root Agent (`agent.py`)**: Full end-to-end orchestration via ADK Web UI.
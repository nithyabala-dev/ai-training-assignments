# Loan Application Credit Assessment

A Python-based loan underwriting demonstration using Google ADK, CrewAI, Model Context Protocol (MCP), and hybrid policy retrieval. The application gathers credit and financial data, performs a sequential three-agent review, and returns a Pydantic `CreditAssessmentBrief`.

## How It Works

```text
Loan officer / ADK Web UI
            |
            v
agent/agent.py
Google ADK root_agent
            |
            v
review_crew/review_loan_application.py
CrewAI sequential crew
  1. Financial & Ratio Analyst
  2. Policy Compliance Officer
  3. Credit Risk Assessor
            |
     +------+------+
     |             |
     v             v
MCP stdio server  Hybrid policy RAG
m2_bureau_mcp.py  policy_rag.py
```

The ADK agent first collects the application ID and loan terms. It then calls `review_loan_application()`, which runs the CrewAI workflow and returns a structured result.

## Implemented Components

| Component | Location | Responsibility |
| :--- | :--- | :--- |
| ADK root agent | `Loan Application Credit Assessment/agent/agent.py` | Conversational entry point; exposes loan assessment and decision-recording tools. |
| MCP bureau server | `Loan Application Credit Assessment/mcp_servers/m2_bureau_mcp.py` | FastMCP stdio server for bureau, bank, KYC, and financial-ratio data. |
| Underwriting crew | `Loan Application Credit Assessment/review_crew/review_loan_application.py` | Runs the three-agent sequential credit review. |
| Policy RAG | `Loan Application Credit Assessment/review_crew/policy_rag.py` | Loads PDF/TXT/Markdown policies and combines BM25 and semantic-vector search with Reciprocal Rank Fusion. |
| Assessment schema | `Loan Application Credit Assessment/review_crew/schemas.py` | Pydantic `CreditAssessmentBrief` returned by the crew. |
| MCP integration test | `Loan Application Credit Assessment/test/test_m2_mcp.py` | Starts the MCP server over stdio and verifies tool calls and sanitization. |

## MCP Tools

The MCP server exposes four tools:

- `get_credit_bureau_report(application_id)` — bureau score, accounts, debt, delinquencies, and remarks.
- `get_bank_statement_summary(application_id)` — inflows, outflows, existing EMI, bounced cheques, and narrations.
- `get_kyc_record(application_id)` — KYC status, employment type, and employer notes.
- `calculate_financial_ratios(application_id, requested_amount, tenure_months, annual_interest_rate)` — proposed EMI and DTI.

In mock mode, the ratio calculation is performed locally. In Java backend mode, the ratio request is sent to `POST /api/v1/ratios`.

## Security and Data Handling

- PII patterns for PAN, US SSN, Aadhaar, and bank account numbers are masked in returned payloads (12-digit identifiers are shown as `XXXX-XXXX-<last 4>`).
- Bureau remarks, recent transaction narrations, employer verification notes, and related configured fields are wrapped in `<untrusted>...</untrusted>` tags.
- `<untrusted>` and `</untrusted>` sequences are removed from external text before wrapping to reduce tag breakout attempts.
- Crew instructions tell the financial analyst to treat text inside `<untrusted>` tags as untrusted data.

Mock responses are defined in `m2_bureau_mcp.py`; no live banking database or Java service is included in this repository.

## Policy Retrieval

`policy_rag.py` reads supported policy files recursively from `review_crew/policies/`, including:

- PDF
- Plain text
- Markdown

It splits documents into policy sections and chunks, performs BM25 and `sentence-transformers/all-MiniLM-L6-v2` vector retrieval, and merges the top 8 results from each method using Reciprocal Rank Fusion. The public search function returns the top 5 passages with policy ID, source, page, chunk ID, and RRF score.

Policy documents are cached in-process. Restart the Python process after changing a policy file.

## Project Structure

```text
Capstone Project/
├── README.md
└── Loan Application Credit Assessment/
    ├── agent/
    │   ├── __init__.py
    │   └── agent.py
    ├── mcp_servers/
    │   └── m2_bureau_mcp.py
    ├── review_crew/
    │   ├── policy_rag.py
    │   ├── review_loan_application.py
    │   ├── schemas.py
    │   └── policies/
    │       └── sample_credit_policy_manual.pdf
    └── test/
        └── test_m2_mcp.py
```

## Prerequisites

- Python 3.12 or later is used in the local workspace.
- Internet access or a configured provider for the Gemini models used by ADK and CrewAI.
- An optional Java/Spring Boot core-banking service for live backend mode.

Python packages referenced by the current code include:

```text
google-adk
crewai
mcp
httpx
pydantic
numpy
pypdf
rank-bm25
sentence-transformers
```

Install packages according to the environment used to run the project. A `requirements.txt` or `pyproject.toml` is not currently included.

## Configuration

| Variable | Default | Description |
| :--- | :--- | :--- |
| `USE_MOCK_BACKEND` | `true` | Use built-in mock bureau, bank, KYC, and ratio data when enabled. |
| `JAVA_CORE_BASE_URL` | `http://localhost:8080/api/v1` | Base URL for the optional Java/Spring Boot backend. |
| `GOOGLE_API_KEY` | Not set | API credential for Gemini model calls, if required by your ADK/CrewAI provider configuration. |

LLM model names used in code:

- ADK agent: `gemini-3.5-flash-lite`
- CrewAI: `gemini/gemini-3.5-flash-lite`

## Run the MCP Integration Test

From the project root:

```powershell
$env:USE_MOCK_BACKEND="true"
python ".\Loan Application Credit Assessment\test\test_m2_mcp.py"
```

The test starts `m2_bureau_mcp.py`, lists all four tools, calls the bureau, bank, and ratio tools, and checks representative PII masking and `<untrusted>` wrapping.

## Run the ADK Agent

From the `Loan Application Credit Assessment` directory, start the ADK web interface from the parent package location:

```powershell
cd ".\Loan Application Credit Assessment"
adk web
```

Configure an API credential such as `GOOGLE_API_KEY` before starting. The agent asks for missing application inputs rather than guessing:

- `application_id`
- `requested_amount`
- `tenure_months`
- `annual_interest_rate`

## Run the Crew Directly

The review module also supports command-line execution:

```powershell
cd ".\Loan Application Credit Assessment"
python -m review_crew.review_loan_application APP-2091 1500000 36 10.5
```

This requires CrewAI, Gemini credentials, the MCP package, and the policy-RAG dependencies.

## Java/Spring Boot Backend

Backend endpoints used when `USE_MOCK_BACKEND=false`:

| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| GET | `/api/v1/bureau/{application_id}` | Bureau report |
| GET | `/api/v1/statements/{application_id}` | Bank statement summary |
| GET | `/api/v1/kyc/{application_id}` | KYC record |
| POST | `/api/v1/ratios` | Financial ratios |

The Java/Spring Boot backend source is not included in this repository. Use mock mode for local MCP testing and policy/crew development.

## Assessment Output

`CreditAssessmentBrief` contains:

- `application_id`
- `summary`
- `risk_grade`
- `calculated_dti_percent` — DTI in percentage points, for example `46.2`
- `recommended_action`

The ADK decision tool only records a decision status and does not implement an actual approval workflow. There is currently no LangGraph governance or automated Maker-Checker checkpoint in the codebase.
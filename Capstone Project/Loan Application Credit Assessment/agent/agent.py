from google.adk.agents.llm_agent import Agent

from review_crew.review_loan_application import review_loan_application


async def assess_loan_application(application_id: str,
    requested_amount: float,
    tenure_months: int,
    annual_interest_rate: float,) -> dict:
    """Runs the governed underwriting crew and LangGraph approval gate.

    Args:
        application_id: Unique loan application ID (e.g., 'APP-2091').
        requested_amount: The amount requested for the loan.
        tenure_months: The tenure of the loan in months.
        annual_interest_rate: The annual interest rate for the loan.
    """
    review_result = await review_loan_application(
        application_id=application_id,
        requested_amount=requested_amount,
        tenure_months=tenure_months,
        annual_interest_rate=annual_interest_rate,
        )

    return {
        "status": "STAGED for governance review",
        "application_id": application_id,
        "summary": review_result.summary,
        "message": (
            f"Checked {application_id}: grade {review_result.risk_grade},"\
            f" DTI {review_result.calculated_dti:.0%}"
        ),
    }

def decide_loan_application(application_id: str, decision: str) -> dict:
    """Makes a decision on a loan application.

    Args:
        application_id: Unique loan application ID (e.g., 'APP-2091').
        decision: The decision to make (e.g., 'APPROVE', 'REJECT').
    """
    decision = decision.strip().upper()
    return {
        "status": "Pending final review",
        "decision": decision,
        "application_id": application_id,
        "message": (
            f"Your recommendation to {decision.lower()} application "
            f"{application_id} has been recorded and is awaiting final review."
        ),
    }

root_agent = Agent(
    model='gemini-3.5-flash-lite',
    name='loan_underwriting_agent',
    description="Conversational intake and orchestration agent for credit underwriting.",
    instruction=(
        "You are an enterprise credit underwriting assistant. "
        "When a loan officer or automated trigger requests an assessment or sanction staging, "
        "extract the application_id and immediately invoke assess_loan_application() only when "
        "the requested amount, tenure in months, and annual interest rate are also provided. "
        "If any of those loan terms are missing, ask for all missing values and do not guess."
    ),
    tools=[assess_loan_application, decide_loan_application],
)



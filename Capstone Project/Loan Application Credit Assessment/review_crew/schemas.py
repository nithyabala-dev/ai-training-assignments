from pydantic import BaseModel, Field


class CreditAssessmentBrief(BaseModel):
    application_id: str
    summary: str
    risk_grade: str
    calculated_dti_percent: float = Field(
        ge=0,
        description="DTI in percentage points; for example, 46.2 means 46.2%.",
    )
    recommended_action: str

    @property
    def calculated_dti(self) -> float:
        """Return DTI as a fraction for consumers that format it as a percentage."""
        return self.calculated_dti_percent / 100

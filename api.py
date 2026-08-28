import os
import sys
from pathlib import Path
from typing import Dict, Any, Optional, List
from fastapi import FastAPI, HTTPException, Body
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# ---------------------------------------------------------
# PATH CONFIGURATION & IMPORTS
# ---------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
CORE_DIR = BASE_DIR / "core"
DOCS_DIR = BASE_DIR / "data" / "documents"

if str(CORE_DIR) not in sys.path:
    sys.path.insert(0, str(CORE_DIR))

from loan_agent import loan_graph
from ml_risk_model import predict_approval
from verification import verify_cross_documents
from risk_engine import calculate_risk
from convex_client import convex_db

# ---------------------------------------------------------
# FASTAPI APP INITIALIZATION
# ---------------------------------------------------------
app = FastAPI(
    title="LoanLens Enterprise Backend API",
    description=(
        "Production-ready REST API for LoanLens Banking Risk & Automated Credit Underwriting Engine. "
        "Provides endpoints for LangGraph Agent Intake, ML Credit Scoring with SHAP Explainability, "
        "and Cross-Document Fraud Verification."
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------
# REQUEST & RESPONSE SCHEMAS
# ---------------------------------------------------------
class FormInputs(BaseModel):
    cibil_score: int = Field(778, description="Credit CIBIL Score (300-900)")
    loan_amount: float = Field(29900000.0, description="Requested Loan Amount in currency units")
    loan_term: int = Field(10, description="Loan Tenure in years")
    income_annum: float = Field(9600000.0, description="Declared Annual Income")
    bank_asset_value: float = Field(8000000.0, description="Liquid Bank Assets Value")
    no_of_dependents: Optional[int] = Field(2, description="Number of Dependents")
    education: Optional[str] = Field("Graduate", description="Applicant Education Level")
    self_employed: Optional[str] = Field("No", description="Self-Employed Status (Yes/No)")


class LoanIntakeRequest(BaseModel):
    loan_id: str = Field("LN-2026-1001", description="Unique Loan Reference ID")
    client_name: str = Field("Ananya Sharma", description="Applicant Full Name")
    form_inputs: FormInputs
    preset_folder: Optional[str] = Field("loan_1", description="Demo document folder under data/documents (e.g. loan_1, loan_2, loan_3, loan_4)")


class PredictRiskRequest(BaseModel):
    cibil_score: int = Field(750, description="Credit Score (300-900)")
    income_annum: float = Field(8000000.0, description="Annual Income")
    loan_amount: float = Field(20000000.0, description="Loan Amount")
    loan_term: int = Field(10, description="Loan Tenure in Years")
    bank_asset_value: float = Field(5000000.0, description="Bank Assets")


# ---------------------------------------------------------
# ENDPOINTS
# ---------------------------------------------------------
@app.get("/", tags=["Health"])
def health_check():
    """Health check endpoint returning system status and available capabilities."""
    return {
        "status": "ONLINE",
        "service": "LoanLens Enterprise Risk & Underwriting Backend",
        "version": "1.0.0",
        "documentation": "/docs",
        "agentic_engine": "LangGraph Orchestrator Active",
        "ml_engine": "Scikit-Learn / SHAP Explainer Loaded"
    }


@app.get("/api/v1/presets", tags=["Demo Presets"])
def list_demo_presets():
    """List available pre-configured demo scenarios for testing."""
    return {
        "presets": [
            {
                "preset_id": "loan_1",
                "name": "Clean Applicant (High CIBIL 778 -> APPROVE)",
                "client_name": "Ananya Sharma",
                "cibil_score": 778,
                "expected_decision": "APPROVE"
            },
            {
                "preset_id": "loan_2",
                "name": "Income Mismatch (CIBIL 417 -> MANUAL REVIEW)",
                "client_name": "Applicant 2",
                "cibil_score": 417,
                "expected_decision": "MANUAL_REVIEW"
            },
            {
                "preset_id": "loan_3",
                "name": "High Income Applicant (CIBIL 506 -> MANUAL REVIEW)",
                "client_name": "Applicant 3",
                "cibil_score": 506,
                "expected_decision": "MANUAL_REVIEW"
            },
            {
                "preset_id": "loan_4",
                "name": "Low CIBIL / Over-leveraged (CIBIL 467 -> REJECT)",
                "client_name": "Rohit Verma",
                "cibil_score": 467,
                "expected_decision": "REJECT"
            }
        ]
    }


@app.post("/api/v1/predict-risk", tags=["ML Risk Scoring"])
def predict_credit_risk(payload: PredictRiskRequest):
    """
    Run 5-feature Machine Learning credit default model with SHAP feature explainability.
    """
    try:
        features = payload.model_dump()
        result = predict_approval(features)
        return {
            "success": True,
            "prediction": result
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"ML Prediction Error: {str(e)}")


@app.post("/api/v1/underwrite", tags=["Agentic Underwriting"])
def run_full_underwriting(request: LoanIntakeRequest):
    """
    Execute end-to-end LangGraph agentic underwriting state machine.
    Processes documents, performs cross-checks, calculates risk, and generates AI summary.
    """
    try:
        folder_path = DOCS_DIR / request.preset_folder if request.preset_folder else DOCS_DIR / "loan_1"
        
        uploaded_files = {}
        if folder_path.exists():
            for p in folder_path.glob("*.pdf"):
                fname = p.name.lower()
                if "payslip" in fname:
                    uploaded_files["payslip"] = str(p)
                elif "bank" in fname:
                    uploaded_files["bank_statement"] = str(p)
                elif "tax" in fname:
                    uploaded_files["tax_return"] = str(p)
                elif "kyc" in fname:
                    uploaded_files["kyc"] = str(p)

        inputs = request.form_inputs.model_dump()

        graph_input = {
            "loan_id": request.loan_id,
            "client_name": request.client_name,
            "uploaded_files": uploaded_files,
            "form_inputs": inputs
        }

        # Invoke compiled LangGraph agentic workflow
        result = loan_graph.invoke(graph_input)

        return {
            "success": True,
            "loan_id": result.get("loan_id"),
            "client_name": result.get("client_name"),
            "risk_score": result.get("risk_score"),
            "risk_level": result.get("risk_level"),
            "human_review_required": result.get("human_review_required"),
            "findings": result.get("findings", []),
            "verification_result": result.get("verification_result"),
            "ml_prediction": result.get("risk_result", {}).get("ml_prediction"),
            "ai_summary": result.get("ai_summary"),
            "summary": result.get("summary")
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Underwriting Workflow Error: {str(e)}")


@app.get("/api/v1/convex-status", tags=["Convex Database"])
def convex_status():
    """Check Convex database backend connectivity and storage mode."""
    return {
        "convex_connected": convex_db.is_connected(),
        "storage_mode": "Convex Reactive Cloud" if convex_db.is_connected() else "Local Memory / File Fallback",
        "url": convex_db.url if convex_db.is_connected() else "Not Configured"
    }


@app.get("/api/v1/loans", tags=["Convex Database"])
def list_loans_from_convex():
    """Fetch all persisted loan applications from Convex database backend."""
    try:
        loans = convex_db.list_all_loans()
        return {
            "success": True,
            "count": len(loans),
            "loans": loans
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Convex Query Error: {str(e)}")


@app.get("/api/v1/loans/{loan_id}", tags=["Convex Database"])
def get_loan_from_convex(loan_id: str):
    """Fetch specific loan details, evaluation output, and audit trail from Convex."""
    try:
        loan = convex_db.get_loan(loan_id)
        evaluation = convex_db.get_evaluation(loan_id)
        audit_trail = convex_db.list_audit_trail(loan_id)
        
        if not loan and not evaluation:
            raise HTTPException(status_code=44, detail=f"Loan {loan_id} not found in Convex database.")
            
        return {
            "success": True,
            "loan": loan,
            "evaluation": evaluation,
            "audit_trail": audit_trail
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Convex Fetch Error: {str(e)}")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

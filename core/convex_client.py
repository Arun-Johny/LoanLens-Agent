import os
import sys
import logging
from typing import Dict, Any, List, Optional
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables (.env.local takes precedence)
BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env.local")
load_dotenv(BASE_DIR / ".env")

logger = logging.getLogger("LoanLens.ConvexClient")

# In-memory fallback store when Convex URL is not configured
_IN_MEMORY_STORE = {
    "loans": {},
    "evaluations": {},
    "documents": [],
    "audit_logs": []
}


class ConvexLoanLensClient:
    def __init__(self, deployment_url: Optional[str] = None):
        self.url = deployment_url or os.getenv("CONVEX_URL", "")
        self.client = None
        
        if self.url and not self.url.startswith("YOUR_"):
            try:
                from convex import ConvexClient
                self.client = ConvexClient(self.url)
                logger.info(f"Connected to Convex Backend at {self.url}")
            except Exception as e:
                logger.warning(f"Failed to initialize ConvexClient ({e}). Using in-memory fallback store.")
                self.client = None
        else:
            logger.info("CONVEX_URL not set or placeholder detected. Operating with local fallback state.")

    def is_connected(self) -> bool:
        return self.client is not None

    # -------------------------------------------------------------
    # LOANS MUTATIONS & QUERIES
    # -------------------------------------------------------------
    def save_loan(
        self,
        loan_id: str,
        client_name: str,
        form_inputs: Dict[str, Any],
        status: str = "PENDING",
        preset_folder: Optional[str] = None
    ) -> Dict[str, Any]:
        """Save or update loan application info."""
        data = {
            "loanId": loan_id,
            "clientName": client_name,
            "status": status,
            "cibilScore": int(form_inputs.get("cibil_score", 750)),
            "loanAmount": float(form_inputs.get("loan_amount", 0.0)),
            "loanTerm": int(form_inputs.get("loan_term", 1)),
            "incomeAnnum": float(form_inputs.get("income_annum", 0.0)),
            "bankAssetValue": float(form_inputs.get("bank_asset_value", 0.0)),
            "presetFolder": preset_folder,
        }

        if self.client:
            try:
                self.client.mutation("loans:createLoan", data)
                self.log_audit(loan_id, "LOAN_APPLICATION_SAVED", "SYSTEM", data)
            except Exception as e:
                logger.error(f"Convex save_loan error: {e}")
        
        # Always update local fallback store
        _IN_MEMORY_STORE["loans"][loan_id] = {**data, "updatedAt": "now"}
        return data

    def get_loan(self, loan_id: str) -> Optional[Dict[str, Any]]:
        """Fetch single loan record."""
        if self.client:
            try:
                res = self.client.query("loans:getLoan", {"loanId": loan_id})
                if res:
                    return res
            except Exception as e:
                logger.error(f"Convex get_loan error: {e}")
        
        return _IN_MEMORY_STORE["loans"].get(loan_id)

    def list_all_loans(self) -> List[Dict[str, Any]]:
        """List all loan applications."""
        if self.client:
            try:
                res = self.client.query("loans:listLoans", {})
                if res:
                    return res
            except Exception as e:
                logger.error(f"Convex list_all_loans error: {e}")
        
        return list(_IN_MEMORY_STORE["loans"].values())

    # -------------------------------------------------------------
    # EVALUATION MUTATIONS & QUERIES
    # -------------------------------------------------------------
    def save_evaluation(
        self,
        loan_id: str,
        risk_result: Dict[str, Any],
        verifications: Dict[str, Any],
        ai_summary: str = "",
        summary: str = ""
    ) -> Dict[str, Any]:
        """Save detailed underwriting evaluation."""
        eval_data = {
            "loanId": loan_id,
            "riskScore": int(risk_result.get("risk_score", 0)),
            "riskLevel": str(risk_result.get("risk_level", "UNKNOWN")),
            "humanReviewRequired": bool(risk_result.get("human_review_required", True)),
            "findings": list(risk_result.get("findings", [])),
            "verifications": verifications,
            "aiSummary": ai_summary,
            "summary": summary,
            "mlProbability": float(risk_result.get("ml_default_probability", 0.0)),
        }

        if self.client:
            try:
                self.client.mutation("evaluations:saveEvaluation", eval_data)
                self.log_audit(loan_id, "UNDERWRITING_EVALUATION_COMPLETED", "RISK_ENGINE", {
                    "risk_score": eval_data["riskScore"],
                    "risk_level": eval_data["riskLevel"],
                })
            except Exception as e:
                logger.error(f"Convex save_evaluation error: {e}")
        
        _IN_MEMORY_STORE["evaluations"][loan_id] = eval_data
        return eval_data

    def get_evaluation(self, loan_id: str) -> Optional[Dict[str, Any]]:
        """Retrieve evaluation result for loan."""
        if self.client:
            try:
                res = self.client.query("evaluations:getEvaluation", {"loanId": loan_id})
                if res:
                    return res
            except Exception as e:
                logger.error(f"Convex get_evaluation error: {e}")
        
        return _IN_MEMORY_STORE["evaluations"].get(loan_id)

    def save_document_claims(self, loan_id: str, doc_type: str, claims: Dict[str, Any]):
        """Save document extraction claims."""
        doc_data = {"loanId": loan_id, "docType": doc_type, "claims": claims}
        if self.client:
            try:
                self.client.mutation("evaluations:saveDocumentRecord", doc_data)
            except Exception as e:
                logger.error(f"Convex save_document_claims error: {e}")
        
        _IN_MEMORY_STORE["documents"].append(doc_data)

    # -------------------------------------------------------------
    # AUDIT TRAIL MUTATIONS & QUERIES
    # -------------------------------------------------------------
    def log_audit(self, loan_id: str, action: str, actor: str, details: Dict[str, Any]):
        """Log compliance and operational audit event."""
        log_entry = {
            "loanId": loan_id,
            "action": action,
            "actor": actor,
            "details": details,
        }
        if self.client:
            try:
                self.client.mutation("audit:logAuditEvent", log_entry)
            except Exception as e:
                logger.error(f"Convex log_audit error: {e}")
        
        _IN_MEMORY_STORE["audit_logs"].append(log_entry)

    def list_audit_trail(self, loan_id: str) -> List[Dict[str, Any]]:
        """Fetch audit log for a specific loan."""
        if self.client:
            try:
                res = self.client.query("audit:getAuditTrail", {"loanId": loan_id})
                if res:
                    return res
            except Exception as e:
                logger.error(f"Convex list_audit_trail error: {e}")
        
        return [log for log in _IN_MEMORY_STORE["audit_logs"] if log.get("loanId") == loan_id]


# Global singleton instance for app-wide import
convex_db = ConvexLoanLensClient()

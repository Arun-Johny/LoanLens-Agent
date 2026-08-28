import re
import json
import os

try:
    import ollama
except ImportError:
    ollama = None


def parse_numeric(value_str):
    """
    Clean currency symbols (₹, $, INR, Rs, commas, extra text) and extract the numeric float value on a line.
    e.g. '₹800,000' -> 800000.0, '₹8,00,000.00' -> 800000.0, 'INR 96,00,000' -> 9600000.0
    """
    if not value_str:
        return None
    # Search for first contiguous numeric sequence containing digits, commas, or decimal point
    match = re.search(r"[\d,.]+", str(value_str))
    if not match:
        return None
    cleaned = match.group(0).replace(",", "")
    if not cleaned:
        return None
    try:
        parts = cleaned.split(".")
        if len(parts) > 2:
            cleaned = parts[0] + "." + "".join(parts[1:])
        val = float(cleaned)
        return val if val >= 0 else None
    except Exception:
        return None


def extract_claims_llm_fallback(text: str, document_type: str) -> dict:
    """
    Uses Ollama local LLM as a fallback if regex extraction misses expected numeric fields.
    """
    if not text or not ollama:
        return {}

    model_name = os.getenv("OLLAMA_MODEL", "qwen2:7b")
    prompt = f"""Extract financial details from this {document_type} document text into valid JSON.
Text:
{text[:2000]}

Return JSON ONLY with keys:
"borrower_name": string or null
"loan_id": string or null
"monthly_income": number or null
"bank_asset_value": number or null
"monthly_salary_credit": number or null
"annual_income": number or null
"education": string or null
"self_employed": string or null
"""
    try:
        response = ollama.chat(
            model=model_name,
            messages=[{"role": "user", "content": prompt}]
        )
        content = response.get("message", {}).get("content", "")
        json_match = re.search(r"\{.*\}", content, re.DOTALL)
        if json_match:
            data = json.loads(json_match.group(0))
            parsed = {}
            if data.get("borrower_name"):
                parsed["borrower_name"] = str(data["borrower_name"]).strip()
            if data.get("monthly_income") is not None:
                parsed["monthly_income"] = parse_numeric(data["monthly_income"])
            if data.get("bank_asset_value") is not None:
                parsed["bank_asset_value"] = parse_numeric(data["bank_asset_value"])
            if data.get("monthly_salary_credit") is not None:
                parsed["monthly_salary_credit"] = parse_numeric(data["monthly_salary_credit"])
            if data.get("annual_income") is not None:
                parsed["annual_income"] = parse_numeric(data["annual_income"])
            if data.get("education"):
                parsed["education"] = str(data["education"]).strip()
            if data.get("self_employed"):
                parsed["self_employed"] = str(data["self_employed"]).strip()
            return parsed
    except Exception:
        pass
    return {}


def extract_claims(text: str, document_type: str) -> dict:
    """
    Extract structured fields from a document text.
    Combines robust single-line regex matching with Ollama LLM fallback parser.
    """
    claims = {}
    if not text:
        return claims

    # -----------------------------
    # 1. Loan ID
    # -----------------------------
    match = re.search(r"(?:Loan\s*ID|Application\s*ID|Ref\s*ID):\s*([A-Za-z0-9_-]+)", text, re.IGNORECASE)
    if match:
        claims["loan_id"] = match.group(1).strip()

    # -----------------------------
    # 2. Borrower / Account Holder Name
    # -----------------------------
    match = re.search(
        r"(?:Borrower|Account\s*Holder|Taxpayer|Applicant|Name|Name\s*of\s*Taxpayer|Customer\s*Name):\s*([^\r\n,]+)",
        text,
        re.IGNORECASE
    )
    if match:
        raw_name = match.group(1).strip()
        raw_name = re.sub(r"\s+(?:Loan|ID|PAN|Aadhaar|Date|Status|AY).*$", "", raw_name, flags=re.IGNORECASE)
        claims["borrower_name"] = raw_name.strip()

    # -----------------------------
    # 3. Payslip
    # -----------------------------
    if document_type == "payslip":
        match = re.search(
            r"(?:Monthly\s*Income|Monthly\s*Salary|Basic\s*Salary|Net\s*Salary|Gross\s*Salary|Gross\s*Pay|Net\s*Pay|Salary|Earnings):\s*([^\r\n]+)",
            text,
            re.IGNORECASE
        )
        if match:
            claims["monthly_income"] = parse_numeric(match.group(1))

    # -----------------------------
    # 4. Bank Statement
    # -----------------------------
    elif document_type == "bank_statement":
        match_bal = re.search(
            r"(?:Bank\s*Asset\s*Balance|Bank\s*Asset\s*Value|Closing\s*Balance|Bank\s*Balance|Ending\s*Balance|Available\s*Balance|Total\s*Balance|Balance):\s*([^\r\n]+)",
            text,
            re.IGNORECASE
        )
        if match_bal:
            claims["bank_asset_value"] = parse_numeric(match_bal.group(1))

        match_sal = re.search(
            r"(?:Monthly\s*Salary\s*Credit|Salary\s*Credit|Monthly\s*Credit|Salary):\s*([^\r\n]+)",
            text,
            re.IGNORECASE
        )
        if match_sal:
            claims["monthly_salary_credit"] = parse_numeric(match_sal.group(1))

    # -----------------------------
    # 5. Tax Return
    # -----------------------------
    elif document_type == "tax_return":
        match = re.search(
            r"(?:Annual\s*Income|Gross\s*Total\s*Income|Total\s*Income|Taxable\s*Income|Gross\s*Income|Annual\s*Salary):\s*([^\r\n]+)",
            text,
            re.IGNORECASE
        )
        if match:
            claims["annual_income"] = parse_numeric(match.group(1))

    # -----------------------------
    # 6. KYC & General Document CIBIL Extraction
    # -----------------------------
    elif document_type == "kyc":
        match_edu = re.search(r"(?:Education|Qualification):\s*([^\r\n]+)", text, re.IGNORECASE)
        if match_edu:
            claims["education"] = match_edu.group(1).strip()

        match_emp = re.search(r"(?:Self\s*Employed|Employment\s*Type|Employment):\s*([^\r\n]+)", text, re.IGNORECASE)
        if match_emp:
            claims["self_employed"] = match_emp.group(1).strip()

    # Extract CIBIL / Credit Score across any document text (e.g. KYC, Credit Report)
    match_cibil = re.search(r"(?:CIBIL\s*Score|Credit\s*Score|CIBIL|CIBIL\s*Rating):\s*(\d{3})", text, re.IGNORECASE)
    if match_cibil:
        try:
            score_val = int(match_cibil.group(1))
            if 300 <= score_val <= 900:
                claims["cibil_score"] = score_val
        except Exception:
            pass

    # -----------------------------
    # 7. LLM Fallback if Primary Numeric Field is Missing
    # -----------------------------
    needs_llm = False
    if document_type == "payslip" and claims.get("monthly_income") is None:
        needs_llm = True
    elif document_type == "bank_statement" and claims.get("bank_asset_value") is None:
        needs_llm = True
    elif document_type == "tax_return" and claims.get("annual_income") is None:
        needs_llm = True
    elif not claims.get("borrower_name"):
        needs_llm = True

    if needs_llm:
        llm_claims = extract_claims_llm_fallback(text, document_type)
        for k, v in llm_claims.items():
            if claims.get(k) is None and v is not None:
                claims[k] = v

    return claims
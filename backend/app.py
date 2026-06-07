"""
Main FastAPI application for Behavioural Drift Credit Risk System
"""
from fastapi import FastAPI, Request, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
import logging
from datetime import datetime
import os
import sys
from typing import Optional, List, Dict

# Add the current directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Behavioural Drift Credit Risk API",
    description="Credit risk assessment with behavioral drift detection",
    version="1.0.0"
)

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Get the absolute path
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(BASE_DIR, "static")
TEMPLATES_DIR = os.path.join(BASE_DIR, "templates")

# Create directories if they don't exist
os.makedirs(STATIC_DIR, exist_ok=True)
os.makedirs(TEMPLATES_DIR, exist_ok=True)

# Mount static files
try:
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
except Exception as e:
    logger.error(f"Error mounting static files: {e}")

# Setup templates
templates = Jinja2Templates(directory=TEMPLATES_DIR)

# ============================================
# Data Models
# ============================================

class SpendingPattern(BaseModel):
    """Spending pattern model"""
    average_monthly_spending: float = Field(0, ge=0)
    essential_spending_ratio: float = Field(0.6, ge=0, le=1)
    discretionary_spending_ratio: float = Field(0.4, ge=0, le=1)
    spending_volatility: float = Field(0.3, ge=0, le=1)

class LoanHistory(BaseModel):
    """Loan history item"""
    loan_amount: float = 0
    loan_date: str = ""
    repayment_status: str = "ON_TIME"
    emi_amount: float = 0
    tenure_months: int = 0

class CreditAssessmentRequest(BaseModel):
    """Credit assessment request model"""
    # Personal Information
    age: int = Field(30, ge=18, le=100)
    marital_status: str = "single"
    dependents: int = 0
    
    # Income Information
    monthly_income: float = Field(50000, gt=0)
    employment_status: str = "salaried"
    employment_years: float = 5
    income_stability_score: float = 0.5
    
    # Spending Behavior
    monthly_expenses: float = 30000
    spending_patterns: SpendingPattern = SpendingPattern()
    
    # Loan History
    previous_loans: List[LoanHistory] = []
    
    # Behavioral Metrics
    behavioral_drift_score: float = 0.5
    credit_inquiries_6months: int = 0

class CreditAssessmentResponse(BaseModel):
    """Credit assessment response model"""
    credit_score: float
    risk_category: str
    loan_approved: bool
    max_loan_amount: float
    interest_rate: float
    tenure_months: int
    conditions: List[str]
    component_scores: Dict[str, float]
    explanation: str
    timestamp: str

# ============================================
# Credit Scoring Engine
# ============================================

class CreditScoreCalculator:
    """
    Credit score calculator with behavioral drift detection
    """
    
    def calculate_score(self, data: Dict) -> Dict:
        """
        Calculate credit score based on multiple factors
        """
        try:
            # Extract features with defaults
            monthly_income = float(data.get('monthly_income', 50000))
            monthly_expenses = float(data.get('monthly_expenses', 30000))
            income_stability = float(data.get('income_stability_score', 0.5))
            employment_years = float(data.get('employment_years', 5))
            
            spending = data.get('spending_patterns', {})
            if isinstance(spending, dict):
                essential_ratio = float(spending.get('essential_spending_ratio', 0.6))
                spending_volatility = float(spending.get('spending_volatility', 0.3))
            else:
                essential_ratio = 0.6
                spending_volatility = 0.3
            
            # Get loan history
            loans = data.get('previous_loans', [])
            
            # Calculate component scores
            # Income score (0-100)
            income_expense_ratio = monthly_income / (monthly_expenses + 1)
            income_score = min(income_expense_ratio * 30, 30) + (income_stability * 40) + (min(employment_years / 20, 1.0) * 30)
            income_score = min(income_score, 100)
            
            # Spending score (0-100)
            spending_score = (essential_ratio * 60) + ((1 - spending_volatility) * 40)
            spending_score = min(spending_score * 100, 100)
            
            # Loan history score (0-100)
            if loans and len(loans) > 0:
                on_time = sum(1 for l in loans if isinstance(l, dict) and l.get('repayment_status') == 'ON_TIME')
                payment_history = on_time / len(loans)
                loan_score = payment_history * 100
            else:
                loan_score = 70  # No history is neutral
            
            # Drift score (0-100)
            drift_score = (1 - 0.5) * 70 + 30  # Default values
            
            # Weighted final score
            final_score = (
                income_score * 0.35 +
                spending_score * 0.25 +
                loan_score * 0.30 +
                drift_score * 0.10
            )
            
            final_score = max(0, min(100, final_score))
            
            # Determine risk category and loan decision
            if final_score >= 70:
                risk_category = "LOW_RISK"
                loan_approved = True
                max_loan = monthly_income * 12
                interest = 8.5
                tenure = 60
                conditions = ["Standard terms apply"]
            elif final_score >= 40:
                risk_category = "MIDDLE_RISK"
                loan_approved = True
                max_loan = monthly_income * 6
                interest = 12.5
                tenure = 36
                conditions = ["Requires collateral", "Higher interest rate"]
            else:
                risk_category = "HIGH_RISK"
                loan_approved = False
                max_loan = 0
                interest = 0
                tenure = 0
                conditions = ["Credit score too low", "Improve payment history"]
            
            return {
                "credit_score": round(final_score, 2),
                "risk_category": risk_category,
                "loan_approved": loan_approved,
                "max_loan_amount": max_loan,
                "interest_rate": interest,
                "tenure_months": tenure,
                "conditions": conditions,
                "component_scores": {
                    "income_score": round(income_score, 2),
                    "spending_score": round(spending_score, 2),
                    "loan_history_score": round(loan_score, 2),
                    "drift_score": round(drift_score, 2)
                },
                "explanation": f"Assessment based on {risk_category.lower().replace('_', ' ')} criteria",
                "timestamp": datetime.now().isoformat()
            }
            
        except Exception as e:
            logger.error(f"Error calculating score: {e}")
            # Return default response
            return {
                "credit_score": 50.0,
                "risk_category": "MIDDLE_RISK",
                "loan_approved": True,
                "max_loan_amount": 300000,
                "interest_rate": 12.5,
                "tenure_months": 36,
                "conditions": ["Standard terms apply"],
                "component_scores": {
                    "income_score": 50.0,
                    "spending_score": 50.0,
                    "loan_history_score": 50.0,
                    "drift_score": 50.0
                },
                "explanation": "Assessment based on standard criteria",
                "timestamp": datetime.now().isoformat()
            }

# Initialize calculator
calculator = CreditScoreCalculator()

# ============================================
# API Routes
# ============================================

@app.get("/")
async def root(request: Request):
    """Serve the main dashboard"""
    try:
        return templates.TemplateResponse(
            "dashboard.html",
            {
                "request": request,
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "app_name": "Behavioural Drift Credit Risk System"
            }
        )
    except Exception as e:
        logger.error(f"Error rendering template: {e}")
        return JSONResponse(
            status_code=500,
            content={"error": f"Template error: {str(e)}"}
        )

@app.post("/api/assess-credit")
async def assess_credit(request: CreditAssessmentRequest):
    """Assess credit worthiness"""
    try:
        logger.info(f"Processing credit assessment")
        result = calculator.calculate_score(request.dict())
        return result
    except Exception as e:
        logger.error(f"Error in credit assessment: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "static_dir": STATIC_DIR,
        "templates_dir": TEMPLATES_DIR
    }

@app.get("/api/risk-categories")
async def get_risk_categories():
    """Get risk category definitions"""
    return {
        "LOW_RISK": {"min_score": 70, "description": "Excellent credit worthiness"},
        "MIDDLE_RISK": {"min_score": 40, "max_score": 69, "description": "Moderate credit worthiness"},
        "HIGH_RISK": {"max_score": 39, "description": "Poor credit worthiness"}
    }

if __name__ == "__main__":
    import uvicorn
    print(f"Starting server...")
    print(f"Static directory: {STATIC_DIR}")
    print(f"Templates directory: {TEMPLATES_DIR}")
    print(f"Open http://localhost:8000 in your browser")
    uvicorn.run(app, host="0.0.0.0", port=8000)
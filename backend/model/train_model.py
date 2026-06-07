"""
Model training script for credit risk prediction
"""
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import joblib
import os
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class CreditRiskModel:
    """
    Machine Learning model for credit risk prediction
    """
    
    def __init__(self):
        self.model = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            random_state=42
        )
        self.feature_columns = [
            'age', 'monthly_income', 'monthly_expenses',
            'employment_years', 'income_stability_score',
            'essential_spending_ratio', 'spending_volatility',
            'payment_history_score', 'total_loans',
            'behavioral_drift_score', 'credit_inquiries'
        ]
    
    def prepare_features(self, df):
        """Prepare features from raw data"""
        features = pd.DataFrame()
        
        # Income features
        features['income_expense_ratio'] = df['monthly_income'] / (df['monthly_expenses'] + 1)
        features['income_stability'] = df['income_stability_score']
        features['employment_stability'] = df['employment_years'] / 20
        
        # Spending features
        features['essential_ratio'] = df['essential_spending_ratio']
        features['spending_stability'] = 1 - df['spending_volatility']
        
        # Loan history features
        features['payment_history'] = df['payment_history_score']
        features['loan_experience'] = (df['total_loans'] > 0).astype(int)
        
        # Behavioral features
        features['behavioral_stability'] = 1 - df['behavioral_drift_score']
        features['inquiry_frequency'] = df['credit_inquiries'] / 10
        
        return features.fillna(0)
    
    def train(self, data_path):
        """Train the model"""
        logger.info(f"Loading data from {data_path}")
        
        # Load data
        df = pd.read_csv(data_path)
        
        # Prepare features and target
        X = self.prepare_features(df)
        y = df['risk_category']  # 0: High, 1: Medium, 2: Low
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Train model
        logger.info("Training model...")
        self.model.fit(X_train, y_train)
        
        # Evaluate
        y_pred = self.model.predict(X_test)
        logger.info("\nClassification Report:")
        logger.info("\n" + classification_report(y_test, y_pred))
        
        # Feature importance
        importance = pd.DataFrame({
            'feature': X.columns,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False)
        logger.info("\nTop 5 Important Features:")
        logger.info(importance.head(5))
        
        return {
            'accuracy': self.model.score(X_test, y_test),
            'feature_importance': importance.to_dict('records')
        }
    
    def save_model(self, path):
        """Save the trained model"""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        joblib.dump(self.model, path)
        logger.info(f"Model saved to {path}")
    
    def load_model(self, path):
        """Load a trained model"""
        self.model = joblib.load(path)
        logger.info(f"Model loaded from {path}")
    
    def predict(self, features):
        """Make predictions"""
        return self.model.predict_proba(features)

def generate_sample_data():
    """Generate sample training data"""
    np.random.seed(42)
    n_samples = 1000
    
    data = {
        'age': np.random.randint(18, 70, n_samples),
        'monthly_income': np.random.randint(20000, 200000, n_samples),
        'monthly_expenses': np.random.randint(10000, 150000, n_samples),
        'employment_years': np.random.uniform(0, 30, n_samples),
        'income_stability_score': np.random.uniform(0.2, 1.0, n_samples),
        'essential_spending_ratio': np.random.uniform(0.3, 0.9, n_samples),
        'spending_volatility': np.random.uniform(0.1, 0.8, n_samples),
        'payment_history_score': np.random.uniform(0.5, 1.0, n_samples),
        'total_loans': np.random.randint(0, 10, n_samples),
        'behavioral_drift_score': np.random.uniform(0.1, 0.9, n_samples),
        'credit_inquiries': np.random.randint(0, 15, n_samples),
    }
    
    # Generate target (risk category)
    scores = (
        data['income_stability_score'] * 0.3 +
        data['payment_history_score'] * 0.3 +
        (1 - data['spending_volatility']) * 0.2 +
        (1 - data['behavioral_drift_score']) * 0.2
    )
    
    data['risk_category'] = pd.cut(
        scores,
        bins=[0, 0.4, 0.7, 1.0],
        labels=[0, 1, 2]  # 0: High Risk, 1: Medium Risk, 2: Low Risk
    )
    
    return pd.DataFrame(data)

if __name__ == "__main__":
    # Generate sample data
    logger.info("Generating sample training data...")
    df = generate_sample_data()
    
    # Save sample data
    data_path = os.path.join("data", "borrower_dataset.csv")
    os.makedirs("data", exist_ok=True)
    df.to_csv(data_path, index=False)
    logger.info(f"Sample data saved to {data_path}")
    
    # Train model
    model = CreditRiskModel()
    results = model.train(data_path)
    
    # Save model
    model_path = os.path.join("backend", "model", "credit_model.pkl")
    model.save_model(model_path)
    
    logger.info(f"Training completed with accuracy: {results['accuracy']:.2f}")
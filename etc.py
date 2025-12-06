"""
Modeler.py
Implements logistic regression from scratch using gradient descent.
Integrates with: DataProcessor, DescriptiveAnalyzer
"""

import numpy as npy  # Use different alias to avoid conflicts
import pandas as pd
from typing import Dict, Optional


class Modeler:
    """
    Logistic regression model implemented from scratch using gradient descent.
    
    Responsibilities:
    - Prepare features and target for modeling
    - Fit logistic regression using gradient descent
    - Make predictions
    - Evaluate model performance
    """
    
    def __init__(self, data: pd.DataFrame, target: str):
        """
        Initialize the Modeler.
        
        Parameters
        ----------
        data : pd.DataFrame
            Analytical dataset with features and target
        target : str
            Name of the binary target variable
        """
        self.data = data.copy()
        self.target = target
        self.X = None
        self.y = None
        self.weights = None
        self.loss_history = []
        self.feature_names = None
    
    @classmethod
    def from_clean_dataframe(cls, data: pd.DataFrame, target: str):
        """
        Factory method that validates data before creating Modeler.
        
        Parameters
        ----------
        data : pd.DataFrame
            DataFrame containing features and binary target
        target : str
            Name of binary target column
            
        Returns
        -------
        Modeler
            Initialized Modeler instance
        """
        if target not in data.columns:
            raise ValueError(f"Target column '{target}' not found in DataFrame.")
        
        if data[target].nunique() != 2:
            raise ValueError("Target must be binary for logistic regression.")
        
        return cls(data, target)
    
    def prepare(self, feature_cols: list = None) -> None:
        """
        Prepare feature matrix X and target vector y.
        
        Parameters
        ----------
        feature_cols : list, optional
            List of column names to use as features. If None, uses defaults.
        """
        print("\nPreparing data for modeling...")
        
        # Extract target
        self.y = self.data[self.target].astype(int).values
        
        if feature_cols is None:
            # Default: use menopausal status and age
            X_df = pd.DataFrame()
            
            # One-hot encode menopausal status (drop first to avoid multicollinearity)
            menopause_dummies = pd.get_dummies(
                self.data['MENOPAUSE_STAGE'],
                prefix='Menopause',
                drop_first=True
            )
            X_df = pd.concat([X_df, menopause_dummies], axis=1)
            
            # Add age (standardized)
            age_mean = self.data['RIDAGEYR'].mean()
            age_std = self.data['RIDAGEYR'].std()
            X_df['Age_std'] = (self.data['RIDAGEYR'] - age_mean) / age_std
            
        else:
            X_df = self.data[feature_cols].copy()
            # Standardize numeric columns
            numeric_cols = X_df.select_dtypes(include=['int64', 'float64']).columns
            for col in numeric_cols:
                col_mean = X_df[col].mean()
                col_std = X_df[col].std()
                X_df[col] = (X_df[col] - col_mean) / col_std
        
        self.feature_names = X_df.columns.tolist()
        self.X = X_df.values
        
        # Add intercept term
        bias = npy.ones((self.X.shape[0], 1))
        self.X = npy.hstack([bias, self.X])
        
        print(f"✓ X shape: {self.X.shape}, y shape: {self.y.shape}")
        print(f"  Features: {['Intercept'] + self.feature_names}")
    
    def sigmoid(self, z):
        """
        Compute logistic sigmoid function.
        
        Parameters
        ----------
        z : numpy.ndarray
            Linear combination of features and weights
            
        Returns
        -------
        numpy.ndarray
            Sigmoid transformed values between 0 and 1
        """
        # Clip to prevent overflow
        z_clipped = npy.clip(z, -500, 500)
        return 1.0 / (1.0 + npy.exp(-z_clipped))
    
    def predict_proba(self, X=None):
        """
        Predict probability of class 1.
        
        Parameters
        ----------
        X : numpy.ndarray, optional
            Feature matrix. If None, uses self.X
            
        Returns
        -------
        numpy.ndarray
            Predicted probabilities
        """
        if X is None:
            X = self.X
        return self.sigmoid(npy.dot(X, self.weights))
    
    def compute_loss(self):
        """
        Compute binary cross-entropy loss.
        
        Returns
        -------
        float
            Loss value
        """
        y_hat = self.predict_proba()
        eps = 1e-9
        return -npy.mean(
            self.y * npy.log(y_hat + eps) +
            (1 - self.y) * npy.log(1 - y_hat + eps)
        )
    
    def fit(self, lr: float = 0.01, epochs: int = 2000) -> None:
        """
        Fit logistic regression model using gradient descent.
        
        Parameters
        ----------
        lr : float
            Learning rate
        epochs : int
            Number of training iterations
        """
        print(f"\nFitting logistic regression (lr={lr}, epochs={epochs})...")
        
        n_features = self.X.shape[1]
        self.weights = npy.zeros(n_features)
        
        # Gradient descent
        for epoch in range(epochs):
            y_hat = self.predict_proba()
            gradient = npy.dot(self.X.T, (y_hat - self.y)) / len(self.y)
            self.weights -= lr * gradient
            
            loss = self.compute_loss()
            self.loss_history.append(loss)
            
            if epoch % 200 == 0:
                print(f"  Epoch {epoch:4d} | Loss = {loss:.4f}")
        
        print("✓ Training complete")
        
        # Print final coefficients
        print("\nModel Coefficients:")
        coef_names = ['Intercept'] + self.feature_names
        for name, coef in zip(coef_names, self.weights):
            print(f"  {name:30s}: {coef:8.4f}")
    
    def predict(self, X=None):
        """
        Predict class labels (0 or 1).
        
        Parameters
        ----------
        X : numpy.ndarray, optional
            Feature matrix. If None, uses self.X
            
        Returns
        -------
        numpy.ndarray
            Predicted class labels
        """
        return (self.predict_proba(X) >= 0.5).astype(int)
    
    def accuracy(self):
        """
        Calculate classification accuracy.
        
        Returns
        -------
        float
            Accuracy score
        """
        preds = self.predict()
        return npy.mean(preds == self.y)
    
    def confusion_matrix(self):
        """
        Return 2×2 confusion matrix.
        
        Returns
        -------
        numpy.ndarray
            Confusion matrix [[TN, FP], [FN, TP]]
        """
        preds = self.predict()
        tp = npy.sum((preds == 1) & (self.y == 1))
        tn = npy.sum((preds == 0) & (self.y == 0))
        fp = npy.sum((preds == 1) & (self.y == 0))
        fn = npy.sum((preds == 0) & (self.y == 1))
        return npy.array([[tn, fp], [fn, tp]])
    
    def evaluate(self) -> Dict:
        """
        Calculate comprehensive evaluation metrics.
        
        Returns
        -------
        dict
            Dictionary containing accuracy, precision, recall, f1_score, and confusion_matrix
        """
        cm = self.confusion_matrix()
        tn, fp, fn, tp = cm[0,0], cm[0,1], cm[1,0], cm[1,1]
        
        accuracy = (tp + tn) / (tp + tn + fp + fn)
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        
        return {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'confusion_matrix': cm
        }
    
    def print_evaluation(self) -> None:
        """Print formatted evaluation results."""
        print("\n" + "="*70)
        print("MODEL EVALUATION")
        print("="*70)
        
        metrics = self.evaluate()
        
        print(f"\nAccuracy:  {metrics['accuracy']:.4f}")
        print(f"Precision: {metrics['precision']:.4f}")
        print(f"Recall:    {metrics['recall']:.4f}")
        print(f"F1 Score:  {metrics['f1_score']:.4f}")
        
        print("\nConfusion Matrix:")
        print("                Predicted")
        print("                Neg    Pos")
        print(f"Actual  Neg   {metrics['confusion_matrix'][0,0]:5d}  {metrics['confusion_matrix'][0,1]:5d}")
        print(f"        Pos   {metrics['confusion_matrix'][1,0]:5d}  {metrics['confusion_matrix'][1,1]:5d}")
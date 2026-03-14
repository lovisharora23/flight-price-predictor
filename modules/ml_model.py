import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
import joblib
import os

def train_model(df):
    """
    Trains a Random Forest Regressor on the flight data.
    """
    X = df.drop("Price", axis=1)
    y = df["Price"]
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    reg_rf = RandomForestRegressor()
    reg_rf.fit(X_train, y_train)
    
    # Save the model
    if not os.path.exists('models'):
        os.makedirs('models')
    joblib.dump(reg_rf, 'models/flight_model.pkl')
    
    return reg_rf, X_train, X_test, y_train, y_test

def get_feature_importance(model, features):
    """
    Returns a dataframe of feature importances.
    """
    importances = model.feature_importances_
    feature_importance_df = pd.DataFrame({
        'Feature': features,
        'Importance': importances
    }).sort_values(by='Importance', ascending=False)
    
    return feature_importance_df

def predict_price(input_data):
    """
    Predicts flight price based on input data.
    """
    model = joblib.load('models/flight_model.pkl')
    prediction = model.predict(input_data)
    return prediction[0]

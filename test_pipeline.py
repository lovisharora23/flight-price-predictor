import pandas as pd
import numpy as np
import os
from modules.data_loader import clean_data, get_encoded_data
from modules.ml_model import train_model

def create_dummy_csv():
    """
    Creates a more realistic dummy flight_price.csv for testing.
    """
    airlines = ['IndiGo', 'Air India', 'Jet Airways', 'SpiceJet', 'Multiple carriers', 'GoAir', 'Vistara', 'Air Asia']
    sources = ['Banglore', 'Kolkata', 'Delhi', 'Chennai', 'Mumbai']
    destinations = ['New Delhi', 'Banglore', 'Cochin', 'Kolkata', 'Hyderabad']
    
    data = []
    for i in range(500):
        airline = np.random.choice(airlines)
        source = np.random.choice(sources)
        dest = np.random.choice(destinations)
        if source == dest: continue
        
        stops = np.random.choice(['non-stop', '1 stop', '2 stops', '3 stops'])
        stop_val = {'non-stop': 0, '1 stop': 1, '2 stops': 2, '3 stops': 3}[stops]
        
        # Base price depends on airline and stops
        base_price = np.random.randint(3000, 5000)
        airline_modifier = {'Jet Airways': 2.0, 'Air India': 1.5, 'Vistara': 1.6}.get(airline, 1.0)
        stop_modifier = 1.0 + (stop_val * 0.4) # Each stop adds 40% to price
        
        price = int(base_price * airline_modifier * stop_modifier + np.random.randint(-500, 500))
        
        duration_h = 2 + (stop_val * 3) + np.random.randint(0, 5)
        duration_m = np.random.randint(0, 59)
        
        data.append({
            'Airline': airline,
            'Date_of_Journey': f"{np.random.randint(1,28)}/{np.random.randint(3,7)}/2019",
            'Source': source,
            'Destination': dest,
            'Route': 'Check logic',
            'Dep_Time': f"{np.random.randint(0,23):02d}:{np.random.randint(0,59):02d}",
            'Arrival_Time': f"{np.random.randint(0,23):02d}:{np.random.randint(0,59):02d}",
            'Duration': f"{duration_h}h {duration_m}m",
            'Total_Stops': stops,
            'Additional_Info': 'No info',
            'Price': price
        })
    
    df = pd.DataFrame(data)
    
    if not os.path.exists('data'):
        os.makedirs('data')
    df.to_csv('data/flight_price.csv', index=False)
    print("Improved dummy dataset created with 500 rows.")
    return df

def test_pipeline():
    """
    Tests the full ML pipeline.
    """
    df = create_dummy_csv()
    cleaned_df = clean_data(df)
    encoded_df = get_encoded_data(cleaned_df)
    
    print("Training model...")
    reg_rf, X_train, X_test, y_train, y_test = train_model(encoded_df)
    
    print("Model trained and saved to models/flight_model.pkl")
    print(f"Test Score: {reg_rf.score(X_test, y_test)}")

if __name__ == "__main__":
    test_pipeline()

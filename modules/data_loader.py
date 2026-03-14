import pandas as pd
import numpy as np

def load_data(file_path):
    """
    Loads the flight price dataset.
    """
    try:
        df = pd.read_csv(file_path)
        return df
    except Exception as e:
        print(f"Error loading data: {e}")
        return None

def clean_data(df):
    """
    Cleans and preprocesses the flight price dataset.
    """
    # Drop rows with missing values
    df.dropna(inplace=True)
    
    # Feature Engineering: Date of Journey
    df['Journey_day'] = pd.to_datetime(df['Date_of_Journey'], format="%d/%m/%Y").dt.day
    df['Journey_month'] = pd.to_datetime(df['Date_of_Journey'], format="%d/%m/%Y").dt.month
    df.drop(["Date_of_Journey"], axis=1, inplace=True)

    # Feature Engineering: Departure Time
    df["Dep_hour"] = pd.to_datetime(df["Dep_Time"]).dt.hour
    df["Dep_min"] = pd.to_datetime(df["Dep_Time"]).dt.minute
    df.drop(["Dep_Time"], axis=1, inplace=True)

    # Feature Engineering: Arrival Time
    df["Arrival_hour"] = pd.to_datetime(df["Arrival_Time"]).dt.hour
    df["Arrival_min"] = pd.to_datetime(df["Arrival_Time"]).dt.minute
    df.drop(["Arrival_Time"], axis=1, inplace=True)

    # Feature Engineering: Duration
    # Extracting hours and minutes from Duration
    duration = list(df["Duration"])
    for i in range(len(duration)):
        if len(duration[i].split()) != 2:    # Check if duration contains only hour or mins
            if "h" in duration[i]:
                duration[i] = duration[i].strip() + " 0m"   # Adds 0 minute
            else:
                duration[i] = "0h " + duration[i].strip()   # Adds 0 hour

    duration_hours = []
    duration_mins = []
    for i in range(len(duration)):
        duration_hours.append(int(duration[i].split(sep = "h")[0]))    # Extract hours from duration
        duration_mins.append(int(duration[i].split(sep = "m")[0].split()[-1]))   # Extracts only minutes from duration

    df["Duration_hours"] = duration_hours
    df["Duration_mins"] = duration_mins
    df.drop(["Duration"], axis=1, inplace=True)
    
    # Handle Total_Stops
    df.replace({"non-stop": 0, "1 stop": 1, "2 stops": 2, "3 stops": 3, "4 stops": 4}, inplace=True)
    
    # Drop Route and Additional_Info as they don't contribute much or are redundant
    df.drop(["Route", "Additional_Info"], axis=1, inplace=True)
    
    return df

def get_encoded_data(df):
    """
    Performs One-Hot Encoding for categorical variables.
    """
    # Nominal Categorical data -> OneHotEncoding
    Airline = df[["Airline"]]
    Airline = pd.get_dummies(Airline, drop_first=True)

    Source = df[["Source"]]
    Source = pd.get_dummies(Source, drop_first=True)

    Destination = df[["Destination"]]
    Destination = pd.get_dummies(Destination, drop_first=True)

    # Concatenate dataframe --> train_data + Airline + Source + Destination
    data_train = pd.concat([df, Airline, Source, Destination], axis=1)
    data_train.drop(["Airline", "Source", "Destination"], axis=1, inplace=True)
    
    return data_train

import streamlit as st
import pandas as pd
import joblib
import datetime
from modules.data_loader import load_data, clean_data, get_encoded_data
from modules.ml_model import predict_price
from modules.visualizations import (
    plot_price_by_airline, 
    plot_price_trend_by_month, 
    plot_route_heatmap, 
    plot_cheapest_day
)
from modules.groq_handler import get_travel_tips

# Page Configuration
st.set_page_config(page_title="Flight Price Predictor", page_icon="✈️", layout="wide")

# Custom CSS for Dark Modern Theme
st.markdown("""
<style>
    [data-testid="stAppViewContainer"] {
        background: linear-gradient(135deg, #0f0c29, #302b63, #24243e);
        color: white;
    }
    [data-testid="stSidebar"] {
        background-color: rgba(255, 255, 255, 0.05);
        backdrop-filter: blur(10px);
    }
    .stButton>button {
        background: linear-gradient(to right, #00c6ff, #0072ff);
        color: white;
        border: none;
        padding: 10px 24px;
        border-radius: 8px;
        font-weight: bold;
        transition: 0.3s;
    }
    .stButton>button:hover {
        transform: scale(1.05);
        box-shadow: 0 4px 15px rgba(0, 198, 255, 0.4);
    }
    h1, h2, h3 {
        color: #00d2ff;
        font-family: 'Outfit', sans-serif;
    }
    .prediction-box {
        background: rgba(255, 255, 255, 0.1);
        padding: 20px;
        border-radius: 15px;
        border-left: 5px solid #00d2ff;
        margin: 20px 0;
    }
    .advisor-box {
        background: rgba(0, 0, 0, 0.3);
        padding: 25px;
        border-radius: 12px;
        border: 1px solid rgba(0, 210, 255, 0.3);
        color: #ffffff !important;
        font-size: 1.1rem;
        line-height: 1.6;
        margin-top: 20px;
    }
    .advisor-box p, .advisor-box li {
        color: #ffffff !important;
    }
</style>
""", unsafe_allow_html=True)

# Helper to load and process data (cached)
@st.cache_data
def get_processed_data():
    raw_df = load_data("data/flight_price.csv")
    if raw_df is not None:
        cleaned_df = clean_data(raw_df.copy())
        encoded_df = get_encoded_data(cleaned_df.copy())
        return raw_df, cleaned_df, encoded_df
    return None, None, None

def main():
    st.sidebar.title("✈️ SkyPredict")
    page = st.sidebar.radio("Navigate", ["💰 Price Predictor", "📊 Dashboard", "🤖 AI Travel Advisor"])

    raw_df, cleaned_df, encoded_df = get_processed_data()

    if raw_df is None:
        st.warning("Please place `flight_price.csv` in the `data/` folder to enable the full functionality.")
        st.info("I'll show you the UI structure in the meantime.")
        return

    if page == "💰 Price Predictor":
        st.title("💰 Flight Price Predictor")
        st.write("Enter your travel details to get an estimated flight price.")

        col1, col2 = st.columns(2)

        with col1:
            airline = st.selectbox("Airline", raw_df['Airline'].unique())
            source = st.selectbox("Source City", raw_df['Source'].unique())
            destination = st.selectbox("Destination City", raw_df['Destination'].unique())
        
        with col2:
            dep_date = st.date_input("Departure Date", datetime.date.today())
            dep_time = st.time_input("Departure Time", datetime.time(10, 0))
            total_stops = st.select_slider("Total Stops", options=[0, 1, 2, 3, 4])
            
        if st.button("Predict Price"):
            try:
                # Load model
                model = joblib.load('models/flight_model.pkl')
                
                # Reconstruct input features
                input_df = pd.DataFrame(columns=encoded_df.drop('Price', axis=1).columns)
                input_df.loc[0] = 0
                
                # Fill in basic features
                input_df['Total_Stops'] = total_stops
                input_df['Journey_day'] = dep_date.day
                input_df['Journey_month'] = dep_date.month
                
                # Fill in time features
                input_df['Dep_hour'] = dep_time.hour
                input_df['Dep_min'] = dep_time.minute
                
                # Estimated duration logic for dummy purposes
                # 2 hours base + 3 hours per stop
                est_duration_h = 2 + (total_stops * 3)
                input_df['Duration_hours'] = est_duration_h
                input_df['Duration_mins'] = 30
                
                # Estimated arrival (Dep + Duration)
                arrival_hour = (dep_time.hour + est_duration_h) % 24
                input_df['Arrival_hour'] = arrival_hour
                input_df['Arrival_min'] = (dep_time.minute + 30) % 60
                
                # Set OHE columns
                if f"Airline_{airline}" in input_df.columns:
                    input_df[f"Airline_{airline}"] = 1
                if f"Source_{source}" in input_df.columns:
                    input_df[f"Source_{source}"] = 1
                if f"Destination_{destination}" in input_df.columns:
                    input_df[f"Destination_{destination}"] = 1
                
                # Ensure all columns exist (in case OHE dropped some)
                # Fill missing columns with 0
                for col in model.feature_names_in_:
                    if col not in input_df.columns:
                        input_df[col] = 0
                
                # Reorder columns to match training
                input_df = input_df[model.feature_names_in_]
                
                prediction = model.predict(input_df)[0]
                
                st.markdown(f"""
                <div class="prediction-box">
                    <h3>Estimated Price</h3>
                    <h1 style="color: #00ff88;">₹ {prediction:,.2f}</h1>
                    <p style="color: #ccc;"><i>Based on {airline} with {total_stops} stop(s)</i></p>
                </div>
                """, unsafe_allow_html=True)
                
            except FileNotFoundError:
                st.error("Model not found. Please run the training script or ensure `flight_model.pkl` exists.")
            except Exception as e:
                st.error(f"Prediction Error: {e}")

    elif page == "📊 Dashboard":
        st.title("📊 Flight Market Insights")
        
        col1, col2 = st.columns(2)
        with col1:
            st.plotly_chart(plot_price_by_airline(raw_df), use_container_width=True)
        with col2:
            st.plotly_chart(plot_price_trend_by_month(cleaned_df), use_container_width=True)
            
        col3, col4 = st.columns(2)
        with col3:
            st.plotly_chart(plot_route_heatmap(raw_df), use_container_width=True)
        with col4:
            st.plotly_chart(plot_cheapest_day(cleaned_df), use_container_width=True)

    elif page == "🤖 AI Travel Advisor":
        st.title("🤖 AI Travel Advisor")
        st.write("Get personalized booking advice powered by Groq Llama 3.")

        col1, col2, col3 = st.columns(3)
        with col1:
            src = st.text_input("From", "Delhi")
        with col2:
            dst = st.text_input("To", "Mumbai")
        with col3:
            mth = st.selectbox("Travel Month", ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"])

        if st.button("Get Travel Tips"):
            with st.spinner("Consulting our AI advisor..."):
                advice = get_travel_tips(src, dst, mth)
                st.markdown("### 💡 Recommended Strategy")
                st.markdown(f"""
                <div class="advisor-box">
                    {advice}
                </div>
                """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()

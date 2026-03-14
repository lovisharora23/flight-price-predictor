# ✈️ SkyPredict: Flight Price Predictor

SkyPredict is a comprehensive, modern flight price prediction application built with Python. It leverages Machine Learning to predict flight fares and uses AI (Groq Llama 3) to provide personalized travel booking advice. The app features a stunning dark-themed UI built with Streamlit and interactive visualizations using Plotly.

## 🌟 Features

*   **💰 Price Predictor**: Get real-time flight price estimates based on airline, route, date, time, and number of stops.
*   **📊 Market Insights Dashboard**: 
    *   **Price by Airline**: Compare average fares across different carriers.
    *   **Monthly Trends**: Identify the cheapest months to fly.
    *   **Route Heatmap**: Visualize price distribution between major cities.
    *   **Booking Strategy**: See which days of the month offer the best deals.
*   **🤖 AI Travel Advisor**: Powered by Groq Llama 3.1, get smart, personalized advice on the best time to book and money-saving tips for your specific route.
*   **🌑 Modern Dark UI**: A premium, glassmorphism-inspired interface for a superior user experience.

## 🛠️ Technology Stack

*   **Frontend**: Streamlit (with custom CSS)
*   **Machine Learning**: Scikit-learn (Random Forest Regressor)
*   **Data Handling**: Pandas, NumPy
*   **Visualizations**: Plotly
*   **AI Integration**: Groq SDK (Llama 3.1)
*   **Environment**: Python-dotenv

## 🚀 Installation & Setup

### 1. Clone the Repository
```bash
git clone https://github.com/yourusername/flight-price-predictor.git
cd flight-price-predictor
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Configure API Key
Create a `.env` file in the root directory and add your Groq API key:
```text
GROQ_API_KEY=your_groq_api_key_here
```

### 4. Run the Application
```bash
streamlit run app.py
```

## 📂 Project Structure

```text
flight-price-predictor/
├── app.py                     # Main Streamlit application
├── requirements.txt            # Dependency list
├── .env                       # API Key configuration
├── data/
│   └── flight_price.csv       # Training data
├── models/
│   └── flight_model.pkl       # Trained ML model
├── modules/
│   ├── data_loader.py         # Data preprocessing & feature engineering
│   ├── ml_model.py            # Training & prediction logic
│   ├── visualizations.py      # Plotly chart generation
│   └── groq_handler.py        # Groq AI integration
└── test_pipeline.py           # Verification & data generation script
```

## 📊 Sample Visuals

### Market Dashboard
![Dashboard](/Users/lovisharora394/.gemini/antigravity/brain/2bdda747-e9b6-46a7-a197-6a10236df465/flight_price_dashboard_1773416972759.png)

### AI Travel Advisor
![Model Advice](/Users/lovisharora394/.gemini/antigravity/brain/2bdda747-e9b6-46a7-a197-6a10236df465/ai_travel_insights_readability_1773418759087.png)

---
Developed by [Lovish Arora]

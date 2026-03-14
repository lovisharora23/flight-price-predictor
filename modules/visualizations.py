import plotly.express as px
import plotly.graph_objects as go
import pandas as pd

def plot_price_by_airline(df):
    """
    Bar chart: Average Price by Airline
    """
    avg_price = df.groupby('Airline')['Price'].mean().reset_index().sort_values(by='Price', ascending=False)
    fig = px.bar(avg_price, x='Airline', y='Price', 
                 title='Average Flight Price by Airline',
                 color='Price',
                 template='plotly_dark')
    return fig

def plot_price_trend_by_month(df):
    """
    Line chart: Price Trend by Month
    """
    # Assuming Journey_month is already extracted
    df_sorted = df.sort_values(by='Journey_month')
    monthly_avg = df_sorted.groupby('Journey_month')['Price'].mean().reset_index()
    fig = px.line(monthly_avg, x='Journey_month', y='Price',
                  title='Price Trend by Month of Journey',
                  markers=True,
                  template='plotly_dark')
    return fig

def plot_route_heatmap(df):
    """
    Heatmap: Price by Source and Destination
    """
    pivot_df = df.pivot_table(index='Source', columns='Destination', values='Price', aggfunc='mean')
    fig = px.imshow(pivot_df, 
                    title='Average Price Heatmap (Source vs Destination)',
                    labels=dict(x="Destination", y="Source", color="Price"),
                    template='plotly_dark')
    return fig

def plot_cheapest_day(df):
    """
    Bar chart: Cheapest Day to Book
    """
    day_avg = df.groupby('Journey_day')['Price'].mean().reset_index()
    fig = px.bar(day_avg, x='Journey_day', y='Price',
                 title='Average Price by Day of the Month',
                 color='Price',
                 template='plotly_dark')
    return fig

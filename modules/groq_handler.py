import os
from groq import Groq
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

def get_travel_tips(source, destination, month):
    """
    Fetches personalized travel tips from Groq AI.
    """
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        return "API Key not found. Please set GROQ_API_KEY in your .env file."

    client = Groq(api_key=api_key)
    
    prompt = f"""
    You are a professional travel advisor. Provide smart travel tips for a flight from {source} to {destination} in the month of {month}.
    Include:
    1. The best time to book for this route.
    2. Which airlines are generally cheaper or better.
    3. General money-saving advice for this specific journey.
    4. Any seasonal events or travel considerations for {month}.
    Keep the advice concise, professional, and helpful.
    """

    try:
        chat_completion = client.chat.completions.create(
            messages=[
                {
                    "role": "system",
                    "content": "You are a helpful and expert travel advisor."
                },
                {
                    "role": "user",
                    "content": prompt,
                }
            ],
            model="llama-3.1-8b-instant",
        )
        return chat_completion.choices[0].message.content
    except Exception as e:
        return f"Error fetching advice from Groq: {e}"

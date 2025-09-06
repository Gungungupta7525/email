import streamlit as st
import pandas as pd
import re
import os
from dotenv import load_dotenv
from openai import OpenAI

# Load environment variables
load_dotenv()
api_key = os.getenv("OPENAI_API_KEY")
client = OpenAI(api_key=api_key)

# Load CSV file instead of real emails
EMAIL_CSV = "emails.csv"

# -----------------------------
# Helper functions
# -----------------------------

def extract_info(body):
    phone = re.findall(r'\+?\d{10,15}', body)
    email_addr = re.findall(r'[\w\.-]+@[\w\.-]+', body)
    return {
        "Phone": phone[0] if phone else "",
        "Email": email_addr[0] if email_addr else ""
    }

def analyze_sentiment(body):
    response = client.chat.completions.create(
        model="gpt-3.5-turbo",
        messages=[
            {"role": "system", "content": "Classify the sentiment of this email as Positive, Negative, or Neutral."},
            {"role": "user", "content": body}
        ],
        max_tokens=10
    )
    return response.choices[0].message.content.strip()

def generate_reply(body, sentiment):
    response = client.chat.completions.create(
        model="gpt-3.5-turbo",
        messages=[
            {"role": "system", "content": "You are a professional support agent. Write polite, professional, and context-aware replies."},
            {"role": "user", "content": f"Email: {body}\nSentiment: {sentiment}"}
        ],
        max_tokens=150
    )
    return response.choices[0].message.content.strip()

# -----------------------------
# Streamlit UI
# -----------------------------

st.title("AI-Powered Email Assistant")

st.write("Loading emails from CSV...")
df_emails = pd.read_csv(EMAIL_CSV)

if df_emails.empty:
    st.write("No emails found.")
else:
    df_list = []
    for _, row in df_emails.iterrows():
        info = extract_info(row["body"])
        sentiment = analyze_sentiment(row["body"])
        reply = generate_reply(row["body"], sentiment)
        df_list.append({
            "Sender": row["sender"],
            "Subject": row["subject"],
            "Body": row["body"],
            "Phone": info["Phone"],
            "Email": info["Email"],
            "Sentiment": sentiment,
            "AI Reply": reply,
            "Date": row["sent_date"]
        })

    df = pd.DataFrame(df_list)

    st.subheader("Emails & AI Responses")
    st.dataframe(df[["Sender","Subject","Body","Phone","Email","Sentiment","AI Reply","Date"]])

    st.subheader("Analytics")
    st.write("Sentiment breakdown:")
    st.bar_chart(df["Sentiment"].value_counts())

    st.write("Total Emails:", len(df))

from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
import streamlit as st
load_dotenv()  # Load environment variables from .env file

model = ChatGoogleGenerativeAI(model="gemini-2.5-flash")

st.header("Research Tool")
user_input = st.text_input("Enter your query here:")

if st.button("Submit"):
    if user_input:
        response = model.invoke(user_input)
        st.subheader("Response:")
        st.write(response.content)
    else:
        st.warning("Please enter a query before submitting.")

from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
import streamlit as st
load_dotenv()  # Load environment variables from .env file

model = ChatGoogleGenerativeAI(model="gemini-2.5-flash")
st.header("Research Tool")

paperinput = st.selectbox("Select paper:",["Attention is all you need","BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding","GPT-3: Language Models are Few-Shot Learners"])
styleinput = st.selectbox("Select style:",["Summary","Beginner_friendly","Key Points","Critique", "Code Implementation"])
lengthinput = st.selectbox("Select length:",["Short","Medium","Long", "5 lines", "10 lines", "20 lines"])

template = PromptTemplate(
    template=
    """
    Please summarize the research paper titled "{paper_input}" with the following specifications:
    Explanation Style: {style_input}  
    Explanation Length: {length_input}  
    1. Mathematical Details:  
        - Include relevant mathematical equations if present in the paper.  
        - Explain the mathematical concepts using simple, intuitive code snippets where applicable.  
    2. Analogies:  
        - Use relatable analogies to simplify complex ideas.  
        If certain information is not available in the paper, respond with: "Insufficient information available" instead of guessing.  
        Ensure the summary is clear, accurate, and aligned with the provided style and length.

    """,
    input_variables=["paper_input", "style_input", "length_input"],
)

prompt = template.invoke({"paper_input": paperinput, "style_input": styleinput, "length_input": lengthinput})
if st.button("Submit"):
    if paperinput and styleinput and lengthinput:
        # prompt = template.format(paper_input=paperinput, style_input=styleinput, length_input=lengthinput)
        response = model.invoke(prompt)
        st.subheader("Response:")
        st.write(response.content)
    else:
        st.warning("Please select all options before submitting.")
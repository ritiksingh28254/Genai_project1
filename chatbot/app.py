from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

import streamlit as st
import os
from dotenv import load_dotenv


# Load environment variables
load_dotenv()

# LangSmith Tracking
os.environ["LANGCHAIN_TRACING_V2"] = "true"

if os.getenv("LANGCHAIN_API_KEY"):
    os.environ["LANGCHAIN_API_KEY"] = os.getenv("LANGCHAIN_API_KEY") 


# Validate Gemini API key
google_api_key = os.getenv("GOOGLE_API_KEY")

if not google_api_key:
    st.error("GOOGLE_API_KEY not found in .env")
    st.stop()


# Prompt Template
prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are a helpful assistant. Please respond to user queries."
    ),
    (
        "user",
        "Question: {question}"
    )
])


# Streamlit UI
st.title("LangChain Demo With Gemini")

input_text = st.text_input(
    "Enter your question:"
)

input_text2 = st.text_input(
    "Enter the same question it will give the response from another model"
)


# Gemini LLM
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    google_api_key=google_api_key,
    temperature=0.7
)

llm2 = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash-lite",
    google_api_key=google_api_key,
    temperature=0.7
)

#

# Output parser
output_parser = StrOutputParser()

output_parser2 = StrOutputParser() 


# Chain
chain = prompt | llm | output_parser

chain1 = prompt | llm2 | output_parser2


# Generate response
if input_text:

    with st.spinner("Generating response..."):

        try:
            response = chain.invoke({
                "question": input_text
            })

            st.write(response)

        except Exception as e:
            st.error(f"Error: {str(e)}")
if input_text2:

    with st.spinner("Generating response..."):

        try:
            response = chain1.invoke({
                "question": input_text2
            })

            st.write(response)

        except Exception as e:
            st.error(f"Error: {str(e)}")
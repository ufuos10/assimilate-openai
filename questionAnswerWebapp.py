import os

import streamlit as st
from openai import OpenAI, OpenAIError

# Override without editing code: export OPENAI_MODEL="..."
MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

# Get the OpenAI API Key
api_key = st.sidebar.text_input("OpenAI API Key (optional):", type="password")
api_key = api_key or os.getenv("OPENAI_API_KEY")

# Setting up the Title
st.title("🕹️ AI Question Answering Bot")

st.write(
    "_**Intelligent QA bot that answers your questions in zero shot, "
    "using only what the model learned in training.**_"
)

QUESTION = st.text_input("Input Question 👇")


def submit_question(question, key):
    """This submits a question to the OpenAI API"""
    client = OpenAI(api_key=key)
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": "Answer the question briefly and factually."},
            {"role": "user", "content": question},
        ],
        temperature=0,
        max_tokens=300,
    )
    return response.choices[0].message.content.strip()


if st.button("Submit"):
    if not api_key:
        st.error("Enter your OpenAI API key in the sidebar.")
    elif not QUESTION.strip():
        st.warning("Type a question first.")
    else:
        st.write("**Output**")
        st.write("""---""")
        with st.spinner(text="In progress"):
            try:
                st.markdown(submit_question(QUESTION, api_key))
            except OpenAIError as err:
                st.error(f"OpenAI API error: {err}")
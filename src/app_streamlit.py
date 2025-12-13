import streamlit as st
from qa_chain import answer_question 

st.set_page_config(page_title="Qatar IMF RAG QA", page_icon="📄")

st.title("Qatar IMF RAG QA")

st.write("Ask a question about the Qatar 2024 IMF Article IV report.")

question = st.text_area("Your question", height=100)

if st.button("Ask") and question.strip():
    with st.spinner("Answering..."):
        answer = answer_question(question, k=5)
    st.markdown("### Answer")
    st.write(answer)

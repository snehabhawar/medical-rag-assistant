import streamlit as st
import requests

API_URL = "http://127.0.0.1:8000/ask"

st.set_page_config(
    page_title="Medical Research Assistant",
    page_icon="🏥",
    layout="centered"
)

st.title("🏥 Medical Research Assistant")
st.markdown("Ask questions based on real PubMed medical literature.")
st.divider()

GRADE_COLORS = {
    "HIGH":    ("🟢", "green",  "High Evidence"),
    "MEDIUM":  ("🟡", "orange", "Medium Evidence"),
    "LOW":     ("🔴", "red",    "Low Evidence"),
    "UNKNOWN": ("⚪", "gray",   "Unknown Evidence"),
    "N/A":     ("💬", "blue",   "Conversational"),
}

def show_evidence_badge(evidence):
    grade = evidence.get("grade", "UNKNOWN")
    reason = evidence.get("reason", "")
    emoji, color, label = GRADE_COLORS.get(grade, GRADE_COLORS["UNKNOWN"])
    st.markdown(f"**Evidence Grade:** {emoji} :{color}[{label}]  \n*{reason}*")

def show_sources(sources):
    if not sources:
        return
    with st.expander("📚 View Sources"):
        for s in sources:
            st.markdown(f"- [{s['title']}]({s['url']})")

# Keep chat history in session
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if "evidence" in msg and msg["role"] == "assistant":
            show_evidence_badge(msg["evidence"])
        if "sources" in msg:
            show_sources(msg["sources"])

# Chat input
if question := st.chat_input("Ask a medical research question..."):

    # Add user message to history
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    # Build history to send — only role and content, last 6 messages
    history = [
        {"role": m["role"], "content": m["content"]}
        for m in st.session_state.messages[-6:]
    ]

    # Call the API
    with st.chat_message("assistant"):
        with st.spinner("Searching medical literature..."):
            try:
                response = requests.post(
                    API_URL,
                    json={"question": question, "history": history}
                )
                data = response.json()
                answer = data["answer"]
                evidence = data["evidence"]
                sources = data["sources"]
            except Exception as e:
                answer = f"Error contacting API: {str(e)}"
                evidence = {"grade": "UNKNOWN", "reason": "API error"}
                sources = []

        st.markdown(answer)
        show_evidence_badge(evidence)
        show_sources(sources)

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "evidence": evidence,
        "sources": sources
    })
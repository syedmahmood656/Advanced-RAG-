import os
import requests
import streamlit as st

BACKEND_URL = os.environ.get("BACKEND_URL", "http://localhost:8000")

st.set_page_config(page_title="Advanced RAG", layout="wide")

if "messages" not in st.session_state:
    st.session_state.messages = []  # list of {"role", "content", "citations"}
if "uploader_key" not in st.session_state:
    st.session_state.uploader_key = 0       # bumping this resets the uploader widget
if "indexed_files" not in st.session_state:
    st.session_state.indexed_files = set()  # remembers which files were already sent

# ---------------------------------------------------------------------------
# Sidebar — Sources panel (upload PDF/TXT only, list what's indexed)
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("📚 Sources")
    uploaded = st.file_uploader(
        "Upload PDF or TXT files", type=["pdf", "txt"], accept_multiple_files=True,
        key=f"uploader_{st.session_state.uploader_key}",
    )
    if uploaded:
        for file in uploaded:
            if file.name in st.session_state.indexed_files:
                continue  # already indexed, don't send it again
            with st.spinner(f"Indexing {file.name}..."):
                resp = requests.post(
                    f"{BACKEND_URL}/documents/upload",
                    files={"file": (file.name, file.getvalue())},
                )
            if resp.status_code == 200:
                st.session_state.indexed_files.add(file.name)
                st.success(f"Indexed {file.name}")
            else:
                st.error(f"Failed to index {file.name}: {resp.text}")

    st.divider()
    st.subheader("Indexed documents")
    if st.button("🗑️ Clear all documents"):
        requests.delete(f"{BACKEND_URL}/documents")
        st.session_state.messages = []
        st.session_state.indexed_files = set()
        st.session_state.uploader_key += 1   # empties the uploader widget
        st.rerun()
    try:
        sources = requests.get(f"{BACKEND_URL}/documents").json().get("sources", [])
    except requests.exceptions.ConnectionError:
        sources = []
        st.warning("Backend not reachable.")
    if sources:
        for s in sources:
            st.markdown(f"📄 {s}")
    else:
        st.caption("No documents uploaded yet.")

# ---------------------------------------------------------------------------
# Main — Chat panel
# ---------------------------------------------------------------------------
st.title("🗒️ Adavanced RAG")
st.caption("Answers are grounded strictly in your uploaded PDF/TXT sources — no web search fallback.")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("citations"):
            with st.expander(f"📎 Sources ({len(msg['citations'])})"):
                for c in msg["citations"]:
                    st.markdown(f"**{c['source']}**")
                    st.caption(c["excerpt"] + "...")

if question := st.chat_input("Ask a question about your uploaded documents..."):
    if not sources:
        st.warning("Upload at least one PDF or TXT file first.")
    else:
        st.session_state.messages.append({"role": "user", "content": question, "citations": []})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                resp = requests.post(f"{BACKEND_URL}/chat", json={"question": question})
            if resp.status_code == 200:
                data = resp.json()
                st.markdown(data["answer"])
                if data.get("citations"):
                    with st.expander(f"📎 Sources ({len(data['citations'])})"):
                        for c in data["citations"]:
                            st.markdown(f"**{c['source']}**")
                            st.caption(c["excerpt"] + "...")
                st.session_state.messages.append({
                    "role": "assistant", "content": data["answer"], "citations": data.get("citations", [])
                })
                if "uploader_key" not in st.session_state:
                    st.session_state.uploader_key = 0       # bumping this resets the uploader widget
                if "indexed_files" not in st.session_state:
                     st.session_state.indexed_files = set()  # remembers which files were already sent
            else:
                st.error(f"Error: {resp.text}")

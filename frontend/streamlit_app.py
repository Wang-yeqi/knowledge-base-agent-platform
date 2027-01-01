import os

import httpx
import streamlit as st

API_BASE = os.getenv("API_BASE", "http://127.0.0.1:8000")

st.set_page_config(page_title="A1 企业知识库助手", layout="wide")
st.title("A1 · 企业知识库多智能体平台")

with st.sidebar:
    st.caption(f"API: {API_BASE}")
    if st.button("清空对话"):
        st.session_state.pop("conversation_id", None)
        st.session_state.pop("messages", None)
        st.rerun()

uploaded_file = st.file_uploader(
    "上传文档（PDF / DOCX / MD / TXT）",
    type=["pdf", "docx", "md", "txt"],
)
if uploaded_file is not None and st.button("上传并入库"):
    files = {
        "file": (
            uploaded_file.name,
            uploaded_file.getvalue(),
            uploaded_file.type or "application/octet-stream",
        )
    }
    try:
        response = httpx.post(f"{API_BASE}/documents", files=files, timeout=300)
        response.raise_for_status()
        st.success(f"已入库：{response.json()}")
    except Exception as exc:
        st.error(f"上传失败：{exc}")

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        for citation in message.get("citations", []):
            st.caption(
                f"[{citation.get('index')}] {citation.get('filename')} "
                f"第 {citation.get('page')} 页 · score={citation.get('score')}"
            )

prompt = st.chat_input("问一个关于知识库的问题，例如：A1 的向量库是什么？")
if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    payload = {
        "message": prompt,
        "conversation_id": st.session_state.get("conversation_id"),
    }
    try:
        response = httpx.post(f"{API_BASE}/chat", json=payload, timeout=300)
        response.raise_for_status()
        data = response.json()
        st.session_state.conversation_id = data["conversation_id"]
        answer = data["answer"]
        citations = data.get("citations", [])
        st.session_state.messages.append(
            {"role": "assistant", "content": answer, "citations": citations}
        )
        with st.chat_message("assistant"):
            st.markdown(answer)
            for citation in citations:
                st.caption(
                    f"[{citation.get('index')}] {citation.get('filename')} "
                    f"第 {citation.get('page')} 页 · score={citation.get('score')}"
                )
            st.caption(f"route={data.get('route')} · grounded={data.get('grounded')}")
    except Exception as exc:
        st.error(f"请求失败：{exc}")

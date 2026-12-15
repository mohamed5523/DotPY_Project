"""
DotPy Study Buddy: the Streamlit UI (text + voice). It only talks to the backend API.

    streamlit run app.py
"""
import json
import os
import uuid

import httpx
import streamlit as st

BACKEND = os.getenv("BACKEND_URL", "http://localhost:8000")

st.set_page_config(page_title="DotPy Study Buddy", page_icon="🎓")
st.session_state.setdefault("thread_id", uuid.uuid4().hex)   # one memory thread per browser tab
st.session_state.setdefault("chat", [])
st.session_state.setdefault("indexed", set())


def api(method: str, path: str, **kwargs) -> httpx.Response:
    """Call the backend; turn its error message (e.g. a Groq rate limit) into an exception the UI can show."""
    response = httpx.request(method, BACKEND + path, timeout=None, **kwargs)
    if response.is_error:
        raise RuntimeError(response.json()["detail"])
    return response

def chat_events(question: str):
    """Stream one answer: ("tool", name) when a tool runs, ("text", token) for the answer."""
    body = {"question": question, "thread_id": st.session_state.thread_id}
    with httpx.stream("POST", f"{BACKEND}/chat", json=body, timeout=None) as response:
        for line in response.iter_lines():
            if line:
                event = json.loads(line)
                yield event["type"], event["value"]


# ---------------- Sidebar ----------------
with st.sidebar:
    st.title("🎓 DotPy Study Buddy")
    st.caption("Groq LLM · RAG · LangGraph · MCP · Whisper · Orpheus")
    mode = st.radio("Mode", ["💬 Text", "🎙️ Voice"], horizontal=True)

    # ---- My files: the student's own RAG database
    st.subheader("📚 My files")
    uploaded = st.file_uploader("Upload files, then ask about them", type=["pdf", "docx", "pptx", "txt", "md"],
                                accept_multiple_files=True,
                                help="Any language, Arabic too. The very first upload downloads the "
                                     "multilingual embedding model (~1.1 GB), once.")
    for f in uploaded or []:
        if f.file_id not in st.session_state.indexed:   # index each upload once
            st.session_state.indexed.add(f.file_id)
            try:
                with st.spinner(f"Indexing {f.name} ..."):
                    chunks = api("POST", "/files", files={"file": (f.name, f.getvalue())}).json()["chunks"]
                if not chunks:
                    st.warning(f"No text found in {f.name} (a scanned PDF?)")
            except Exception as e:   # corrupt or password-protected file
                st.error(str(e))

    try:
        files = api("GET", "/files").json()
    except Exception as e:
        st.error(f"The backend is not reachable at {BACKEND}: {e}")
        st.stop()
    for name, chunks in files.items():
        left, right = st.columns([4, 1], vertical_alignment="center")
        left.caption(f"📄 {name} · {chunks} chunk{'s' * (chunks != 1)}")
        if right.button(":material/delete:", key=f"del-{name}", help=f"Remove {name} from the database"):
            api("DELETE", "/files", params={"name": name})
            st.rerun()

    st.divider()
    st.markdown("**Try asking:**\n"
                "- What is the difference between LSTM and GRU?\n"
                "- Summarize the PDF I uploaded\n"
                "- Make 3 flashcards on RAG, then quiz me\n"
                "- Save a note: LoRA trains < 1% of the params")
    if st.button("🧹 New chat", width="stretch"):
        st.session_state.clear()
        st.rerun()

# ---------------- Input: text box or microphone ----------------
question = None
if mode == "💬 Text":
    question = st.chat_input("Ask about any session ...")
else:
    audio = st.audio_input("🎙️ Record your question (Arabic or English)")
    if audio and audio.file_id != st.session_state.get("last_audio"):   # answer each recording once
        st.session_state.last_audio = audio.file_id
        with st.spinner("Transcribing ..."):
            question = api("POST", "/transcribe", files={"audio": ("question.wav", audio.getvalue())}).json()["text"]

# ---------------- Chat history ----------------
for msg in st.session_state.chat:
    with st.chat_message(msg["role"]):
        if msg.get("tools"):                       # same order as live: tools first, then the answer
            st.caption("🔧 " + " → ".join(msg["tools"]))
        st.markdown(msg["content"])
        if msg.get("audio"):
            st.audio(msg["audio"], format="audio/wav")

# ---------------- New answer (streamed) ----------------
if question:
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        tools_used, tools_box = [], st.empty()

        def answer_tokens():
            for kind, value in chat_events(question):
                if kind == "tool":
                    tools_used.append(value)
                    tools_box.caption("🔧 " + " → ".join(tools_used))
                elif kind == "error":
                    raise RuntimeError(value)
                else:
                    yield value

        try:
            answer = st.write_stream(answer_tokens()) or "(no answer)"
        except Exception as e:   # e.g. rate limit or network error: show it, keep the app alive
            st.error(f"⚠️ {e}")
            st.stop()

        audio_reply = None
        if mode == "🎙️ Voice":
            try:
                audio_reply = api("POST", "/speak", json={"text": answer}).content
                st.audio(audio_reply, format="audio/wav", autoplay=True)
            except Exception as e:
                st.warning(f"Voice reply failed ({e}). The text answer is above.")

    st.session_state.chat += [
        {"role": "user", "content": question},
        {"role": "assistant", "content": answer, "tools": tools_used, "audio": audio_reply},
    ]

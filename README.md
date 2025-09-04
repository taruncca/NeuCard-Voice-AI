# Write a complete upgraded Streamlit app with live mic + continuous mode, and requirements file.
live_app_code = r'''
import os
import io
import time
import wave
import streamlit as st
from openai import OpenAI

# Live mic via WebRTC
from streamlit_webrtc import webrtc_streamer, WebRtcMode, AudioProcessorBase, RTCConfiguration
import av
import numpy as np

st.set_page_config(page_title="Voice + File Chatbot (Live Mic)", page_icon="🎧", layout="wide")
st.title("🎧 Voice + File Chatbot — Live Mic + Files (Assistants API)")

st.write("Talk hands-free to a bot that **reads your documents**. Upload PDFs/TXT/DOCX. "
         "Speak to ask questions; the bot replies with speech and text.")

# ---------------- Sidebar: API and Settings ----------------
with st.sidebar:
    st.header("🔑 API & Settings")
    api_key = st.text_input("OpenAI API Key", type="password", help="Create one at platform.openai.com")
    model = st.selectbox("Assistant Model", ["gpt-4o", "gpt-4.1", "gpt-4o-mini"], index=0)
    tts_voice = st.selectbox("TTS Voice", ["alloy", "verse", "aria", "sage"], index=0)
    continuous = st.toggle("Continuous conversation (auto-rearm mic after reply)", value=True)
    st.markdown("---")
    st.caption("Tip: Keep this tab open and active for mic permissions.")

if not api_key:
    st.warning("Enter your OpenAI API key in the sidebar to start.")
    st.stop()

client = OpenAI(api_key=api_key)

# ---------------- Session State ----------------
if "assistant_id" not in st.session_state:
    st.session_state.assistant_id = None
if "thread_id" not in st.session_state:
    st.session_state.thread_id = None
if "file_ids" not in st.session_state:
    st.session_state.file_ids = []
if "messages" not in st.session_state:
    st.session_state.messages = []
if "last_answer" not in st.session_state:
    st.session_state.last_answer = ""

# ---------------- Helpers ----------------
def ensure_assistant(model_name: str, file_ids: list[str]) -> str:
    if st.session_state.assistant_id is None:
        asst = client.beta.assistants.create(
            name="NeuCard Voice Agent (Live)",
            instructions=(
                "You are a helpful, concise voice agent. "
                "Always ground your answers in the provided files if relevant. "
                "If you cite figures (fees, caps, restrictions), prefer exact numbers and dates. "
                "Keep a friendly, natural spoken tone. Keep answers short and speakable."
            ),
            model=model_name,
            tools=[{"type": "file_search"}],
        )
        st.session_state.assistant_id = asst.id

    if file_ids:
        client.beta.assistants.update(assistant_id=st.session_state.assistant_id, file_ids=file_ids)

    return st.session_state.assistant_id

def ensure_thread() -> str:
    if st.session_state.thread_id is None:
        th = client.beta.threads.create()
        st.session_state.thread_id = th.id
    return st.session_state.thread_id

def ask_assistant(user_text: str) -> str:
    client.beta.threads.messages.create(
        thread_id=st.session_state.thread_id,
        role="user",
        content=user_text
    )
    run = client.beta.threads.runs.create(
        thread_id=st.session_state.thread_id,
        assistant_id=st.session_state.assistant_id
    )
    # Poll
    while True:
        r = client.beta.threads.runs.retrieve(thread_id=st.session_state.thread_id, run_id=run.id)
        if r.status in ("completed", "failed", "cancelled", "expired"):
            break
        time.sleep(0.7)

    if r.status != "completed":
        return f"Sorry, the run did not complete. Status: {r.status}"

    msgs = client.beta.threads.messages.list(thread_id=st.session_state.thread_id, order="asc")
    reply = ""
    for m in reversed(msgs.data):
        if m.role == "assistant":
            parts = []
            for c in m.content:
                if c.type == "text":
                    parts.append(c.text.value)
            reply = "\n".join(parts).strip()
            break
    return reply or "Sorry, I couldn't generate a reply."

def tts_audio(answer_text: str, voice: str = "alloy") -> bytes:
    speech = client.audio.speech.create(
        model="gpt-4o-mini-tts",
        voice=voice,
        input=answer_text
    )
    audio_bytes = b""
    for chunk in speech.iter_bytes():
        audio_bytes += chunk
    return audio_bytes

# ---------------- File Uploads ----------------
st.subheader("📎 Upload documents")
uploaded_docs = st.file_uploader(
    "Upload brochure / PDF / TXT / DOCX (multiple allowed). The bot will ground answers in these files.",
    type=["txt", "pdf", "docx", "md"],
    accept_multiple_files=True
)
new_file_ids = []
if uploaded_docs:
    with st.spinner("Uploading & indexing files..."):
        for uf in uploaded_docs:
            bytes_data = uf.read()
            bio = io.BytesIO(bytes_data)
            bio.name = uf.name
            f = client.files.create(file=bio, purpose="assistants")
            new_file_ids.append(f.id)
if new_file_ids:
    st.session_state.file_ids.extend(new_file_ids)
    st.session_state.file_ids = list(dict.fromkeys(st.session_state.file_ids))

assistant_id = ensure_assistant(model, st.session_state.file_ids)
thread_id = ensure_thread()

# ---------------- WebRTC Audio Processor ----------------
class AudioProcessor(AudioProcessorBase):
    def __init__(self) -> None:
        self.buffer = io.BytesIO()
        self.sample_rate = 48000  # WebRTC default
        self.channels = 1

    def recv_audio(self, frame: av.AudioFrame) -> av.AudioFrame:
        # Convert to mono 16-bit PCM
        frame_nd = frame.to_ndarray()
        if frame_nd.ndim > 1:
            frame_mono = frame_nd.mean(axis=0)
        else:
            frame_mono = frame_nd
        pcm = (np.clip(frame_mono, -1.0, 1.0) * 32767).astype(np.int16).tobytes()
        self.buffer.write(pcm)
        return frame

    def get_wav_bytes(self) -> bytes:
        data = self.buffer.getvalue()
        with io.BytesIO() as wav_io:
            with wave.open(wav_io, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)  # 16-bit
                wf.setframerate(self.sample_rate)
                wf.writeframes(data)
            return wav_io.getvalue()

rtc_config = RTCConfiguration(
    {"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}
)

st.subheader("🎙️ Live Microphone")
st.caption("Click **Start**. Speak your question. Click **Stop** and then **Send last recording** to ask.")

webrtc_ctx = webrtc_streamer(
    key="voice-bot",
    mode=WebRtcMode.SENDONLY,
    audio_processor_factory=AudioProcessor,
    media_stream_constraints={"audio": True, "video": False},
    rtc_configuration=rtc_config,
)

col_a, col_b = st.columns([1,1])
with col_a:
    send_audio = st.button("🟣 Send last recording")
with col_b:
    clear_audio = st.button("🗑️ Clear buffer")

if webrtc_ctx and webrtc_ctx.state.playing:
    processor: AudioProcessor = webrtc_ctx.audio_processor

    if clear_audio and processor:
        processor.buffer = io.BytesIO()
        st.info("Cleared recorded audio.")

    if send_audio and processor:
        wav_bytes = processor.get_wav_bytes()
        # Transcribe with Whisper
        st.toast("Transcribing...", icon="🎧")
        bio = io.BytesIO(wav_bytes); bio.name = "query.wav"
        tr = client.audio.transcriptions.create(model="whisper-1", file=bio)
        user_text = tr.text.strip()
        st.chat_message("user").markdown(user_text)
        st.session_state.messages.append(("user", user_text))

        # Ask assistant
        answer_text = ask_assistant(user_text)
        st.chat_message("assistant").markdown(answer_text)
        st.session_state.messages.append(("assistant", answer_text))
        st.session_state.last_answer = answer_text

        # TTS playback
        audio_bytes = tts_audio(answer_text, tts_voice)
        st.audio(audio_bytes, format="audio/mp3")

        # Auto-rearm mic for next turn
        if continuous and processor:
            processor.buffer = io.BytesIO()
            st.toast("Listening re-armed. Ask your next question!", icon="🎤")

# ---------------- Typed fallback ----------------
st.subheader("⌨️ Type a question (optional)")
text_query = st.text_input("Ask here if you prefer typing")
if st.button("Ask (typed)") and text_query.strip():
    user_text = text_query.strip()
    st.chat_message("user").markdown(user_text)
    st.session_state.messages.append(("user", user_text))

    answer_text = ask_assistant(user_text)
    st.chat_message("assistant").markdown(answer_text)
    st.session_state.messages.append(("assistant", answer_text))
    st.session_state.last_answer = answer_text

    audio_bytes = tts_audio(answer_text, tts_voice)
    st.audio(audio_bytes, format="audio/mp3")

# ---------------- History ----------------
if st.session_state.messages:
    with st.expander("🧾 Conversation History"):
        for role, text in st.session_state.messages:
            st.markdown(f"**{role.title()}:** {text}")

st.markdown("---")
st.caption("Built with OpenAI Assistants API (file_search), Whisper STT, and TTS. Live mic via streamlit-webrtc.")
'''

reqs = r'''
streamlit>=1.33.0
openai>=1.37.0
streamlit-webrtc>=0.47.7
av>=10.0.0
numpy>=1.24.0
'''

from pathlib import Path
Path("/mnt/data/app_live.py").write_text(live_app_code, encoding="utf-8")
Path("/mnt/data/requirements_live.txt").write_text(reqs, encoding="utf-8")

"/mnt/data/app_live.py and /mnt/data/requirements_live.txt are ready."


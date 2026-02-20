"""
LAURA – Hospital Management Chatbot (Streamlit).
API key from .env only. Gemini called only after user message.
Run: streamlit run run.py
"""

import os
from pathlib import Path
from typing import Optional, Tuple

from dotenv import load_dotenv
import streamlit as st

# Load environment variables
load_dotenv()

# ---------------- Paths ----------------
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
HOSPITAL_FILE = DATA_DIR / "hospital.txt"
DATA_DIR.mkdir(parents=True, exist_ok=True)

# ---------------- Constants ----------------
GEMINI_ERROR_REPLY = (
    "I cannot access hospital AI services right now. Please contact reception."
)

# ---------------- Helpers ----------------
def load_hospital_data() -> Tuple[Optional[str], Optional[str]]:
    if not HOSPITAL_FILE.exists():
        return None, "Hospital data file is missing. Please add data/hospital.txt."
    try:
        text = HOSPITAL_FILE.read_text(encoding="utf-8").strip()
        if not text:
            return None, "Hospital data file is empty."
        return text, None
    except Exception as e:
        return None, f"Could not read hospital data: {e}"


def get_gemini_reply(question: str, context: str, api_key: str) -> Tuple[str, bool]:
    if not api_key:
        return GEMINI_ERROR_REPLY, True
    try:
        import google.generativeai as genai

        genai.configure(api_key=api_key)
        model = genai.GenerativeModel("gemini-1.0-pro")



        prompt = f"""
Context:
{context}

User Question:
{question}

Instructions:
Answer ONLY using the hospital information above.
If the answer is not found, say you will connect to reception.
"""

        response = model.generate_content(prompt)
        if response.text:
            return response.text.strip(), False
        return GEMINI_ERROR_REPLY, True
    except Exception as e:
        print("Gemini Error:", e)
        return GEMINI_ERROR_REPLY, True


# ---------------- Main App ----------------
def main():
    st.set_page_config(
        page_title="LAURA – Hospital AI Assistant",
        page_icon="🩺",
        layout="centered",
    )

    st.title("🩺 LAURA – Hospital AI Assistant")
    st.markdown(
        "Welcome! I'm **LAURA**, your hospital assistant. I can help with **OP timings**, "
        "**departments**, **appointments**, **pharmacy**, **lab**, and more."
    )

    # ✅ CORRECT API KEY LOAD
    api_key = (os.getenv("GOOGLE_API_KEY") or "").strip()

    if not api_key:
        st.warning("Gemini API key not found. Add GOOGLE_API_KEY to your .env file.")

    # Chat memory
    if "messages" not in st.session_state:
        st.session_state["messages"] = []

    for msg in st.session_state["messages"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # Chat input
    if prompt := st.chat_input("Ask about hospital services..."):
        st.session_state["messages"].append(
            {"role": "user", "content": prompt}
        )

        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("LAURA is checking hospital records..."):
                hospital_data, err = load_hospital_data()

                if err:
                    reply = err
                else:
                    reply, failed = get_gemini_reply(
                        prompt, hospital_data, api_key
                    )
                    if failed:
                        st.warning(
                            "Gemini connection failed. Check API key or internet."
                        )

            st.markdown(reply)

        st.session_state["messages"].append(
            {"role": "assistant", "content": reply}
        )

    # Sidebar
    with st.sidebar:
        st.caption("System Status")
        st.success("Hospital data loaded" if HOSPITAL_FILE.exists() else "Hospital data missing")


# ---------------- Run Safe ----------------
try:
    main()
except Exception as e:
    st.error("Something went wrong. Check terminal logs.")
    print("Fatal error:", e)

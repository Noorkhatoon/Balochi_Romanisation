import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Balochi Romanisation AI",
    page_icon="🌐",
    layout="wide"
)

# ---------------- CUSTOM CSS ----------------
st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #101827, #202044);
    color: white;
}
.main-title {
    font-size: 42px;
    font-weight: 800;
    color: #A78BFA;
    text-align: center;
}
.subtitle {
    color: #D1D5DB;
    text-align: center;
    font-size: 17px;
}
.result-box {
    background: #202B40;
    padding: 22px;
    border-radius: 14px;
    border: 1px solid #7057D9;
    font-size: 22px;
    color: white;
}
.stButton > button {
    background: linear-gradient(90deg, #7057D9, #9B6DFF);
    color: white;
    border: none;
    border-radius: 10px;
    height: 48px;
    font-weight: bold;
    width: 100%;
}
.stButton > button:hover {
    background: #8B75F0;
    color: white;
}
</style>
""", unsafe_allow_html=True)

# ---------------- MODEL ----------------
MODEL_NAME = "noormb/Balochi_Romanisation_byt5"

@st.cache_resource
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)
    model.eval()
    return tokenizer, model

# ---------------- HEADER ----------------
st.markdown(
    '<div class="main-title">🌐 Balochi Romanisation AI</div>',
    unsafe_allow_html=True
)
st.markdown(
    '<div class="subtitle">Arabic Balochi to Roman Balochi Translation</div>',
    unsafe_allow_html=True
)

st.write("")
st.divider()

# ---------------- MODEL INFORMATION ----------------
col1, col2, col3 = st.columns(3)

with col1:
    st.metric("AI Model", "ByT5-Small")

with col2:
    st.metric("Task", "Romanisation")

with col3:
    st.metric("Language", "Balochi")

st.write("")

# ---------------- INPUT SECTION ----------------
st.subheader("✍️ Enter Balochi Text")

input_text = st.text_area(
    "Arabic / Perso-Arabic Balochi",
    placeholder="Yahan apna Balochi text likhein...",
    height=160
)

# ---------------- TRANSLATION ----------------
if st.button("✨ Translate to Roman Balochi"):

    if not input_text.strip():
        st.warning("Please enter Balochi text first.")

    else:
        try:
            with st.spinner("AI is processing your text..."):

                tokenizer, model = load_model()

                inputs = tokenizer(
                    input_text,
                    return_tensors="pt",
                    max_length=128,
                    truncation=True
                )

                with torch.no_grad():
                    outputs = model.generate(
                        **inputs,
                        max_length=128,
                        num_beams=4
                    )

                result = tokenizer.decode(
                    outputs[0],
                    skip_special_tokens=True
                )

            st.success("Romanisation completed!")

            st.subheader("📄 Roman Balochi Result")

            st.markdown(
                f'<div class="result-box">{result}</div>',
                unsafe_allow_html=True
            )

            st.code(result, language="text")

            st.download_button(
                label="⬇️ Download Result",
                data=result,
                file_name="balochi_romanisation.txt",
                mime="text/plain"
            )

        except Exception as e:
            st.error(f"Model Error: {e}")

# ---------------- FOOTER ----------------
st.divider()

st.markdown("""
<div style="text-align:center; color:#A5A5B5;">
    <h4>Balochi Romanisation Project</h4>
    <p>Powered by Fine-Tuned ByT5-Small | Hugging Face</p>
    <p>Developed for Balochi Language Technology</p>
</div>
""", unsafe_allow_html=True)

import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# Page Configuration
st.set_page_config(
    page_title="Balochi Romanisation AI",
    page_icon="🌐",
    layout="wide"
)

MODEL_NAME = "noormb/Balochi_Romanisation_byt5"

# Custom Styling
st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #080d1b, #15132e);
    color: white;
}

.block-container {
    max-width: 1100px;
    padding-top: 2rem;
}

.hero {
    text-align: center;
    padding: 35px 15px;
    border-radius: 18px;
    background: linear-gradient(120deg, #171d3b, #35205a);
    border: 1px solid #51417a;
    margin-bottom: 25px;
}

.hero h1 {
    color: white;
    font-size: 38px;
    font-weight: 800;
}

.hero p {
    color: #d0c9e8;
    font-size: 16px;
}

.tag {
    color: #c4a5ff;
    font-size: 12px;
    letter-spacing: 3px;
    font-weight: bold;
}

.info-card {
    background: #171d33;
    border: 1px solid #41466b;
    border-radius: 12px;
    padding: 15px;
    text-align: center;
}

.info-card h4 {
    color: #bba0ff;
    margin-bottom: 5px;
}

.info-card p {
    color: white;
    margin: 0;
}

.stTextArea textarea {
    background-color: #10172a !important;
    color: white !important;
    border: 1px solid #555078 !important;
    border-radius: 12px !important;
    font-size: 17px !important;
    caret-color: #a044ff !important;
}

.stTextArea textarea:focus {
    border: 1px solid #a044ff !important;
    box-shadow: 0 0 0 1px #a044ff !important;
}

.stButton button {
    background: linear-gradient(90deg, #7447e8, #a044ff);
    color: white;
    border: none;
    border-radius: 12px;
    font-weight: bold;
    padding: 13px;
}

.stButton button:hover {
    background: linear-gradient(90deg, #8b5cf6, #bd65ff);
    color: white;
}

.result-box {
    background: #171d33;
    border: 1px solid #8054cf;
    border-radius: 14px;
    padding: 20px;
    margin-top: 15px;
}

.result-title {
    color: #c4a5ff;
    font-size: 20px;
    font-weight: bold;
    margin-bottom: 12px;
}

.result-text {
    color: white;
    font-size: 19px;
    line-height: 1.8;
    overflow-wrap: anywhere;
}

.footer {
    text-align: center;
    color: #858ba9;
    padding: 30px 0 10px;
    font-size: 13px;
}
</style>
""", unsafe_allow_html=True)


# Load AI Model
@st.cache_resource
def load_model():
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)

    model.to(device)
    model.eval()

    return tokenizer, model, device


# Header
st.markdown("""
<div class="hero">
    <div class="tag">AI POWERED LANGUAGE TECHNOLOGY</div>
    <h1>🌐 BALOCHI ROMANISATION AI</h1>
    <p>Convert Balochi Arabic Script into Roman Balochi instantly.</p>
</div>
""", unsafe_allow_html=True)


# Model Information
col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("""
    <div class="info-card">
        <h4>AI MODEL</h4>
        <p>ByT5-Small</p>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="info-card">
        <h4>LANGUAGE</h4>
        <p>Balochi</p>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("""
    <div class="info-card">
        <h4>TASK</h4>
        <p>Arabic to Roman</p>
    </div>
    """, unsafe_allow_html=True)


st.write("")
st.write("")


# Input Section
st.markdown("### 📝 Enter Balochi Text")

input_text = st.text_area(
    "Balochi Input",
    placeholder="Type or paste Balochi text here...",
    height=180,
    label_visibility="collapsed"
)


# Translate Button
translate = st.button(
    "✨ Translate Text",
    use_container_width=True
)


# Output Section
if "roman_result" not in st.session_state:
    st.session_state.roman_result = ""

if translate:

    if not input_text.strip():
        st.warning("Please enter Balochi text first.")
        st.session_state.roman_result = ""

    else:
        try:
            with st.spinner("Translating your text..."):

                tokenizer, model, device = load_model()

                inputs = tokenizer(
                    input_text,
                    return_tensors="pt",
                    max_length=128,
                    truncation=True
                ).to(device)

                with torch.inference_mode():
                    outputs = model.generate(
                        **inputs,
                        max_new_tokens=128,
                        num_beams=4,
                        early_stopping=True
                    )

                st.session_state.roman_result = tokenizer.decode(
                    outputs[0],
                    skip_special_tokens=True
                )

        except Exception as e:
            st.session_state.roman_result = ""
            st.error(f"Translation failed: {e}")


# Display Translation
if st.session_state.roman_result:

    st.markdown("""
    <div class="result-box">
        <div class="result-title">✨ Roman Balochi Result</div>
    </div>
    """, unsafe_allow_html=True)

    st.text_area(
        "Roman Balochi Output",
        value=st.session_state.roman_result,
        height=150,
        disabled=True,
        label_visibility="collapsed"
    )


# Footer
st.markdown("""
<div class="footer">
    <p>Balochi Romanisation AI | Powered by ByT5-Small</p>
    <p>AI Research & Language Technology Project</p>
</div>
""", unsafe_allow_html=True)

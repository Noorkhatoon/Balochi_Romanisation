import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

st.set_page_config(
    page_title="Balochi Romanisation System",
    layout="wide",
    initial_sidebar_state="collapsed"
)

MODEL_NAME = "noormb/Balochi_Romanisation_byt5"


# Professional Styling
st.markdown("""
<style>
.stApp {
    background-color: #f5f7fb;
    color: #172033;
}

.block-container {
    max-width: 1050px;
    padding-top: 2rem;
}

.header {
    background: #14213d;
    padding: 35px;
    border-radius: 12px;
    margin-bottom: 25px;
}

.header-title {
    color: white;
    font-size: 34px;
    font-weight: 700;
    margin: 0;
}

.header-description {
    color: #d1d9e8;
    font-size: 15px;
    margin-top: 12px;
}

.info-card {
    background: white;
    border: 1px solid #e1e6ef;
    border-radius: 10px;
    padding: 17px;
    text-align: center;
}

.info-label {
    color: #77839a;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 1px;
}

.info-value {
    color: #172b4d;
    font-size: 16px;
    font-weight: 600;
    margin-top: 7px;
}

.section-title {
    color: #172b4d;
    font-size: 19px;
    font-weight: 700;
    margin-bottom: 5px;
}

.section-description {
    color: #748096;
    font-size: 13px;
    margin-bottom: 15px;
}

.stTextArea textarea {
    background-color: white !important;
    color: black !important;
    -webkit-text-fill-color: black !important;
    caret-color: black !important;
    border: 1px solid #d5dce8 !important;
    border-radius: 9px !important;
    font-size: 17px !important;
    padding: 14px !important;
}

.stTextArea textarea:focus {
    border: 1px solid #536dfe !important;
    box-shadow: 0 0 0 1px #536dfe !important;
}

.stTextArea textarea::placeholder {
    color: #8993a5 !important;
    -webkit-text-fill-color: #8993a5 !important;
}

.stButton button {
    background: #263e70;
    color: white;
    border: none;
    border-radius: 8px;
    padding: 13px;
    font-size: 15px;
    font-weight: 600;
}

.stButton button:hover {
    background: #36558f;
    color: white;
}

.footer {
    border-top: 1px solid #e0e5ed;
    text-align: center;
    padding-top: 18px;
    margin-top: 40px;
    color: #8993a5;
    font-size: 12px;
}
</style>
""", unsafe_allow_html=True)


# Load Model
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
<div class="header">
    <h1 class="header-title">Balochi Romanisation System</h1>
    <p class="header-description">
        Convert Balochi Arabic script into Roman Balochi
        with an advanced language model.
    </p>
</div>
""", unsafe_allow_html=True)


# Model Information
col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("""
    <div class="info-card">
        <div class="info-label">MODEL</div>
        <div class="info-value">ByT5-Small</div>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="info-card">
        <div class="info-label">SOURCE</div>
        <div class="info-value">Balochi Arabic Script</div>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("""
    <div class="info-card">
        <div class="info-label">TARGET</div>
        <div class="info-value">Roman Balochi</div>
    </div>
    """, unsafe_allow_html=True)


st.write("")


# Input Section
st.markdown("""
<div class="section-title">Balochi Source Text</div>
<div class="section-description">
    Enter or paste your Balochi text in Arabic script.
</div>
""", unsafe_allow_html=True)

input_text = st.text_area(
    "Balochi Source Text",
    placeholder="Type or paste Balochi text here...",
    height=150,
    label_visibility="collapsed",
    key="balochi_input"
)


# Translation
if "roman_result" not in st.session_state:
    st.session_state.roman_result = ""

translate = st.button(
    "Romanise Text",
    use_container_width=True
)

if translate:
    if not input_text.strip():
        st.session_state.roman_result = ""
        st.warning("Please enter Balochi text first.")

    else:
        try:
            with st.spinner("Romanising your text..."):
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

        except Exception as error:
            st.session_state.roman_result = ""
            st.error(f"Translation failed: {error}")


# Output Section
if st.session_state.roman_result:
    st.write("")

    st.markdown("""
    <div class="section-title">Roman Balochi Result</div>
    <div class="section-description">
        Your converted text is ready.
    </div>
    """, unsafe_allow_html=True)

    st.text_area(
        "Roman Balochi Result",
        value=st.session_state.roman_result,
        height=150,
        disabled=False,
        label_visibility="collapsed",
        key="roman_output"
    )


# Footer
st.markdown("""
<div class="footer">
    <p>Balochi Romanisation System | Powered by Fine-Tuned ByT5-Small</p>
</div>
""", unsafe_allow_html=True)

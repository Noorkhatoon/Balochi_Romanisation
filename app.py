import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# Page Configuration
st.set_page_config(
    page_title="Balochi Romanisation",
    page_icon=None,
    layout="centered",
    initial_sidebar_state="collapsed"
)

MODEL_NAME = "noormb/Balochi_Romanisation_byt5"

# White Professional Design
st.markdown("""
<style>
    .stApp {
        background-color: #ffffff;
    }

    header {
        background-color: #ffffff !important;
    }

    h1, h2, h3, p, label {
        color: #111111 !important;
    }

    .main-title {
        color: #000000 !important;
        font-size: 38px;
        font-weight: 750;
        text-align: center;
        margin-top: 15px;
        margin-bottom: 8px;
    }

    .subtitle {
        color: #444444 !important;
        text-align: center;
        font-size: 16px;
        margin-bottom: 30px;
    }

    .section-title {
        color: #000000 !important;
        font-size: 21px;
        font-weight: 650;
        margin-top: 20px;
        margin-bottom: 8px;
    }

    .stTextArea textarea {
        background-color: #ffffff !important;
        color: #000000 !important;
        -webkit-text-fill-color: #000000 !important;
        caret-color: #000000 !important;
        border: 1px solid #cbd5e1 !important;
        border-radius: 10px !important;
        font-size: 17px !important;
    }

    .stTextArea textarea::placeholder {
        color: #777777 !important;
        -webkit-text-fill-color: #777777 !important;
    }

    .stButton button {
        background-color: #1f3a5f !important;
        color: #ffffff !important;
        border: none !important;
        border-radius: 9px !important;
        height: 48px;
        font-size: 17px;
        font-weight: 600;
        width: 100%;
    }

    .stButton button:hover {
        background-color: #294d78 !important;
        color: #ffffff !important;
    }

    .footer {
        text-align: center;
        color: #666666 !important;
        font-size: 13px;
        margin-top: 35px;
        padding: 15px;
        border-top: 1px solid #eeeeee;
    }

    [data-testid="stAlert"] {
        color: #111111 !important;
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


# Main Heading
st.markdown(
    '<h1 class="main-title">Balochi Romanisation System</h1>',
    unsafe_allow_html=True
)

st.markdown(
    '<p class="subtitle">Convert Balochi Arabic script into Roman Balochi.</p>',
    unsafe_allow_html=True
)

st.divider()


# Input Section
st.markdown(
    '<p class="section-title">Balochi Source Text</p>',
    unsafe_allow_html=True
)

st.caption("Enter or paste your Balochi text in Arabic script.")

input_text = st.text_area(
    "Source",
    placeholder="Type or paste Balochi text here...",
    height=150,
    label_visibility="collapsed",
    key="balochi_input"
)


# Initialize Output
if "roman_output" not in st.session_state:
    st.session_state.roman_output = ""


# Translation Button
if st.button("Romanise Text", use_container_width=True):

    if not input_text.strip():
        st.session_state.roman_output = ""
        st.warning("Please enter Balochi text first.")

    else:
        try:
            with st.spinner("Loading model and translating text..."):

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

                result = tokenizer.decode(
                    outputs[0],
                    skip_special_tokens=True
                )

                st.session_state.roman_output = result

        except Exception as error:
            st.error(f"Translation failed: {error}")


# Output Section
if st.session_state.roman_output:

    st.divider()

    st.markdown(
        '<p class="section-title">Roman Balochi Result</p>',
        unsafe_allow_html=True
    )

    st.caption("Your converted text is ready.")

    st.text_area(
        "Result",
        height=150,
        key="roman_output",
        label_visibility="collapsed"
    )


# Footer
st.markdown("""
<div class="footer">
    Balochi Romanisation System<br>
    Powered by Fine-Tuned ByT5-Small
</div>
""", unsafe_allow_html=True)

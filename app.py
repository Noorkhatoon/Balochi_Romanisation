import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# ---------------- PAGE CONFIGURATION ----------------

st.set_page_config(
    page_title="Balochi Romanisation System",
    layout="wide",
    initial_sidebar_state="collapsed"
)

MODEL_NAME = "noormb/Balochi_Romanisation_byt5"


# ---------------- PROFESSIONAL DESIGN ----------------

st.markdown("""
<style>

.stApp {
    background-color: #f5f7fb;
    color: #172033;
}

.block-container {
    max-width: 1050px;
    padding-top: 2rem;
    padding-bottom: 2rem;
}

/* Header */

.header {
    background: #14213d;
    padding: 35px 40px;
    border-radius: 12px;
    margin-bottom: 28px;
}

.header-label {
    color: #aebddd;
    font-size: 12px;
    font-weight: 600;
    letter-spacing: 2px;
    margin-bottom: 12px;
}

.header-title {
    color: #ffffff;
    font-size: 34px;
    font-weight: 700;
    margin: 0;
}

.header-description {
    color: #d1d9e8;
    font-size: 15px;
    margin-top: 12px;
    line-height: 1.6;
}

/* Information Cards */

.info-card {
    background: #ffffff;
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

/* Section Headings */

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

/* Input and Output Text Areas */

.stTextArea textarea {
    background-color: #ffffff !important;
    color: #000000 !important;
    -webkit-text-fill-color: #000000 !important;
    caret-color: #000000 !important;
    border: 1px solid #d5dce8 !important;
    border-radius: 9px !important;
    font-size: 17px !important;
    padding: 14px !important;
}

.stTextArea textarea:focus {
    border: 1px solid #536dfe !important;
    box-shadow: 0 0 0 1px #536dfe !important;
}

/* Placeholder */

.stTextArea textarea::placeholder {
    color: #8993a5 !important;
    -webkit-text-fill-color: #8993a5 !important;
}

/* Translate Button */

.stButton button {
    background: #263e70;
    color: #ffffff;
    border: none;
    border-radius: 8px;
    padding: 13px;
    font-size: 15px;
    font-weight: 600;
}

.stButton button:hover {
    background: #36558f;
    color: #ffffff;
    border: none;
}

/* Footer */

.footer {
    border-top: 1px solid #e0e5ed;
    text-align: center;
    padding-top: 18px;
    margin-top: 45px;
    color: #8993a5;
    font-size: 12px;
}

</style>
""", unsafe_allow_html=True)


# ---------------- LOAD HUGGING FACE MODEL ----------------

@st.cache_resource
def load_model():

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    model = AutoModelForSeq2SeqLM.from_pretrained(
        MODEL_NAME
    )

    model.to(device)
    model.eval()

    return tokenizer, model, device


# ---------------- HEADER ----------------

st.markdown("""
<div class="header">
    <div class="header-label">
        ARTIFICIAL INTELLIGENCE PROJECT
    </div>

    <h1 class="header-title">
        Balochi Romanisation System
    </h1>

    <div class="header-description">
        An AI-powered system for converting Balochi Arabic script
        into Roman Balochi using a fine-tuned ByT5 model.
    </div>
</div>
""", unsafe_allow_html=True)


# ---------------- MODEL INFORMATION ----------------

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("""
    <div class="info-card">
        <div class="info-label">MODEL ARCHITECTURE</div>
        <div class="info-value">ByT5-Small</div>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="info-card">
        <div class="info-label">SOURCE LANGUAGE</div>
        <div class="info-value">Balochi Arabic Script</div>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("""
    <div class="info-card">
        <div class="info-label">TARGET LANGUAGE</div>
        <div class="info-value">Roman Balochi</div>
    </div>
    """, unsafe_allow_html=True)


st.write("")
st.write("")


# ---------------- SESSION STATE ----------------

if "roman_result" not in st.session_state:
    st.session_state.roman_result = ""

if "last_input" not in st.session_state:
    st.session_state.last_input = ""


# ---------------- INPUT SECTION ----------------

st.markdown("""
<div class="section-title">Input Text</div>

<div class="section-description">
    Enter Balochi text in Arabic script to begin romanisation.
</div>
""", unsafe_allow_html=True)

input_text = st.text_area(
    "Source Text",
    placeholder="Enter your Balochi text here...",
    height=160,
    label_visibility="collapsed",
    key="balochi_input"
)


# ---------------- TRANSLATE BUTTON ----------------

translate = st.button(
    "Romanise Text",
    use_container_width=True
)


# ---------------- TRANSLATION PROCESS ----------------

if translate:

    if not input_text.strip():

        st.session_state.roman_result = ""
        st.session_state.last_input = ""

        st.warning("Please enter Balochi text before continuing.")

    else:

        try:

            with st.spinner("Processing your text..."):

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

                st.session_state.roman_result = result
                st.session_state.last_input = input_text

        except Exception as error:

            st.session_state.roman_result = ""

            st.error(
                f"Unable to process the text: {error}"
            )


# ---------------- OUTPUT SECTION ----------------

if st.session_state.roman_result:

    st.write("")

    st.markdown("""
    <div class="section-title">
        Romanisation Result
    </div>

    <div class="section-description">
        Your converted Roman Balochi text is displayed below.
        You can select and copy the output.
    </div>
    """, unsafe_allow_html=True)

    st.text_area(
        "Roman Balochi Output",
        value=st.session_state.roman_result,
        height=160,
        disabled=False,
        label_visibility="collapsed",
        key="roman_output"
    )

    st.success("Romanisation completed successfully.")


# ---------------- FOOTER ----------------

st.markdown("""
<div class="footer">
    <p>Balochi Romanisation System</p>
    <p>Powered by Fine-Tuned ByT5-Small</p>
</div>
""", unsafe_allow_html=True)

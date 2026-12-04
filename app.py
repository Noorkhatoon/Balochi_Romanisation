import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Balochi Romanisation AI",
    page_icon="🌐",
    layout="wide"
)

MODEL_NAME = "noormb/Balochi_Romanisation_byt5"

# ==================================================
# CUSTOM CSS DESIGN
# ==================================================

st.markdown("""
<style>

/* Main Background */
.stApp {
    background: linear-gradient(135deg, #080d1b, #11152b, #17102e);
    color: #ffffff;
}

header[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    padding-top: 2rem;
    max-width: 1250px;
}

/* Main Header */
.hero {
    text-align: center;
    padding: 40px 15px;
    border: 1px solid #34305b;
    border-radius: 22px;
    background: linear-gradient(120deg, #171d3b, #28194b);
    margin-bottom: 30px;
}

.hero h1 {
    color: #ffffff;
    font-size: 42px;
    font-weight: 800;
    margin-bottom: 8px;
}

.hero p {
    color: #c3c5df;
    font-size: 16px;
}

.tag {
    color: #c4a5ff;
    letter-spacing: 3px;
    font-size: 12px;
    font-weight: bold;
}

/* Information Cards */
.info-card {
    background: #171d33;
    border: 1px solid #343b5c;
    padding: 20px;
    border-radius: 14px;
    text-align: center;
    transition: 0.3s;
}

.info-card:hover {
    border-color: #a044ff;
    transform: translateY(-3px);
}

.info-card h4 {
    color: #bba0ff;
    margin-bottom: 8px;
}

.info-card p {
    color: #ffffff;
    font-size: 15px;
}

/* Input and Output Panels */
.panel {
    background: #171d33;
    border: 1px solid #343b5c;
    border-radius: 16px;
    padding: 20px;
    margin-bottom: 12px;
}

.panel h3 {
    color: #d7c5ff;
    margin-top: 0;
}

.panel p {
    color: #aeb5d0;
    font-size: 14px;
}

/* Text Areas */
.stTextArea textarea {
    background-color: #10172a !important;
    color: #ffffff !important;
    border: 1px solid #41466b !important;
    border-radius: 12px !important;
    font-size: 16px !important;
    caret-color: #a044ff !important;
}

.stTextArea textarea:focus {
    border: 1px solid #a044ff !important;
    box-shadow: 0 0 0 1px #a044ff !important;
}

/* Buttons */
.stButton button {
    background: linear-gradient(90deg, #7447e8, #a044ff);
    color: white;
    border: none;
    border-radius: 12px;
    font-weight: bold;
    padding: 12px 25px;
    transition: 0.3s;
}

.stButton button:hover {
    background: linear-gradient(90deg, #8b5cf6, #bd65ff);
    color: white;
    border: none;
}

/* Download Button */
.stDownloadButton button {
    background: linear-gradient(90deg, #7447e8, #a044ff);
    color: white;
    border: none;
    border-radius: 12px;
    font-weight: bold;
}

.stDownloadButton button:hover {
    color: white;
    border: none;
}

/* Footer */
.footer {
    text-align: center;
    color: #858ba9;
    padding: 30px 0 10px;
    font-size: 13px;
}

</style>
""", unsafe_allow_html=True)


# ==================================================
# LOAD HUGGING FACE MODEL
# ==================================================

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


# ==================================================
# HEADER SECTION
# ==================================================

st.markdown("""
<div class="hero">

    <div class="tag">
        LANGUAGE TECHNOLOGY • AI POWERED
    </div>

    <h1>🌐 BALOCHI ROMANISATION AI</h1>

    <p>
        Transform Balochi Arabic Script into Roman Balochi
        with Artificial Intelligence.
    </p>

</div>
""", unsafe_allow_html=True)


# ==================================================
# MODEL INFORMATION
# ==================================================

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
        <h4>CONVERSION</h4>
        <p>Arabic Script → Roman Script</p>
    </div>
    """, unsafe_allow_html=True)


st.write("")
st.write("")


# ==================================================
# INPUT AND OUTPUT SECTION
# ==================================================

left, right = st.columns(2, gap="large")


# Initialize output
if "roman_result" not in st.session_state:
    st.session_state.roman_result = ""


with left:

    st.markdown("""
    <div class="panel">
        <h3>📝 Arabic Balochi Input</h3>
        <p>Enter your Balochi text in Arabic script.</p>
    </div>
    """, unsafe_allow_html=True)

    input_text = st.text_area(
        "Input Text",
        placeholder="Enter Balochi text here...",
        height=230,
        label_visibility="collapsed",
        key="input_text"
    )

    st.caption("Enter the text you want to convert.")


with right:

    st.markdown("""
    <div class="panel">
        <h3>✨ Roman Balochi Output</h3>
        <p>Your converted text will appear here.</p>
    </div>
    """, unsafe_allow_html=True)

    st.text_area(
        "Output Text",
        value=st.session_state.roman_result,
        height=230,
        disabled=True,
        label_visibility="collapsed"
    )

    st.caption("Your AI-generated Roman Balochi result.")


# ==================================================
# TRANSLATION BUTTON
# ==================================================

st.write("")

button_col1, button_col2, button_col3 = st.columns([1, 2, 1])

with button_col2:

    translate = st.button(
        "✨  TRANSLATE TEXT",
        use_container_width=True
    )


if translate:

    if not input_text.strip():

        st.warning(
            "Please enter Balochi text before translating."
        )

    else:

        try:

            with st.spinner("AI is processing your text..."):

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

            st.success(
                "Romanisation completed successfully!"
            )

            st.rerun()

        except Exception as e:

            st.error(
                f"An error occurred: {e}"
            )


# ==================================================
# DOWNLOAD RESULT
# ==================================================

if st.session_state.roman_result:

    st.write("")

    st.markdown("### 📄 Export Your Result")

    st.download_button(
        label="⬇️ DOWNLOAD ROMAN BALOCHI TEXT",
        data=st.session_state.roman_result,
        file_name="roman_balochi.txt",
        mime="text/plain",
        use_container_width=True
    )


# ==================================================
# FOOTER
# ==================================================

st.markdown("""
<div class="footer">

    <p>
        Powered by ByT5-Small | Balochi Romanisation AI
    </p>

    <p>
        AI Research & Language Technology Project
    </p>

</div>
""", unsafe_allow_html=True)

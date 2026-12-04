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
    background: linear-gradient(135deg, #080d1b, #11152b, #17102e);
    color: white;
}

.block-container {
    max-width: 1250px;
    padding-top: 2rem;
}

.hero {
    text-align: center;
    padding: 40px 15px;
    border: 1px solid #494078;
    border-radius: 22px;
    background: linear-gradient(120deg, #171d3b, #35205a);
    margin-bottom: 30px;
}

.hero h1 {
    color: white;
    font-size: 40px;
    font-weight: 800;
}

.hero p {
    color: #d0c9e8;
    font-size: 16px;
}

.tag {
    color: #c4a5ff;
    letter-spacing: 3px;
    font-size: 12px;
    font-weight: bold;
}

.info-card {
    background: #171d33;
    border: 1px solid #41466b;
    padding: 20px;
    border-radius: 14px;
    text-align: center;
}

.info-card h4 {
    color: #bba0ff;
}

.info-card p {
    color: white;
    font-size: 15px;
}

.panel {
    background: #171d33;
    border: 1px solid #41466b;
    border-radius: 16px;
    padding: 18px;
    margin-bottom: 12px;
}

.panel h3 {
    color: #d7c5ff;
}

.panel p {
    color: #aeb5d0;
    font-size: 14px;
}

.stTextArea textarea {
    background-color: #10172a !important;
    color: white !important;
    border: 1px solid #555078 !important;
    border-radius: 12px !important;
    font-size: 16px !important;
    caret-color: #a044ff !important;
}

.stTextArea textarea:focus {
    border: 1px solid #a044ff !important;
    box-shadow: 0 0 0 1px #a044ff !important;
}

.stButton button,
.stDownloadButton button {
    background: linear-gradient(90deg, #7447e8, #a044ff);
    color: white;
    border: none;
    border-radius: 12px;
    font-weight: bold;
    padding: 12px;
}

.stButton button:hover,
.stDownloadButton button:hover {
    background: linear-gradient(90deg, #8b5cf6, #bd65ff);
    color: white;
}

.footer {
    text-align: center;
    color: #858ba9;
    padding: 30px 0 10px;
    font-size: 13px;
}
</style>
""", unsafe_allow_html=True)


# Load Hugging Face Model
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
    <div class="tag">LANGUAGE TECHNOLOGY • AI POWERED</div>
    <h1>🌐 BALOCHI ROMANISATION AI</h1>
    <p>Transform Balochi Arabic Script into Roman Balochi with Artificial Intelligence.</p>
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
        <h4>CONVERSION</h4>
        <p>Arabic Script → Roman Script</p>
    </div>
    """, unsafe_allow_html=True)


# Initialize Output
if "roman_result" not in st.session_state:
    st.session_state.roman_result = ""


# Input and Output Panels
left, right = st.columns(2, gap="large")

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
        label_visibility="collapsed"
    )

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


# Translation Button
st.write("")

col1, col2, col3 = st.columns([1, 2, 1])

with col2:
    translate = st.button(
        "✨ TRANSLATE TEXT",
        use_container_width=True
    )

if translate:
    if not input_text.strip():
        st.warning("Please enter Balochi text before translating.")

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

                st.session_state.roman_result = tokenizer.decode(
                    outputs[0],
                    skip_special_tokens=True
                )

            st.success("Romanisation completed successfully!")
            st.rerun()

        except Exception as e:
            st.error(f"An error occurred: {e}")


# Download Result
if st.session_state.roman_result:
    st.write("")
    st.markdown("### Download Your Result")

    st.download_button(
        label="⬇️ DOWNLOAD ROMAN BALOCHI TEXT",
        data=st.session_state.roman_result,
        file_name="roman_balochi.txt",
        mime="text/plain",
        use_container_width=True
    )


# Footer
st.markdown("""
<div class="footer">
    <p>Powered by ByT5-Small | Balochi Romanisation AI</p>
    <p>AI Research & Language Technology Project</p>
</div>
""", unsafe_allow_html=True)

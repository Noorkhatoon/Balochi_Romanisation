import streamlit as st
import torch
import re
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# Page Configuration
st.set_page_config(
    page_title="Balochi Romanisation System",
    layout="centered",
    initial_sidebar_state="collapsed"
)

MODEL_NAME = "noormb/Balochi_Romanisation_byt5"

# Professional White Theme
st.markdown("""
<style>
    .stApp {
        background: #ffffff;
    }

    h1, h2, h3, p, label {
        color: #000000 !important;
    }

    .main-title {
        color: #000000 !important;
        text-align: center;
        font-size: 36px;
        font-weight: 750;
        margin-top: 15px;
    }

    .subtitle {
        text-align: center;
        color: #444444 !important;
        font-size: 16px;
        margin-bottom: 25px;
    }

    .section-title {
        color: #000000 !important;
        font-size: 21px;
        font-weight: 650;
        margin-top: 20px;
    }

    .result-title {
        color: #ffffff !important;
        font-size: 21px;
        font-weight: 650;
        margin-top: 20px;
    }

    .stTextArea textarea {
        background: #ffffff !important;
        color: #000000 !important;
        -webkit-text-fill-color: #000000 !important;
        caret-color: #000000 !important;
        border: 1px solid #cbd5e1 !important;
        border-radius: 10px !important;
        font-size: 16px !important;
    }

    .stTextArea textarea::placeholder {
        color: #777777 !important;
        -webkit-text-fill-color: #777777 !important;
    }

    /* Romanise Text Button */
    .stButton button {
        background: #1f3a5f !important;
        color: #ffffff !important;
        -webkit-text-fill-color: #ffffff !important;
        border: none !important;
        border-radius: 9px !important;
        height: 46px;
        font-size: 16px;
        font-weight: 600;
    }

    .stButton button:hover {
        background: #294d78 !important;
        color: #ffffff !important;
        -webkit-text-fill-color: #ffffff !important;
    }

    .footer {
        text-align: center;
        color: #666666 !important;
        font-size: 13px;
        margin-top: 30px;
        padding: 15px;
        border-top: 1px solid #eeeeee;
    }
</style>
""", unsafe_allow_html=True)


# Load Fine-Tuned Model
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


# Split Long Text into Smaller Chunks
def split_text(text, tokenizer, max_tokens=100):

    sentences = re.split(r'(?<=[.!?؟۔])\s+', text.strip())

    chunks = []
    current_chunk = []

    for sentence in sentences:

        if not sentence.strip():
            continue

        candidate = " ".join(current_chunk + [sentence])

        token_count = len(
            tokenizer(
                candidate,
                add_special_tokens=True,
                truncation=False
            )["input_ids"]
        )

        if token_count <= max_tokens:
            current_chunk.append(sentence)

        else:
            if current_chunk:
                chunks.append(" ".join(current_chunk))

            current_chunk = [sentence]

    if current_chunk:
        chunks.append(" ".join(current_chunk))

    return chunks


# Translate Multiple Chunks
def translate_text(text, tokenizer, model, device):

    chunks = split_text(text, tokenizer)

    translated_chunks = []

    for chunk in chunks:

        inputs = tokenizer(
            chunk,
            return_tensors="pt",
            max_length=128,
            truncation=True
        ).to(device)

        with torch.inference_mode():

            outputs = model.generate(
                **inputs,
                max_new_tokens=128,
                num_beams=4
            )

        result = tokenizer.decode(
            outputs[0],
            skip_special_tokens=True
        )

        translated_chunks.append(result)

    return " ".join(translated_chunks)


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

st.caption("Enter or paste multiple Balochi sentences in Arabic script.")

input_text = st.text_area(
    "Source",
    placeholder="Enter your Balochi text here...",
    height=250,
    label_visibility="collapsed"
)


# Initialize Output
if "roman_result" not in st.session_state:
    st.session_state.roman_result = ""


# Convert Button
if st.button("Romanise Text", use_container_width=True):

    if not input_text.strip():

        st.session_state.roman_result = ""
        st.warning("Please enter Balochi text first.")

    else:

        try:

            with st.spinner("Loading model and converting your text..."):

                tokenizer, model, device = load_model()

                result = translate_text(
                    input_text,
                    tokenizer,
                    model,
                    device
                )

                st.session_state.roman_result = result

        except Exception as error:

            st.error(f"Translation failed: {error}")


# Output Section
if st.session_state.roman_result:

    st.divider()

    st.markdown(
        '<p class="result-title">Roman Balochi Result</p>',
        unsafe_allow_html=True
    )

    st.caption("Your converted text is ready. You can edit or copy it.")

    if "roman_output" not in st.session_state:
        st.session_state.roman_output = st.session_state.roman_result

    if st.session_state.get("last_result") != st.session_state.roman_result:
        st.session_state.roman_output = st.session_state.roman_result
        st.session_state.last_result = st.session_state.roman_result

    st.text_area(
        "Result",
        height=250,
        key="roman_output",
        label_visibility="collapsed"
    )

    # Copy Result Button
    copy_text = st.session_state.roman_output

    st.components.v1.html(
        f"""
        <button id="copyButton"
        style="
            width:100%;
            padding:12px;
            background:#1f3a5f;
            color:white;
            border:none;
            border-radius:9px;
            font-size:16px;
            font-weight:600;
            cursor:pointer;">
            Copy Result
        </button>

        <script>
        const button = document.getElementById("copyButton");

        button.addEventListener("click", async function() {{
            try {{
                await navigator.clipboard.writeText({copy_text!r});
                button.innerText = "Copied Successfully";
            }} catch (error) {{
                button.innerText = "Copy unavailable - select text manually";
            }}
        }});
        </script>
        """,
        height=55
    )


# Footer
st.markdown("""
<div class="footer">
    Balochi Romanisation System<br>
    Powered by Fine-Tuned ByT5-Small
</div>
""", unsafe_allow_html=True)

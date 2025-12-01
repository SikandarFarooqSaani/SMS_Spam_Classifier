import streamlit as st
import pickle
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
import time

# 1. Page Configuration (Must be the first Streamlit command)
st.set_page_config(
    page_title="SMS Spam Detector",
    page_icon="📩",
    layout="centered",
    initial_sidebar_state="expanded"
)

# 2. Custom CSS for styling
st.markdown("""
    <style>
    .main {
        background-color: #f5f7f9;
    }
    .stTextArea textarea {
        background-color: #ffffff;
        color: #333333;
        border-radius: 10px;
        border: 1px solid #e0e0e0;
    }
    .stButton>button {
        background-color: #4CAF50;
        color: white;
        border-radius: 20px;
        width: 100%;
        height: 50px;
        font-weight: bold;
        border: none;
        box-shadow: 0px 4px 6px rgba(0,0,0,0.1);
        transition: all 0.3s ease;
    }
    .stButton>button:hover {
        background-color: #45a049;
        transform: translateY(-2px);
        box-shadow: 0px 6px 8px rgba(0,0,0,0.15);
    }
    .result-box {
        padding: 20px;
        border-radius: 10px;
        text-align: center;
        margin-top: 20px;
        font-size: 24px;
        font-weight: bold;
    }
    .spam-result {
        background-color: #ffdddd;
        color: #d8000c;
        border: 1px solid #d8000c;
    }
    .ham-result {
        background-color: #ddffdd;
        color: #4CAF50;
        border: 1px solid #4CAF50;
    }
    </style>
""", unsafe_allow_html=True)


# 3. Load NLTK Resources (Cached to prevent re-downloading)
@st.cache_resource
def load_nltk_resources():
    nltk.download('punkt')
    nltk.download('punkt_tab')
    nltk.download('stopwords')


load_nltk_resources()

# Initialize Stemmer
ps = PorterStemmer()


# 4. Preprocessing Function
def transform_text(text):
    text = text.lower()
    text = nltk.word_tokenize(text)

    y = []
    for i in text:
        if i.isalnum():
            y.append(i)

    text = y[:]
    y.clear()

    for i in text:
        if i not in stopwords.words('english') and i not in string.punctuation:
            y.append(i)

    text = y[:]
    y.clear()

    for i in text:
        y.append(ps.stem(i))

    return " ".join(y)


# 5. Load Models (Cached for performance)
@st.cache_resource
def load_model_and_vectorizer():
    try:
        tfidf = pickle.load(open('vectorizer.pkl', 'rb'))
        model = pickle.load(open('model.pkl', 'rb'))
        return tfidf, model
    except FileNotFoundError:
        st.error("Error: model.pkl or vectorizer.pkl not found. Please ensure these files are in the same directory.")
        return None, None


tfidf, model = load_model_and_vectorizer()

# --- SIDEBAR ---
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/2913/2913990.png", width=100)
    st.title("Spam Detector")
    st.markdown("---")
    st.markdown("""
    **How it works:**
    1. Paste your SMS or Email.
    2. Click 'Analyze'.
    3. Our AI model detects if it's spam.
    """)
    st.markdown("---")
    st.info("Built with Streamlit & Python")

# --- MAIN PAGE ---
st.title("📩 SMS/Email Spam Classifier")
st.markdown("### Protect your inbox from unwanted messages")
st.markdown("Enter the content of the message below to check if it's **Spam** or **Safe (Ham)**.")

input_sms = st.text_area("Message Content", height=150, placeholder="Type or paste your message here...")

if st.button('Analyze Message'):
    if not input_sms.strip():
        st.warning("Please enter a message to analyze.")
    elif tfidf is None or model is None:
        st.error("Model files are missing.")
    else:
        # Progress bar animation for effect
        with st.spinner('Analyzing patterns...'):
            time.sleep(1)  # Simulating processing time for better UX

            # 1. Preprocess
            transformed_sms = transform_text(input_sms)

            # 2. Vectorize
            vect_inp = tfidf.transform([transformed_sms])

            # 3. Predict
            prediction = model.predict(vect_inp)[0]

            # Optional: If your model supports probability, you can uncomment below
            # proba = model.predict_proba(vect_inp)[0]

        # 4. Display Results
        if prediction == 1:
            st.markdown('<div class="result-box spam-result">🚨 SPAM DETECTED</div>', unsafe_allow_html=True)
            st.markdown("This message looks suspicious. Be careful clicking links!")
        else:
            st.markdown('<div class="result-box ham-result">✅ NOT SPAM (HAM)</div>', unsafe_allow_html=True)
            st.markdown("This message appears to be safe.")
            st.balloons()
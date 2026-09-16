# streamlit_app.py
import streamlit as st
import torch
import sys
import os
import pickle
from PIL import Image

# --- Critical: PyTorch + Streamlit compatibility workaround ---
# This must be set before any other torch imports to prevent the
# "RuntimeError: no running event loop" crash on app startup.
torch.classes.__path__ = []

# Add the directory to path so your modules can be imported
sys.path.insert(0, os.path.dirname(__file__))

# --- Load your custom modules ---
from inference import MMModel, predict, creative_critique, occlusion_heatmap
from llm_layer import llm_critique, run_agent

# --- Page Configuration ---
st.set_page_config(
    layout="wide",
    page_title="Ad Creative Intelligence Platform",
    page_icon="🎯"
)

st.title("🎯 Ad Creative Intelligence Platform")
st.markdown("Predict classified-ad performance. Explain it. Optimize it.")

# --- Model Loading (Cached) ---
# st.cache_resource ensures the model is loaded only ONCE per server session,
# not on every user interaction. This is essential for performance.
@st.cache_resource(show_spinner=False)
def load_my_model():
    """Load model, encoders, and scaler. Cached to avoid reloading."""
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    with open('preprocess.pkl', 'rb') as f:
        cfg = pickle.load(f)
    
    cat_dims = [len(cfg['cat_encoders'][c].classes_) for c in cfg['cat_cols']]
    
    model = MMModel(cat_dims).to(DEVICE)
    model.load_state_dict(torch.load('mm_full.pth', map_location=DEVICE))
    model.eval()
    
    return model, cfg, DEVICE

# Load everything once
MODEL, CFG, DEVICE = load_my_model()
CAT_ENCODERS = CFG['cat_encoders']
SCALER = CFG['scaler']

# --- API Key Management ---
# On Hugging Face Spaces, secrets are available via st.secrets
# On local development, they can be set as environment variables
def get_api_key(key_name):
    try:
        return st.secrets[key_name]
    except Exception:
        return os.environ.get(key_name)

# Set the Groq API key for llm_layer to use
if "GROQ_API_KEY" not in os.environ:
    key = get_api_key("GROQ_API_KEY")
    if key:
        os.environ["GROQ_API_KEY"] = key

# --- UI Layout ---
col1, col2 = st.columns([1, 1])

with col1:
    st.header("Ad Input")
    
    image_file = st.file_uploader("Upload Ad Image", type=["jpg", "jpeg", "png"])
    
    title = st.text_input("Title", value="Продаю машину")
    desc = st.text_area("Description", value="Хорошая", height=80)
    
    st.subheader("Metadata")
    region = st.text_input("Region", value="Москва")
    city = st.text_input("City", value="Москва")
    pcat = st.text_input("Parent category", value="Транспорт")
    cat = st.text_input("Category", value="Автомобили")
    p1 = st.text_input("param_1", value="ВАЗ")
    p2 = st.text_input("param_2", value="2114")
    p3 = st.text_input("param_3", value="2010")
    user_type = st.text_input("user_type", value="Private")
    price = st.number_input("Price (RUB)", value=250000, step=1000)
    seq = st.number_input("Item seq number", value=4, step=1)

with col2:
    st.header("Results")
    
    if st.button("🚀 Predict + Explain", type="primary", use_container_width=True):
        if image_file is None:
            st.error("Please upload an image first.")
        else:
            image = Image.open(image_file).convert("RGB")
            
            # --- Prediction ---
            with st.spinner("Running multimodal inference..."):
                prob = predict(
                    MODEL, image, title, desc, region, city, pcat, cat,
                    p1, p2, p3, user_type, price, seq, CAT_ENCODERS, SCALER
                )
            
            st.metric("Predicted Deal Probability", f"{prob*100:.2f}%")
            
            # --- Rule-based critique ---
            with st.expander("📋 Rule-based critique (instant)"):
                st.text(creative_critique(prob, title, desc, price))
            
            # --- LLM critique ---
            with st.spinner("Generating LLM critique..."):
                try:
                    llm_txt = llm_critique(prob, title, desc, price, cat, region)
                    st.subheader("🧠 LLM Critique")
                    st.markdown(llm_txt)
                except Exception as e:
                    st.warning(f"LLM critique unavailable: {str(e)[:100]}")
            
            # --- Occlusion Heatmap ---
            with st.spinner("Generating occlusion heatmap..."):
                def pred_fn(pil_img):
                    return predict(MODEL, pil_img, title, desc, region, city, pcat, cat,
                                   p1, p2, p3, user_type, price, seq, CAT_ENCODERS, SCALER)
                
                _, overlay, _ = occlusion_heatmap(MODEL, image, pred_fn, patch=64, stride=64)
                st.subheader("🔥 Occlusion Heatmap")
                st.image(overlay, use_container_width=True)
    
    st.divider()
    
    if st.button("🤖 Auto-optimize (Agentic)", type="secondary", use_container_width=True):
        if image_file is None:
            st.error("Please upload an image first.")
        else:
            image = Image.open(image_file).convert("RGB")
            
            with st.spinner("Running agentic optimization (this takes ~30s)..."):
                def predict_fn(new_title, new_desc, new_price):
                    return predict(MODEL, image, new_title, new_desc, region, city, pcat, cat,
                                   p1, p2, p3, user_type, new_price, seq, CAT_ENCODERS, SCALER)
                
                try:
                    result = run_agent(
                        initial_state={
                            'title': title, 'description': desc,
                            'price': price, 'category': cat, 'region': region
                        },
                        predict_fn=predict_fn,
                        max_iters=3,
                        threshold=0.001,
                    )
                    
                    delta = (result['final_score'] - result['initial_score']) * 100
                    
                    st.subheader("🤖 Agentic Optimization Results")
                    st.metric(
                        "Score Improvement",
                        f"{result['final_score']*100:.2f}%",
                        delta=f"{delta:+.2f} pp"
                    )
                    
                    st.markdown(f"**Winner:** `{result['history'][-1].get('action', 'N/A')}`")
                    st.markdown(f"**Price:** {price:,} → {result['final_price']:,} RUB")
                    
                    st.text_area("Improved title", result['final_title'], height=60)
                    st.text_area("Improved description", result['final_description'], height=120)
                    
                    with st.expander("Agent Explanation"):
                        st.markdown(result['explanation'])
                        
                except Exception as e:
                    st.error(f"Agent failed: {str(e)[:200]}")

# --- Sidebar ---
st.sidebar.header("About")
st.sidebar.markdown("""
**Model:** Tabular + MiniLM text + CLIP image → fused regression head (RMSE 0.2294).

**Explainability:** Occlusion sensitivity heatmaps + LLM critiques.

**Agentic layer:** LLM rewrites + price cuts → model evaluates → keep best.
""")
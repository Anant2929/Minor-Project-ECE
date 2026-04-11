import streamlit as st
import cv2
import numpy as np
import plotly.graph_objects as go

# Import our engines
from src.dct_engine import DCTCompressor
from src.pca_engine import PCACompressor
from src.ae_engine import AutoencoderCompressor
from src.metrics import calculate_psnr, calculate_mse, get_size_format

# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="Image Compression System", 
    page_icon="🖼️", 
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- CACHE THE AI MODEL ---
@st.cache_resource
def load_autoencoder():
    return AutoencoderCompressor()

# --- TITLE & HEADER ---
st.title("🖼️ Advanced Image Compression System")
st.markdown("""
**Topic:** Minor Project for ECE | **Objective:** Compare Mathematics (DCT), Classical ML (PCA), and Deep Learning (Autoencoder).
""")
st.markdown("---")

# --- SIDEBAR (Controls) ---
st.sidebar.header("🔧 Settings")
method = st.sidebar.radio("Choose Method:", (
    "DCT (Discrete Cosine Transform)", 
    "PCA (Principal Component Analysis)", 
    "Autoencoder (Deep Learning)"
))

show_untrained = False
if method == "Autoencoder (Deep Learning)":
    st.sidebar.markdown("---")
    show_untrained = st.sidebar.checkbox("🧠 Prove ML Training (Show Untrained)")

# --- FILE UPLOAD ---
uploaded_file = st.sidebar.file_uploader("Upload an Image", type=['jpg', 'png', 'jpeg'])

if uploaded_file is not None:
    # 1. Read Image
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    original_image = cv2.imdecode(file_bytes, 1) 
    original_rgb = cv2.cvtColor(original_image, cv2.COLOR_BGR2RGB)
    
    original_size_bytes = len(file_bytes)
    h, w, c = original_image.shape

    # 2. COMPRESSION LOGIC
    compressed_image = None
    untrained_image = None 
    compressed_size_bytes = 0 
    
    if method == "DCT (Discrete Cosine Transform)":
        quality = st.sidebar.slider("Quality (Keep % Coefficients)", 1, 100, 20)
        h_new = (h // 8) * 8
        w_new = (w // 8) * 8
        original_image = cv2.resize(original_image, (w_new, h_new))
        original_rgb = cv2.resize(original_rgb, (w_new, h_new))
        
        dct_engine = DCTCompressor()
        compressed_data = dct_engine.compress(original_image, keep_percentage=quality)
        compressed_image = dct_engine.decompress(compressed_data)
        compressed_size_bytes = int(original_size_bytes * (quality / 100) * 1.1)

    elif method == "PCA (Principal Component Analysis)":
        max_components = min(h, w)
        n_components = st.sidebar.slider("Number of Components", 1, max_components, 50)
        pca_engine = PCACompressor()
        compressed_image = pca_engine.process_image(original_image, n_components_req=n_components)
        compressed_size_bytes = int(original_size_bytes * (n_components / max_components))

    elif method == "Autoencoder (Deep Learning)":
        ae_engine = load_autoencoder()
        
        with st.spinner('✨ Smart AI is compressing and reconstructing...'):
            compressed_image, comp_ratio = ae_engine.process_image(original_image)
        compressed_size_bytes = int(original_size_bytes / comp_ratio)

        if show_untrained:
            with st.spinner('🤖 Dumb AI (Untrained) is trying its best...'):
                untrained_image, _ = ae_engine.process_image(original_image, use_untrained=True)

    compressed_size_bytes = max(1, min(compressed_size_bytes, original_size_bytes))

    # 3. SHOW RESULTS (NEAT & CLEAN UI)
    if compressed_image is not None:
        compressed_rgb = cv2.cvtColor(compressed_image, cv2.COLOR_BGR2RGB)
        
        if original_rgb.shape != compressed_rgb.shape:
            original_rgb_metrics = cv2.resize(original_rgb, (compressed_rgb.shape[1], compressed_rgb.shape[0]))
        else:
            original_rgb_metrics = original_rgb

        psnr_value = calculate_psnr(original_rgb_metrics, compressed_rgb)
        mse_value = calculate_mse(original_rgb_metrics, compressed_rgb)
        comp_ratio = round(original_size_bytes / compressed_size_bytes, 1)

        # Main Comparison (Two Columns)
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("📸 Original Image")
            st.image(original_rgb_metrics, width="stretch")
            st.caption(f"Dimensions: {w}x{h} | Size: {get_size_format(original_size_bytes)}")
            
        with col2:
            st.subheader(f"✨ Compressed Image ({method.split()[0]})")
            st.image(compressed_rgb, width="stretch")
            st.caption(f"Dimensions: {compressed_rgb.shape[1]}x{compressed_rgb.shape[0]} | Simulated Size: {get_size_format(compressed_size_bytes)}")

        # Untrained AI Proof Layout (Three Columns)
        if show_untrained and untrained_image is not None:
            st.markdown("---")
            st.subheader("🚨 Proof of Machine Learning: Training Impact")
            st.write("An untrained Neural Network has random weights in its filters. It just spits out mathematical garbage. 50 Epochs of training fixed this!")
            
            untrained_rgb = cv2.cvtColor(untrained_image, cv2.COLOR_BGR2RGB)
            ucol1, ucol2, ucol3 = st.columns(3)
            with ucol1:
                st.image(original_rgb_metrics, caption="1. Original Target", width="stretch")
            with ucol2:
                st.image(untrained_rgb, caption="2. Untrained Output (Noise)", width="stretch")
            with ucol3:
                st.image(compressed_rgb, caption="3. Trained Output (50 Epochs)", width="stretch")

        # 4. METRICS ROW
        st.markdown("---")
        st.subheader("⚙️ Compression Analytics")
        mcol1, mcol2, mcol3, mcol4, mcol5 = st.columns(5)
        mcol1.metric("PSNR (Quality)", f"{psnr_value} dB")
        mcol2.metric("MSE (Error)", mse_value)
        mcol3.metric("Compression Ratio", f"{comp_ratio}:1")
        mcol4.metric("Original Size", get_size_format(original_size_bytes))
        mcol5.metric("Compressed Size", get_size_format(compressed_size_bytes))

        # Download Button
        st.markdown("<br>", unsafe_allow_html=True)
        download_bgr = cv2.cvtColor(compressed_rgb, cv2.COLOR_RGB2BGR)
        is_success, buffer = cv2.imencode(".jpg", download_bgr)
        if is_success:
            st.download_button(
                label="📥 Download Compressed Image",
                data=buffer.tobytes(),
                file_name=f"compressed_{method.split()[0]}.jpg",
                mime="image/jpeg",
                width="stretch"
            )

        # 5. PLOTLY GRAPH
        st.markdown("---")
        st.subheader("📊 Visual Pixel Intensity Analysis")
        st.write("This histogram shows data retention. High overlap between Original (Blue) and Compressed (Orange) means less data loss.")
        
        orig_flat = original_rgb_metrics.flatten()
        comp_flat = compressed_rgb.flatten()
        
        fig = go.Figure()
        fig.add_trace(go.Histogram(x=orig_flat, name='Original Image', opacity=0.6, marker_color='dodgerblue'))
        fig.add_trace(go.Histogram(x=comp_flat, name='Compressed Image', opacity=0.6, marker_color='darkorange'))
        fig.update_layout(barmode='overlay', xaxis_title_text='Pixel Intensity (0 to 255)', yaxis_title_text='Number of Pixels', margin=dict(t=20, b=20, l=0, r=0))
        st.plotly_chart(fig, width="stretch")

else:
    st.info("👈 Please upload an image from the sidebar to start the compression engine.")
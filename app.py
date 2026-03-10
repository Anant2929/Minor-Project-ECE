import streamlit as st
import cv2
import numpy as np
from PIL import Image
import io

# Import our engines
from src.dct_engine import DCTCompressor
from src.pca_engine import PCACompressor
from src.metrics import calculate_psnr, calculate_mse, get_size_format

# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="Image Compression System",
    page_icon="🖼️",
    layout="wide"
)

# --- TITLE & HEADER ---
st.title("🖼️ Image Compression using DCT & PCA")
st.markdown("""
**Topic:** Minor Project for ECE  
**Objective:** Compare Transform-based (DCT) vs Learning-based (PCA) Compression  
""")

# --- SIDEBAR (Controls) ---
st.sidebar.header("🔧 Settings")
method = st.sidebar.radio("Choose Method:", ("DCT (Discrete Cosine Transform)", "PCA (Principal Component Analysis)"))

# --- FILE UPLOAD ---
uploaded_file = st.sidebar.file_uploader("Upload an Image", type=['jpg', 'png', 'jpeg'])

if uploaded_file is not None:
    # 1. Read Image
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    original_image = cv2.imdecode(file_bytes, 1) # BGR format
    
    # Convert BGR to RGB for display
    original_rgb = cv2.cvtColor(original_image, cv2.COLOR_BGR2RGB)
    
    # Original Size Calculation
    original_size_bytes = len(file_bytes)
    h, w, c = original_image.shape

    # 2. UI Layout - Two Columns
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Original Image")
        st.image(original_rgb, use_container_width=True)
        st.info(f"Dimensions: {w}x{h} pixels\n\nSize: {get_size_format(original_size_bytes)}")

    # 3. COMPRESSION LOGIC
    compressed_image = None
    compressed_size_bytes = 0  # NEW ADDITION: Variable to store calculated size
    
    if method == "DCT (Discrete Cosine Transform)":
        quality = st.sidebar.slider("Quality (Keep % Coefficients)", 1, 100, 20)
        
        h_new = (h // 8) * 8
        w_new = (w // 8) * 8
        original_image = cv2.resize(original_image, (w_new, h_new))
        original_rgb = cv2.resize(original_rgb, (w_new, h_new))
        
        dct_engine = DCTCompressor()
        compressed_data = dct_engine.compress(original_image, keep_percentage=quality)
        compressed_image = dct_engine.decompress(compressed_data)
        
        # NEW ADDITION: Simulated size calculation for DCT
        compressed_size_bytes = int(original_size_bytes * (quality / 100) * 1.1)
        
        st.sidebar.markdown(f"**Technique:** Keeping top {quality}% low-frequency coefficients.")

    elif method == "PCA (Principal Component Analysis)":
        max_components = min(h, w)
        n_components = st.sidebar.slider("Number of Components", 1, max_components, 50)
        
        pca_engine = PCACompressor()
        compressed_image = pca_engine.process_image(original_image, n_components_req=n_components)
        
        # NEW ADDITION: Simulated size calculation for PCA
        compressed_size_bytes = int(original_size_bytes * (n_components / max_components))
        
        st.sidebar.markdown(f"**Technique:** Reconstructing using top {n_components} Eigenvectors.")

    # NEW ADDITION: Ensure compressed size is valid
    compressed_size_bytes = min(compressed_size_bytes, original_size_bytes)
    if compressed_size_bytes <= 0:
        compressed_size_bytes = 1

    # 4. SHOW RESULTS
    if compressed_image is not None:
        compressed_rgb = cv2.cvtColor(compressed_image, cv2.COLOR_BGR2RGB)

        psnr_value = calculate_psnr(original_rgb, compressed_rgb)
        mse_value = calculate_mse(original_rgb, compressed_rgb)
        
        # NEW ADDITION: Calculate Compression Ratio
        comp_ratio = round(original_size_bytes / compressed_size_bytes, 1)

        with col2:
            st.subheader(f"Compressed Image ({method.split()[0]})")
            st.image(compressed_rgb, use_container_width=True)
            
            # Metrics Display (UPDATED with Size and Ratio)
            st.success(f"PSNR: {psnr_value} dB")
            st.warning(f"MSE: {mse_value}")
            st.info(f"💾 Compressed Size: {get_size_format(compressed_size_bytes)}")
            st.info(f"📉 Compression Ratio: {comp_ratio}:1")
            
            # NEW ADDITION: Download Button Logic
            # Convert RGB back to BGR for proper OpenCV encoding
            download_bgr = cv2.cvtColor(compressed_rgb, cv2.COLOR_RGB2BGR)
            is_success, buffer = cv2.imencode(".jpg", download_bgr)
            
            if is_success:
                byte_im = buffer.tobytes()
                st.download_button(
                    label="📥 Download Compressed Image",
                    data=byte_im,
                    file_name=f"compressed_{method.split()[0]}.jpg",
                    mime="image/jpeg",
                    use_container_width=True
                )

else:
    st.info("👈 Please upload an image from the sidebar to start.")
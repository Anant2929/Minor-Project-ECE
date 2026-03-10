import cv2
import matplotlib.pyplot as plt
from src.dct_engine import DCTCompressor

# 1. Load Image
img_path = 'assets/test_image.jpg'
img = cv2.imread(img_path, 0) # 0 means load directly in Grayscale

# Resize image to be multiple of 8 (Taaki 8x8 blocks perfect bane)
h, w = img.shape
h = (h // 8) * 8
w = (w // 8) * 8
img = cv2.resize(img, (w, h))

# 2. Initialize Engine
compressor = DCTCompressor()

# 3. Experiment: Try different Compression Levels
# Jitna kam percentage, utni zyada compression (aur quality loss)
percentages = [100, 50, 10, 1] 

plt.figure(figsize=(15, 5))

for idx, p in enumerate(percentages):
    # Compression Step
    dct_map = compressor.apply_dct(img, keep_percentage=p)
    
    # Reconstruction Step
    reconstructed = compressor.apply_idct(dct_map)
    
    # Plotting
    plt.subplot(1, 4, idx+1)
    plt.imshow(reconstructed, cmap='gray')
    plt.title(f"Keep: {p}% Data")
    plt.axis('off')

plt.tight_layout()
plt.show()
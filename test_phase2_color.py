import cv2
import matplotlib.pyplot as plt
from src.dct_engine import DCTCompressor

# 1. Load Image (IS BAAR COLOR MEIN - Flag 1 use karenge)
# Dhyan rakhna: OpenCV BGR padhta hai, Matplotlib ko RGB chahiye hota hai
img_path = 'assets/test_image.jpg'
img_bgr = cv2.imread(img_path, 1) # 1 means Color

# Resize to multiple of 8
h, w, c = img_bgr.shape
h = (h // 8) * 8
w = (w // 8) * 8
img_bgr = cv2.resize(img_bgr, (w, h))

# Convert BGR to RGB for display
img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

# 2. Initialize Engine
compressor = DCTCompressor()

# 3. Process
print("Compressing Color Image... (Thoda time lag sakta hai)")
# Compress (Keep 20% data)
compressed_data = compressor.compress(img_bgr, keep_percentage=20)

# Decompress
reconstructed_bgr = compressor.decompress(compressed_data)

# Convert output back to RGB for display
reconstructed_rgb = cv2.cvtColor(reconstructed_bgr, cv2.COLOR_BGR2RGB)

# 4. Show Result
plt.figure(figsize=(10, 5))

plt.subplot(1, 2, 1)
plt.imshow(img_rgb)
plt.title("Original Image")
plt.axis('off')

plt.subplot(1, 2, 2)
plt.imshow(reconstructed_rgb)
plt.title("Compressed (20% Data Kept)")
plt.axis('off')

plt.show()
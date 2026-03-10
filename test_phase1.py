import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

# --- 1. Path Setup ---
image_path = 'assets/test_image.jpg'

# Checking if File exists or not
if not os.path.exists(image_path):
    print(f"Error: Image nahi mili! Check karo ki '{image_path}' folder mein hai ya nahi.")
    exit()

# --- 2. Load Image (Reading the Signal) ---
#OpenCV by default loads images in 'BGR' format
img_bgr = cv2.imread(image_path)

# But to work with standard RGB format, we convert it
img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

# Converting to Grayscale (Single Channel) for processing
img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

# --- 3. Understanding the Data ---
print("\n--- IMAGE ANALYSIS REPORT ---")
print(f"1. Image Type (Data Type): {img_rgb.dtype}")
print(f"   (uint8 ka matlab: har pixel 0 se 255 ke beech ka integer hai)")

print(f"\n2. Dimensions (Shape): {img_rgb.shape}")
print(f"   (Height, Width, Channels)")
print(f"   Height (Rows) = {img_rgb.shape[0]} pixels")
print(f"   Width (Cols)  = {img_rgb.shape[1]} pixels")
print(f"   Channels      = {img_rgb.shape[2]} (Red, Green, Blue)")

# Total Pixels calculate karna
total_pixels = img_rgb.shape[0] * img_rgb.shape[1]
print(f"\n3. Total Pixels: {total_pixels}")

# --- 4. Visualizing the Difference ---
# Matplotlib use karke hum teeno versions dikhayenge
plt.figure(figsize=(12, 4))

# Original (RGB)
plt.subplot(1, 3, 1)
plt.imshow(img_rgb)
plt.title("Original (RGB)")
plt.axis('off')

# Grayscale (Single Channel)
plt.subplot(1, 3, 2)
plt.imshow(img_gray, cmap='gray')
plt.title("Grayscale (Processing Ready)")
plt.axis('off')

# Zooming into Pixels (Matrix View)
# Hum image ka ek chhota sa 5x5 ka tukda dikhayenge taaki 'Numbers' dikhein
fragment = img_gray[100:105, 100:105] 
plt.subplot(1, 3, 3)
plt.imshow(fragment, cmap='gray')
plt.title("5x5 Pixel Matrix (Zoomed)")
# Is loop se hum numbers print kar rahe hain image ke upar
for i in range(5):
    for j in range(5):
        plt.text(j, i, str(fragment[i, j]), color="red", ha="center", va="center")
plt.axis('off')

print("\nRunning visualization... (Close the popup window to finish)")
plt.tight_layout()
plt.show()
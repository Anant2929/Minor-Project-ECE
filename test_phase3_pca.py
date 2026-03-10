import cv2
import matplotlib.pyplot as plt
from src.pca_engine import PCACompressor

# 1. Load Image (Color)
img_path = 'assets/test_image.jpg'
img = cv2.imread(img_path)
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

# 2. Initialize Engine
compressor = PCACompressor()

# 3. Experiment with Components
# Hum alag-alag "n_components" try karenge
# Original image shayad 200+ columns ki hogi. Hum kam karke dekhenge.
component_list = [200, 100, 50, 10] 

plt.figure(figsize=(15, 5))

for idx, n in enumerate(component_list):
    # Process
    output_img = compressor.process_image(img, n_components_req=n)
    
    # Plotting
    plt.subplot(1, 4, idx+1)
    plt.imshow(output_img)
    plt.title(f"Components: {n}")
    plt.axis('off')

plt.tight_layout()
plt.show()

# Original dimensions print karte hain
print(f"Original Image Dimensions: {img.shape}")
print("Dekho kaise hum width (columns) ko kam components se replace kar rahe hain.")
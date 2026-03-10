import numpy as np
from sklearn.decomposition import PCA
import cv2

class PCACompressor:
    def __init__(self, n_components=50):
        # n_components: Kitne features rakhne hain (Jitna kam, utni compression)
        self.n_components = n_components

    def _compress_reconstruct_channel(self, img_channel, components):
        """
        Ye function 3 kaam ek saath karega:
        1. Training (Fit): Pattern seekhega
        2. Compression (Transform): Data chhota karega
        3. Reconstruction (Inverse): Wapas image banayega
        
        Note: Actual compression project mein hum 'pca_model' aur 'transformed_data' 
        save karte hain. Yahan hum direct reconstruction dikha rahe hain demonstration ke liye.
        """
        
        # PCA Object banaya
        pca = PCA(n_components=components)
        
        # 1. Fit & Transform (Compress)
        # Image (H, W) -> Compressed (H, n_components)
        img_compressed = pca.fit_transform(img_channel)
        
        # 2. Inverse Transform (Decompress)
        # Compressed (H, n_components) -> Reconstructed (H, W)
        img_reconstructed = pca.inverse_transform(img_compressed)
        
        return img_reconstructed

    def process_image(self, img, n_components_req):
        """
        Main function jo RGB color handle karega
        """
        # Step 1: Ensure valid component number
        # Agar user ne image ki width se zyada components maang liye to crash ho jayega
        h, w = img.shape[:2]
        if n_components_req > min(h, w):
            n_components_req = min(h, w)

        # Step 2: Check Color vs Grayscale
        if len(img.shape) == 3:
            # Color Image: Split Channels
            b, g, r = cv2.split(img)
            
            # Har channel pe alag ML model lagega
            recon_b = self._compress_reconstruct_channel(b, n_components_req)
            recon_g = self._compress_reconstruct_channel(g, n_components_req)
            recon_r = self._compress_reconstruct_channel(r, n_components_req)
            
            # Merge wapas (Remember to clip values between 0-255)
            merged = cv2.merge([recon_b, recon_g, recon_r])
            return np.uint8(np.clip(merged, 0, 255))
        
        else:
            # Grayscale
            recon = self._compress_reconstruct_channel(img, n_components_req)
            return np.uint8(np.clip(recon, 0, 255))
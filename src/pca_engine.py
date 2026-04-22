import numpy as np
from sklearn.decomposition import PCA
import cv2

class PCACompressor:
    def __init__(self, n_components=50):
        self.n_components = n_components

    def _compress_reconstruct_channel(self, img_channel, components):
    
        
        pca = PCA(n_components=components)
        
        img_compressed = pca.fit_transform(img_channel)
        
        img_reconstructed = pca.inverse_transform(img_compressed)
        
        return img_reconstructed

    def process_image(self, img, n_components_req):
        """
        Main function jo RGB color handle karega
        """
        h, w = img.shape[:2]
        if n_components_req > min(h, w):
            n_components_req = min(h, w)

        if len(img.shape) == 3:
            b, g, r = cv2.split(img)

            recon_b = self._compress_reconstruct_channel(b, n_components_req)
            recon_g = self._compress_reconstruct_channel(g, n_components_req)
            recon_r = self._compress_reconstruct_channel(r, n_components_req)
            
            merged = cv2.merge([recon_b, recon_g, recon_r])
            return np.uint8(np.clip(merged, 0, 255))
        
        else:
            recon = self._compress_reconstruct_channel(img, n_components_req)
            return np.uint8(np.clip(recon, 0, 255))
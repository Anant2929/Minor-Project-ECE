import cv2
import numpy as np

class DCTCompressor:
    def __init__(self, block_size=8):
        self.block_size = block_size

    def _compress_channel(self, img_channel, keep_percentage):
        """
        Helper function: Ye sirf ek single channel (Grayscale/R/G/B) ko compress karega.
        (Jo logic pehle main function mein tha, wo ab yahan hai)
        """
        h, w = img_channel.shape
        img_float = np.float32(img_channel)
        dct_image = np.zeros_like(img_float)

        for i in range(0, h, self.block_size):
            for j in range(0, w, self.block_size):
                block = img_float[i:i+self.block_size, j:j+self.block_size]
                
                # Boundary check
                if block.shape != (self.block_size, self.block_size):
                    continue

                dct_block = cv2.dct(block)
                
                # Thresholding Logic
                threshold = np.percentile(np.abs(dct_block), 100 - keep_percentage)
                dct_block[np.abs(dct_block) < threshold] = 0

                dct_image[i:i+self.block_size, j:j+self.block_size] = dct_block

        return dct_image

    def _reconstruct_channel(self, dct_channel):
        """
        Helper function: Single channel ko wapas normal banata hai.
        """
        h, w = dct_channel.shape
        reconstructed_img = np.zeros_like(dct_channel)

        for i in range(0, h, self.block_size):
            for j in range(0, w, self.block_size):
                block = dct_channel[i:i+self.block_size, j:j+self.block_size]
                
                if block.shape != (self.block_size, self.block_size):
                    continue

                idct_block = cv2.idct(block)
                reconstructed_img[i:i+self.block_size, j:j+self.block_size] = idct_block

        return np.uint8(np.clip(reconstructed_img, 0, 255))

    def compress(self, img, keep_percentage=50):
        """
        Main Function: Ye check karega ki image Color hai ya Grayscale
        aur accordingly kaam karega.
        """
        # Step 1: Check dimensions
        if len(img.shape) == 3: 
            # Matlab Color Image hai (Height, Width, 3)
            b, g, r = cv2.split(img)
            
            # Teeno ko alag alag compress karo
            compressed_b = self._compress_channel(b, keep_percentage)
            compressed_g = self._compress_channel(g, keep_percentage)
            compressed_r = self._compress_channel(r, keep_percentage)
            
            return (compressed_b, compressed_g, compressed_r)
        
        else:
            # Grayscale hai
            return self._compress_channel(img, keep_percentage)

    def decompress(self, compressed_data):
        """
        Main Function: Compressed data se wapas image banata hai.
        """
        # Check agar tuple hai (matlab 3 channels hain RGB)
        if isinstance(compressed_data, tuple):
            comp_b, comp_g, comp_r = compressed_data
            
            recon_b = self._reconstruct_channel(comp_b)
            recon_g = self._reconstruct_channel(comp_g)
            recon_r = self._reconstruct_channel(comp_r)
            
            # Wapas merge kar do
            return cv2.merge([recon_b, recon_g, recon_r])
        
        else:
            # Grayscale
            return self._reconstruct_channel(compressed_data)
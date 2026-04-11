import os
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model, Model
from tensorflow.keras.layers import Input, Conv2D, MaxPooling2D, UpSampling2D

class AutoencoderCompressor:
    def __init__(self):
        current_dir = os.path.dirname(os.path.abspath(__file__))
        
        encoder_path = os.path.join(current_dir, 'models', 'my_encoder.keras')
        decoder_path = os.path.join(current_dir, 'models', 'my_decoder.keras')
        
        # 1. Loading the Smart (Trained) Brains
        self.encoder = load_model(encoder_path)
        self.decoder = load_model(decoder_path)
        self.patch_size = 32

        # 2. Building the Dumb (Untrained) Brains on the fly!
        self.untrained_enc, self.untrained_dec = self._build_untrained_model()

    def _build_untrained_model(self):
        """Yeh exact same architecture banayega, par isme training wale weights nahi honge.
        Iske filters mein sirf random numbers (kachra) bhara hoga."""
        
        # Untrained Encoder
        input_img = Input(shape=(32, 32, 3))
        x = Conv2D(32, (3, 3), activation='relu', padding='same')(input_img)
        x = MaxPooling2D((2, 2), padding='same')(x)
        x = Conv2D(16, (3, 3), activation='relu', padding='same')(x)
        encoded = MaxPooling2D((2, 2), padding='same')(x)
        untrained_encoder = Model(input_img, encoded)

        # Untrained Decoder
        encoded_input = Input(shape=(8, 8, 16))
        x = Conv2D(16, (3, 3), activation='relu', padding='same')(encoded_input)
        x = UpSampling2D((2, 2))(x)
        x = Conv2D(32, (3, 3), activation='relu', padding='same')(x)
        x = UpSampling2D((2, 2))(x)
        decoded = Conv2D(3, (3, 3), activation='sigmoid', padding='same')(x)
        untrained_decoder = Model(encoded_input, decoded)

        return untrained_encoder, untrained_decoder

    def process_image(self, img_bgr, use_untrained=False):
        """
        Naya Parameter add kiya: 'use_untrained'. 
        Agar True hoga, toh dumb model use karega.
        """
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        h, w, c = img_rgb.shape

        h_new = (h // self.patch_size) * self.patch_size
        w_new = (w // self.patch_size) * self.patch_size
        img_resized = cv2.resize(img_rgb, (w_new, h_new))

        reconstructed_img = np.zeros_like(img_resized, dtype=np.float32)

        total_original_pixels = 0
        total_latent_values = 0

        # Decide konsa brain use karna hai
        active_encoder = self.untrained_enc if use_untrained else self.encoder
        active_decoder = self.untrained_dec if use_untrained else self.decoder

        for i in range(0, h_new, self.patch_size):
            for j in range(0, w_new, self.patch_size):
                
                block = img_resized[i:i+self.patch_size, j:j+self.patch_size]
                block_normalized = block.astype('float32') / 255.0
                block_input = np.expand_dims(block_normalized, axis=0)
                
                # Compress & Decompress
                latent_space = active_encoder.predict(block_input, verbose=0)
                reconstructed_block = active_decoder.predict(latent_space, verbose=0)

                total_original_pixels += block_input.size     
                total_latent_values += latent_space.size       

                reconstructed_img[i:i+self.patch_size, j:j+self.patch_size] = reconstructed_block[0] * 255.0

        final_rgb = np.clip(reconstructed_img, 0, 255).astype(np.uint8)
        final_bgr = cv2.cvtColor(final_rgb, cv2.COLOR_RGB2BGR)
        compression_ratio = total_original_pixels / total_latent_values

        return final_bgr, compression_ratio
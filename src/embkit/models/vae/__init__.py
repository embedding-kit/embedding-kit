"""
This file initializes the Variational Autoencoder (VAE) models in the embkit library.
It exposes the base :class:`VAE`/:class:`BaseVAE` models along with the encoder and
decoder components used to build them.
"""
from .vae import VAE, BaseVAE, VAEOutput
from .encoder import  Encoder, VAEEncoder, EncoderOutput
from .decoder import  Decoder

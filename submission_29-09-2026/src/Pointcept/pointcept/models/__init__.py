"""
Trimmed model registry for the submission: only Point Transformer V3 is
imported. Pointcept's full __init__ imports every backbone, several of which
need compiled extensions (pointops, ocnn, Swin3D) that are not required here.
"""
from .builder import build_model, MODELS
from .point_transformer_v3 import *

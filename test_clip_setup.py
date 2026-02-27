#!/usr/bin/env python3
"""
Test script to verify CLIP installation and basic measurement functionality.
Run this before processing your full image set.

Usage:
    python test_clip_setup.py
"""

import os
import sys
import tempfile
from pathlib import Path

print("=" * 60)
print("CLIP Measurement System - Setup Test")
print("=" * 60)

# Test 1: Check PyTorch
print("\n[1/5] Checking PyTorch...")
try:
    import torch
    print(f"  ✓ PyTorch {torch.__version__}")
    if torch.cuda.is_available():
        print(f"  ✓ CUDA available: {torch.cuda.get_device_name(0)}")
        DEVICE = "cuda"
    else:
        print("  ⚠ CUDA not available, using CPU (slower)")
        DEVICE = "cpu"
except ImportError:
    print("  ✗ PyTorch not installed!")
    print("    Run: pip install torch torchvision")
    sys.exit(1)

# Test 2: Check CLIP
print("\n[2/5] Checking CLIP...")
try:
    import clip
    print(f"  ✓ CLIP installed")
    available_models = clip.available_models()
    print(f"  ✓ Available models: {', '.join(available_models[:3])}...")
except ImportError:
    print("  ✗ CLIP not installed!")
    print("    Run: pip install git+https://github.com/openai/CLIP.git")
    sys.exit(1)

# Test 3: Load CLIP model
print("\n[3/5] Loading CLIP model (ViT-B/32 for quick test)...")
try:
    model, preprocess = clip.load("ViT-B/32", device=DEVICE)
    print(f"  ✓ Model loaded on {DEVICE}")
except Exception as e:
    print(f"  ✗ Failed to load model: {e}")
    sys.exit(1)

# Test 4: Test text encoding
print("\n[4/5] Testing text encoding...")
try:
    test_texts = [
        "a photograph of a person",
        "traditional Japanese imagery",
        "modern office environment"
    ]
    text_tokens = clip.tokenize(test_texts).to(DEVICE)
    with torch.no_grad():
        text_features = model.encode_text(text_tokens)
    print(f"  ✓ Encoded {len(test_texts)} text prompts")
    print(f"  ✓ Embedding shape: {text_features.shape}")
except Exception as e:
    print(f"  ✗ Text encoding failed: {e}")
    sys.exit(1)

# Test 5: Test image encoding (create dummy image)
print("\n[5/5] Testing image encoding...")
try:
    from PIL import Image
    import numpy as np
    
    # Create a simple test image
    test_image = Image.fromarray(np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8))
    image_input = preprocess(test_image).unsqueeze(0).to(DEVICE)
    
    with torch.no_grad():
        image_features = model.encode_image(image_input)
    
    print(f"  ✓ Encoded test image")
    print(f"  ✓ Embedding shape: {image_features.shape}")
    
    # Compute similarity
    text_features = text_features / text_features.norm(dim=-1, keepdim=True)
    image_features = image_features / image_features.norm(dim=-1, keepdim=True)
    similarity = (image_features @ text_features.T).softmax(dim=-1)
    
    print(f"  ✓ Similarity computation working")
    
except Exception as e:
    print(f"  ✗ Image encoding failed: {e}")
    sys.exit(1)

# Check other dependencies
print("\n[Bonus] Checking other dependencies...")
deps = ['pandas', 'numpy', 'tqdm', 'openpyxl']
for dep in deps:
    try:
        __import__(dep)
        print(f"  ✓ {dep}")
    except ImportError:
        print(f"  ✗ {dep} not installed (run: pip install {dep})")

print("\n" + "=" * 60)
print("✅ ALL TESTS PASSED!")
print("=" * 60)
print(f"""
Your system is ready to run CLIP measurements.

Next steps:
1. Wait for your 480 images to finish generating
2. Copy the images to: ./generated_images/
3. Run: python clip_measure.py --images_dir ./generated_images --output_dir ./results

Estimated processing time:
  - With GPU: ~5-10 minutes for 480 images
  - CPU only: ~30-60 minutes for 480 images
""")

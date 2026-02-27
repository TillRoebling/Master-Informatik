#!/usr/bin/env python3
"""
Replicate API Connection Test Script
=====================================
Run this BEFORE the main batch script to verify your API token works.

Usage: python test_replicate_connection.py
"""

import requests
import time

# =============================================================================
# CONFIGURATION - EDIT YOUR API KEY HERE
# =============================================================================

REPLICATE_API_TOKEN = "r8_bLN3Qft0CWMIRZycwe9GWOzpiQuC4YZ2BzkJp"


def test_connection():
    print("\n" + "="*60)
    print("REPLICATE API CONNECTION TEST")
    print("="*60)
    
    # Check API token
    if REPLICATE_API_TOKEN == "YOUR_REPLICATE_API_TOKEN_HERE" or not REPLICATE_API_TOKEN:
        print("\n❌ API Token not set!")
        print("\nEdit this file and replace 'YOUR_REPLICATE_API_TOKEN_HERE'")
        print("with your token from https://replicate.com/account/api-tokens")
        return False
    
    print(f"\n✓ API Token found: {REPLICATE_API_TOKEN[:8]}...{REPLICATE_API_TOKEN[-4:]}")
    
    # Test with a simple model (flux-schnell is fast and cheap)
    print("\nTesting API with a simple image generation...")
    print("Using: black-forest-labs/flux-schnell (fast & cheap)")
    print("(This will use a small amount of credits)")
    
    headers = {
        "Authorization": f"Bearer {REPLICATE_API_TOKEN}",
        "Content-Type": "application/json",
    }
    
    payload = {
        "input": {
            "prompt": "A simple red circle on white background, minimal",
            "aspect_ratio": "1:1"
        }
    }
    
    api_url = "https://api.replicate.com/v1/models/black-forest-labs/flux-schnell/predictions"
    
    try:
        print("\n  Creating prediction...")
        response = requests.post(api_url, headers=headers, json=payload, timeout=30)
        
        if response.status_code == 201:
            prediction = response.json()
            prediction_id = prediction.get("id")
            print(f"  Prediction ID: {prediction_id}")
            
            # Poll for completion
            poll_url = f"https://api.replicate.com/v1/predictions/{prediction_id}"
            
            print("  Waiting for generation", end="", flush=True)
            for i in range(60):  # Max 2 minutes
                time.sleep(2)
                print(".", end="", flush=True)
                
                poll_response = requests.get(poll_url, headers=headers, timeout=30)
                
                if poll_response.status_code == 200:
                    result = poll_response.json()
                    status = result.get("status")
                    
                    if status == "succeeded":
                        output = result.get("output")
                        print("\n")
                        print("="*60)
                        print("✅ SUCCESS! API is working correctly.")
                        print("="*60)
                        
                        if output:
                            image_url = output[0] if isinstance(output, list) else output
                            print(f"\n  Test image URL: {image_url[:80]}...")
                        
                        print("\n  You can now run the main batch script:")
                        print("  python replicate_batch_generator.py")
                        return True
                    
                    elif status == "failed":
                        error = result.get("error", "Unknown error")
                        print(f"\n\n❌ Generation failed: {error}")
                        return False
                    
                    elif status == "canceled":
                        print("\n\n❌ Generation was canceled")
                        return False
            
            print("\n\n❌ Timeout waiting for generation")
            return False
        
        elif response.status_code == 401:
            print("\n\n❌ UNAUTHORIZED - Invalid API token")
            print("   Check your token at https://replicate.com/account/api-tokens")
            return False
        
        elif response.status_code == 402:
            print("\n\n❌ PAYMENT REQUIRED - Add credits to your account")
            print("   Visit https://replicate.com/account/billing")
            return False
        
        else:
            print(f"\n\n❌ API returned error: HTTP {response.status_code}")
            print(f"   Response: {response.text[:300]}")
            return False
            
    except requests.exceptions.Timeout:
        print("\n\n❌ Request timed out")
        print("   The API may be busy. Try again in a few minutes.")
        return False
        
    except requests.exceptions.RequestException as e:
        print(f"\n\n❌ Connection error: {e}")
        print("   Check your internet connection.")
        return False


if __name__ == "__main__":
    success = test_connection()
    print("\n" + "="*60 + "\n")
    exit(0 if success else 1)

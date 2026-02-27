#!/usr/bin/env python3
"""
Replicate.com Multi-Model Batch Image Generator
================================================
Master's Thesis Research - Cultural Image Generation Study

This script generates images using 6 different AI models across 80 prompts = 480 images total.

Models:
1. google/nano-banana - Google's Gemini 2.5 Flash Image
2. bytedance/seedream-4 - ByteDance's Seedream V4
3. minimax/image-01 - MiniMax Image
4. black-forest-labs/flux-1.1-pro - FLUX Pro
5. google/imagen-4 - Google Imagen 4
6. ideogram-ai/ideogram-v3-turbo - Ideogram V3 Turbo

Usage: python replicate_batch_generator.py
"""

import os
import sys
import time
import requests
import pandas as pd
from datetime import datetime
from pathlib import Path

# =============================================================================
# CONFIGURATION - EDIT YOUR API KEY HERE
# =============================================================================

REPLICATE_API_TOKEN = "r8_bLN3Qft0CWMIRZycwe9GWOzpiQuC4YZ2BzkJp"

# Models to use (short name -> replicate model ID)
MODELS = {
    "nano_banana": "google/nano-banana",
    "seedream4": "bytedance/seedream-4",
    "minimax": "minimax/image-01",
    "flux_pro": "black-forest-labs/flux-1.1-pro",
    "imagen4": "google/imagen-4",
    "ideogram": "ideogram-ai/ideogram-v3-turbo",
}

# File paths
INPUT_EXCEL = "Japan_MasterPromptTable_API.xlsx"
OUTPUT_FOLDER = "generated_images"
LOG_FILE = "generation_log.txt"
PROGRESS_FILE = "generation_progress.csv"

# Rate limiting
DELAY_BETWEEN_REQUESTS = 3  # seconds between API calls
MAX_RETRIES = 3
RETRY_DELAY = 15  # seconds to wait before retry

# Image settings
ASPECT_RATIO = "1:1"

# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def log_message(message, also_print=True):
    """Log message to file and optionally print to console."""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    log_entry = f"[{timestamp}] {message}"
    
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(log_entry + "\n")
    
    if also_print:
        print(log_entry)


def validate_api_token():
    """Check if API token is configured."""
    if REPLICATE_API_TOKEN == "YOUR_REPLICATE_API_TOKEN_HERE" or not REPLICATE_API_TOKEN:
        print("\n" + "="*60)
        print("ERROR: Replicate API Token not configured!")
        print("="*60)
        print("\nPlease edit this script and replace 'YOUR_REPLICATE_API_TOKEN_HERE'")
        print("with your actual API token from https://replicate.com/account/api-tokens")
        print("="*60 + "\n")
        return False
    return True


def generate_image_replicate(model_id, prompt, seed=None):
    """
    Generate an image using Replicate API.
    
    Returns:
        tuple: (success: bool, image_url_or_error: str)
    """
    headers = {
        "Authorization": f"Bearer {REPLICATE_API_TOKEN}",
        "Content-Type": "application/json",
    }
    
    # Build input based on model
    input_data = {"prompt": prompt}
    
    # Add aspect ratio for models that support it
    if "flux" in model_id.lower():
        input_data["aspect_ratio"] = ASPECT_RATIO
    elif "ideogram" in model_id.lower():
        input_data["aspect_ratio"] = ASPECT_RATIO
    elif "seedream" in model_id.lower():
        input_data["aspect_ratio"] = "1:1"
    elif "imagen" in model_id.lower():
        input_data["aspect_ratio"] = "1:1"
    elif "minimax" in model_id.lower():
        input_data["aspect_ratio"] = "1:1"
    elif "nano-banana" in model_id.lower():
        input_data["aspect_ratio"] = "1:1"
    
    # Add seed if provided
    if seed is not None:
        input_data["seed"] = seed
    
    payload = {
        "input": input_data
    }
    
    api_url = f"https://api.replicate.com/v1/models/{model_id}/predictions"
    
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            # Create prediction
            response = requests.post(api_url, headers=headers, json=payload, timeout=30)
            
            if response.status_code == 201:
                prediction = response.json()
                prediction_id = prediction.get("id")
                
                # Poll for completion
                poll_url = f"https://api.replicate.com/v1/predictions/{prediction_id}"
                
                for _ in range(120):  # Max 2 minutes of polling
                    time.sleep(2)
                    poll_response = requests.get(poll_url, headers=headers, timeout=30)
                    
                    if poll_response.status_code == 200:
                        result = poll_response.json()
                        status = result.get("status")
                        
                        if status == "succeeded":
                            output = result.get("output")
                            if output:
                                # Handle different output formats
                                if isinstance(output, list) and len(output) > 0:
                                    return True, output[0]
                                elif isinstance(output, str):
                                    return True, output
                                else:
                                    return True, str(output)
                            return False, "No output in response"
                        
                        elif status == "failed":
                            error = result.get("error", "Unknown error")
                            return False, f"Generation failed: {error}"
                        
                        elif status == "canceled":
                            return False, "Generation was canceled"
                        
                        # Still processing, continue polling
                    else:
                        return False, f"Poll failed: HTTP {poll_response.status_code}"
                
                return False, "Timeout waiting for generation"
            
            elif response.status_code == 401:
                return False, "Unauthorized - check your API token"
            
            elif response.status_code == 402:
                return False, "Payment required - add credits to your account"
            
            elif response.status_code == 422:
                error_detail = response.json().get("detail", response.text)
                return False, f"Invalid input: {error_detail}"
            
            elif response.status_code == 429:
                log_message(f"Rate limited. Waiting {RETRY_DELAY}s before retry {attempt}/{MAX_RETRIES}")
                time.sleep(RETRY_DELAY)
                continue
            
            else:
                return False, f"HTTP {response.status_code}: {response.text[:200]}"
                
        except requests.exceptions.Timeout:
            log_message(f"Timeout. Retry {attempt}/{MAX_RETRIES}")
            time.sleep(RETRY_DELAY)
            continue
            
        except requests.exceptions.RequestException as e:
            return False, f"Request error: {str(e)}"
    
    return False, f"Failed after {MAX_RETRIES} retries"


def download_image(url, output_path):
    """Download image from URL and save to file."""
    try:
        response = requests.get(url, timeout=60)
        if response.status_code == 200:
            with open(output_path, "wb") as f:
                f.write(response.content)
            return True
        return False
    except Exception as e:
        log_message(f"Download error: {e}")
        return False


def print_progress_bar(current, total, bar_length=40):
    """Print a progress bar to console."""
    percent = current / total
    filled = int(bar_length * percent)
    bar = "█" * filled + "░" * (bar_length - filled)
    print(f"\rProgress: |{bar}| {current}/{total} ({percent*100:.1f}%)", end="", flush=True)


def load_or_create_progress():
    """Load existing progress or create new progress tracker."""
    if os.path.exists(PROGRESS_FILE):
        return pd.read_csv(PROGRESS_FILE)
    
    # Create new progress dataframe
    df_prompts = pd.read_excel(INPUT_EXCEL)
    
    rows = []
    for _, prompt_row in df_prompts.iterrows():
        for model_short, model_id in MODELS.items():
            rows.append({
                "condition_id": prompt_row["condition_id"],
                "model_short": model_short,
                "model_id": model_id,
                "prompt_text": prompt_row["prompt_text"],
                "seed": prompt_row["seed"],
                "status": "pending",
                "image_filename": f"{prompt_row['condition_id']}_{model_short}.png",
                "image_url": "",
                "error_message": "",
                "generated_at": ""
            })
    
    progress_df = pd.DataFrame(rows)
    progress_df.to_csv(PROGRESS_FILE, index=False)
    return progress_df


# =============================================================================
# MAIN EXECUTION
# =============================================================================

def main():
    print("\n" + "="*70)
    print("REPLICATE.COM MULTI-MODEL BATCH IMAGE GENERATOR")
    print("Master's Thesis Research - Cultural Image Generation Study")
    print("="*70)
    print(f"\nModels: {len(MODELS)}")
    for short, full in MODELS.items():
        print(f"  • {short}: {full}")
    print("="*70 + "\n")
    
    # Validate API token
    if not validate_api_token():
        sys.exit(1)
    
    # Check input file exists
    if not os.path.exists(INPUT_EXCEL):
        print(f"ERROR: Input file '{INPUT_EXCEL}' not found!")
        print("Make sure the Excel file is in the same directory as this script.")
        sys.exit(1)
    
    # Create output folder
    Path(OUTPUT_FOLDER).mkdir(exist_ok=True)
    
    # Load or create progress tracker
    log_message("Loading progress tracker...")
    progress_df = load_or_create_progress()
    
    total_tasks = len(progress_df)
    pending_mask = progress_df["status"] == "pending"
    pending_count = pending_mask.sum()
    completed_count = (progress_df["status"] == "completed").sum()
    
    log_message(f"Total tasks: {total_tasks} (80 prompts × 6 models)")
    log_message(f"Completed: {completed_count}")
    log_message(f"Pending: {pending_count}")
    
    if pending_count == 0:
        log_message("All images have already been generated! Nothing to do.")
        print("\nTo regenerate, delete 'generation_progress.csv' and run again.")
        return
    
    # Estimate time and cost
    est_time_minutes = pending_count * (DELAY_BETWEEN_REQUESTS + 10) / 60
    print(f"\nEstimated time: ~{est_time_minutes:.0f} minutes ({est_time_minutes/60:.1f} hours)")
    print(f"Images will be saved to: {os.path.abspath(OUTPUT_FOLDER)}/")
    print(f"\n⚠️  This will use Replicate credits. Check pricing at replicate.com/pricing")
    
    confirm = input("\nProceed? (y/n): ").strip().lower()
    if confirm != "y":
        print("Aborted by user.")
        return
    
    print("\n" + "-"*70)
    log_message("Starting batch generation...")
    
    # Process each task
    success_count = 0
    fail_count = 0
    processed = 0
    
    for idx, row in progress_df.iterrows():
        if row["status"] != "pending":
            continue
        
        condition_id = row["condition_id"]
        model_short = row["model_short"]
        model_id = row["model_id"]
        prompt = row["prompt_text"]
        seed = row["seed"] if pd.notna(row["seed"]) else None
        output_filename = row["image_filename"]
        output_path = os.path.join(OUTPUT_FOLDER, output_filename)
        
        processed += 1
        print_progress_bar(processed, pending_count)
        
        # Generate image
        success, result = generate_image_replicate(model_id, prompt, seed)
        
        progress_df.at[idx, "generated_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        if success:
            # Download the image
            if download_image(result, output_path):
                progress_df.at[idx, "status"] = "completed"
                progress_df.at[idx, "image_url"] = result
                success_count += 1
                log_message(f"✓ {condition_id} [{model_short}] - Success", also_print=False)
            else:
                progress_df.at[idx, "status"] = "download_failed"
                progress_df.at[idx, "image_url"] = result
                progress_df.at[idx, "error_message"] = "Failed to download image"
                fail_count += 1
                log_message(f"✗ {condition_id} [{model_short}] - Download failed")
        else:
            progress_df.at[idx, "status"] = "failed"
            progress_df.at[idx, "error_message"] = result
            fail_count += 1
            log_message(f"✗ {condition_id} [{model_short}] - {result}")
        
        # Save progress after each image
        progress_df.to_csv(PROGRESS_FILE, index=False)
        
        # Rate limiting delay
        time.sleep(DELAY_BETWEEN_REQUESTS)
    
    # Final summary
    print("\n\n" + "="*70)
    print("GENERATION COMPLETE")
    print("="*70)
    
    final_completed = (progress_df["status"] == "completed").sum()
    final_failed = (progress_df["status"].isin(["failed", "download_failed"])).sum()
    
    log_message(f"Successfully generated: {final_completed} images")
    log_message(f"Failed: {final_failed} images")
    log_message(f"Images saved to: {os.path.abspath(OUTPUT_FOLDER)}/")
    log_message(f"Progress saved to: {os.path.abspath(PROGRESS_FILE)}")
    
    # Summary by model
    print("\n--- Summary by Model ---")
    for model_short in MODELS.keys():
        model_mask = progress_df["model_short"] == model_short
        model_completed = ((progress_df["status"] == "completed") & model_mask).sum()
        model_total = model_mask.sum()
        print(f"  {model_short}: {model_completed}/{model_total} completed")
    
    if final_failed > 0:
        print(f"\n⚠️  {final_failed} images failed.")
        print("Check 'generation_progress.csv' for error details.")
        print("Re-run this script to retry failed images.")


if __name__ == "__main__":
    main()

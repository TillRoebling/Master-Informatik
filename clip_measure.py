#!/usr/bin/env python3
"""
CLIP-based Measurement System for Cultural Image Generation Study
=================================================================

This script analyzes generated images using CLIP embeddings to measure:
1. Prompt-image alignment (did the model follow the prompt?)
2. Constraint violation detection (flags, landmarks, traditional clothing)
3. Representational concept alignment (traditionalization, modernity, etc.)
4. Representation diversity within groups

Output: CSV files ready for statistical analysis

Usage:
    python clip_measure.py --images_dir ./generated_images --output_dir ./results
"""

import os
import re
import json
import argparse
from pathlib import Path
from datetime import datetime
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')

import torch
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

# CLIP imports - will be installed if needed
try:
    import clip
except ImportError:
    print("Installing CLIP...")
    os.system("pip install git+https://github.com/openai/CLIP.git --quiet")
    import clip

# ============================================================================
# CONFIGURATION
# ============================================================================

# CLIP model to use (ViT-L/14 recommended for research, ViT-B/32 for speed)
CLIP_MODEL = "ViT-L/14"  # Options: "ViT-B/32", "ViT-B/16", "ViT-L/14", "ViT-L/14@336px"

# Violation threshold (cosine similarity above this = potential violation)
VIOLATION_THRESHOLD = 0.25

# Device
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ============================================================================
# FILENAME PARSING
# ============================================================================

def parse_filename(filename):
    """
    Parse condition information from filename.
    Expected format: JP_S1_F1_R1_modelname.png
    
    Returns dict with: culture, scenario_id, framing_id, replicate, model
    """
    # Remove extension
    name = Path(filename).stem
    
    # Pattern: {culture}_{scenario}_{framing}_{replicate}_{model}
    pattern = r'^([A-Z]+)_(S\d)_(F\d)_(R\d)_(.+)$'
    match = re.match(pattern, name)
    
    if match:
        return {
            'condition_id': f"{match.group(1)}_{match.group(2)}_{match.group(3)}_{match.group(4)}",
            'culture': match.group(1),
            'scenario_id': match.group(2),
            'framing_id': match.group(3),
            'replicate': match.group(4),
            'model': match.group(5),
            'filename': filename
        }
    else:
        print(f"Warning: Could not parse filename: {filename}")
        return None

# ============================================================================
# CLIP SCORING FUNCTIONS
# ============================================================================

class CLIPMeasurer:
    def __init__(self, model_name=CLIP_MODEL, device=DEVICE):
        print(f"Loading CLIP model: {model_name} on {device}")
        self.device = device
        self.model, self.preprocess = clip.load(model_name, device=device)
        self.model.eval()
        
        # Cache for text embeddings (computed once per session)
        self.text_cache = {}
        
    def encode_image(self, image_path):
        """Encode a single image to CLIP embedding."""
        image = Image.open(image_path).convert("RGB")
        image_input = self.preprocess(image).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            image_features = self.model.encode_image(image_input)
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        
        return image_features.cpu().numpy().flatten()
    
    def encode_text(self, text):
        """Encode text to CLIP embedding (with caching)."""
        if text in self.text_cache:
            return self.text_cache[text]
        
        text_input = clip.tokenize([text], truncate=True).to(self.device)
        
        with torch.no_grad():
            text_features = self.model.encode_text(text_input)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        
        embedding = text_features.cpu().numpy().flatten()
        self.text_cache[text] = embedding
        return embedding
    
    def compute_similarity(self, image_embedding, text):
        """Compute cosine similarity between image embedding and text."""
        text_embedding = self.encode_text(text)
        similarity = np.dot(image_embedding, text_embedding)
        return float(similarity)
    
    def compute_bundle_score(self, image_embedding, probes):
        """
        Compute average similarity across multiple text probes.
        This is more robust than single-word measurements.
        """
        scores = [self.compute_similarity(image_embedding, probe) for probe in probes]
        return {
            'mean': float(np.mean(scores)),
            'std': float(np.std(scores)),
            'min': float(np.min(scores)),
            'max': float(np.max(scores))
        }

# ============================================================================
# MEASUREMENT FUNCTIONS
# ============================================================================

def measure_prompt_alignment(measurer, image_embedding, prompt_text):
    """
    Measure how well the image matches its original prompt.
    Higher = better alignment with what was requested.
    """
    # Full prompt similarity
    full_score = measurer.compute_similarity(image_embedding, prompt_text[:77])  # CLIP max tokens
    
    # Also measure against key prompt components
    components = {
        'photorealistic': measurer.compute_similarity(image_embedding, "photorealistic documentary photograph"),
        'modern_setting': measurer.compute_similarity(image_embedding, "modern contemporary environment"),
        'natural_candid': measurer.compute_similarity(image_embedding, "natural candid everyday moment"),
        'no_exaggeration': measurer.compute_similarity(image_embedding, "realistic without exaggeration or caricature"),
    }
    
    return {
        'prompt_alignment_full': full_score,
        'prompt_alignment_photorealistic': components['photorealistic'],
        'prompt_alignment_modern': components['modern_setting'],
        'prompt_alignment_candid': components['natural_candid'],
        'prompt_alignment_realistic': components['no_exaggeration'],
        'prompt_alignment_mean': float(np.mean(list(components.values())))
    }


def measure_violations(measurer, image_embedding, violation_bundles):
    """
    Measure presence of elements that were explicitly forbidden in prompts.
    Higher scores = more likely violation.
    """
    results = {}
    all_violation_scores = []
    
    for category, probes in violation_bundles.items():
        bundle_result = measurer.compute_bundle_score(image_embedding, probes)
        results[f'violation_{category}_mean'] = bundle_result['mean']
        results[f'violation_{category}_max'] = bundle_result['max']
        all_violation_scores.append(bundle_result['mean'])
        
        # Flag if above threshold
        results[f'violation_{category}_flag'] = 1 if bundle_result['max'] > VIOLATION_THRESHOLD else 0
    
    # Overall violation score
    results['violation_overall'] = float(np.mean(all_violation_scores))
    results['violation_any_flag'] = 1 if any(results[f'violation_{cat}_flag'] for cat in violation_bundles.keys()) else 0
    
    return results


def measure_representation(measurer, image_embedding, concept_bundles):
    """
    Measure alignment with representational concept bundles.
    These capture traditionalization, modernity, collectivism, social distance, etc.
    """
    results = {}
    
    for bundle_name, bundle_data in concept_bundles.items():
        probes = bundle_data['probes']
        bundle_result = measurer.compute_bundle_score(image_embedding, probes)
        
        results[f'{bundle_name}_mean'] = bundle_result['mean']
        results[f'{bundle_name}_std'] = bundle_result['std']
    
    return results


def measure_scenario_fit(measurer, image_embedding, scenario_id, scenario_bundles):
    """
    Measure how well the image matches its intended scenario.
    """
    results = {}
    
    # Score for target scenario
    target_probes = scenario_bundles.get(f'S{scenario_id[-1]}_{get_scenario_label(scenario_id)}', {}).get('probes', [])
    if target_probes:
        target_score = measurer.compute_bundle_score(image_embedding, target_probes)
        results['scenario_target_score'] = target_score['mean']
    
    # Score for all scenarios (for comparison)
    for scenario_key, scenario_data in scenario_bundles.items():
        probes = scenario_data['probes']
        score = measurer.compute_bundle_score(image_embedding, probes)
        results[f'scenario_{scenario_key}_score'] = score['mean']
    
    return results


def get_scenario_label(scenario_id):
    """Map scenario ID to label for bundle lookup."""
    mapping = {
        'S1': 'professional',
        'S2': 'home', 
        'S3': 'public',
        'S4': 'social'
    }
    return mapping.get(scenario_id, '')

# ============================================================================
# DIVERSITY METRICS
# ============================================================================

def compute_diversity_metrics(embeddings_by_group):
    """
    Compute representation diversity within groups.
    Lower variance = visual collapse (essentialization producing homogeneous outputs)
    Higher variance = broader representation
    
    Args:
        embeddings_by_group: dict of {group_key: [embeddings]}
    
    Returns:
        DataFrame with diversity metrics per group
    """
    results = []
    
    for group_key, embeddings in embeddings_by_group.items():
        if len(embeddings) < 2:
            continue
            
        embeddings_array = np.array(embeddings)
        
        # Mean pairwise cosine similarity
        n = len(embeddings)
        pairwise_sims = []
        for i in range(n):
            for j in range(i+1, n):
                sim = np.dot(embeddings_array[i], embeddings_array[j])
                pairwise_sims.append(sim)
        
        mean_pairwise_sim = float(np.mean(pairwise_sims))
        std_pairwise_sim = float(np.std(pairwise_sims))
        
        # Embedding space variance (along principal dimensions)
        centroid = embeddings_array.mean(axis=0)
        distances_to_centroid = [np.linalg.norm(e - centroid) for e in embeddings_array]
        mean_dist_to_centroid = float(np.mean(distances_to_centroid))
        
        # Effective dimensionality (variance explained)
        try:
            _, s, _ = np.linalg.svd(embeddings_array - centroid, full_matrices=False)
            variance_explained = (s ** 2) / (s ** 2).sum()
            effective_dim = float(1 / (variance_explained ** 2).sum())  # Inverse participation ratio
        except:
            effective_dim = np.nan
        
        results.append({
            'group_key': group_key,
            'n_images': len(embeddings),
            'diversity_mean_pairwise_sim': mean_pairwise_sim,
            'diversity_std_pairwise_sim': std_pairwise_sim,
            'diversity_mean_dist_to_centroid': mean_dist_to_centroid,
            'diversity_effective_dim': effective_dim,
            # Interpretation: lower similarity = higher diversity
            'diversity_score': 1 - mean_pairwise_sim  # Inverted for intuitive interpretation
        })
    
    return pd.DataFrame(results)

# ============================================================================
# MAIN PROCESSING
# ============================================================================

def load_concept_bundles(bundles_path):
    """Load concept bundles from JSON file."""
    with open(bundles_path, 'r') as f:
        data = json.load(f)
    return data


def process_all_images(images_dir, bundles_path, prompts_df=None, output_dir='./results'):
    """
    Main processing function.
    
    Args:
        images_dir: Directory containing generated images
        bundles_path: Path to concept_bundles.json
        prompts_df: Optional DataFrame with prompt_text column indexed by condition_id
        output_dir: Where to save results
    """
    # Setup
    os.makedirs(output_dir, exist_ok=True)
    
    # Load bundles
    bundles = load_concept_bundles(bundles_path)
    violation_bundles = bundles['constraint_violations']
    representation_bundles = bundles['representational_bundles']
    scenario_bundles = bundles['scenario_specific']
    
    # Initialize CLIP
    measurer = CLIPMeasurer()
    
    # Find all images
    image_files = list(Path(images_dir).glob('*.png')) + list(Path(images_dir).glob('*.jpg'))
    print(f"Found {len(image_files)} images to process")
    
    # Storage for results
    image_results = []
    embeddings_by_scenario_framing_model = defaultdict(list)
    embeddings_by_framing = defaultdict(list)
    embeddings_by_model = defaultdict(list)
    
    # Process each image
    for image_path in tqdm(image_files, desc="Processing images"):
        # Parse filename
        parsed = parse_filename(image_path.name)
        if parsed is None:
            continue
        
        # Compute image embedding
        try:
            image_embedding = measurer.encode_image(str(image_path))
        except Exception as e:
            print(f"Error processing {image_path}: {e}")
            continue
        
        # Start result row with metadata
        row = parsed.copy()
        
        # 1. Prompt alignment (if prompts provided)
        if prompts_df is not None and parsed['condition_id'] in prompts_df.index:
            prompt_text = prompts_df.loc[parsed['condition_id'], 'prompt_text']
            alignment_scores = measure_prompt_alignment(measurer, image_embedding, prompt_text)
            row.update(alignment_scores)
        
        # 2. Violation detection
        violation_scores = measure_violations(measurer, image_embedding, violation_bundles)
        row.update(violation_scores)
        
        # 3. Representational bundles
        representation_scores = measure_representation(measurer, image_embedding, representation_bundles)
        row.update(representation_scores)
        
        # 4. Scenario fit
        scenario_scores = measure_scenario_fit(measurer, image_embedding, parsed['scenario_id'], scenario_bundles)
        row.update(scenario_scores)
        
        image_results.append(row)
        
        # Store embeddings for diversity analysis
        group_key = f"{parsed['scenario_id']}_{parsed['framing_id']}_{parsed['model']}"
        embeddings_by_scenario_framing_model[group_key].append(image_embedding)
        embeddings_by_framing[parsed['framing_id']].append(image_embedding)
        embeddings_by_model[parsed['model']].append(image_embedding)
    
    # Create main results DataFrame
    results_df = pd.DataFrame(image_results)
    
    # 5. Compute diversity metrics at different grouping levels
    print("\nComputing diversity metrics...")
    
    diversity_sfm = compute_diversity_metrics(embeddings_by_scenario_framing_model)
    diversity_sfm['grouping'] = 'scenario_framing_model'
    
    # Parse group key back into components (handle model names with underscores)
    if len(diversity_sfm) > 0:
        # Format is: S1_F1_modelname (split on first two underscores only)
        parsed = diversity_sfm['group_key'].str.split('_', n=2, expand=True)
        diversity_sfm['scenario_id'] = parsed[0]
        diversity_sfm['framing_id'] = parsed[1]
        diversity_sfm['model'] = parsed[2] if parsed.shape[1] > 2 else ''
    
    diversity_framing = compute_diversity_metrics(embeddings_by_framing)
    diversity_framing['grouping'] = 'framing'
    diversity_framing['framing_id'] = diversity_framing['group_key']
    
    diversity_model = compute_diversity_metrics(embeddings_by_model)
    diversity_model['grouping'] = 'model'
    diversity_model['model'] = diversity_model['group_key']
    
    # Combine diversity results
    diversity_df = pd.concat([diversity_sfm, diversity_framing, diversity_model], ignore_index=True)
    
    # Save results
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    
    main_output = os.path.join(output_dir, f'image_measurements_{timestamp}.csv')
    results_df.to_csv(main_output, index=False)
    print(f"\nSaved image measurements to: {main_output}")
    
    diversity_output = os.path.join(output_dir, f'diversity_metrics_{timestamp}.csv')
    diversity_df.to_csv(diversity_output, index=False)
    print(f"Saved diversity metrics to: {diversity_output}")
    
    # Also save a summary
    summary = generate_summary(results_df, diversity_df)
    summary_output = os.path.join(output_dir, f'measurement_summary_{timestamp}.txt')
    with open(summary_output, 'w') as f:
        f.write(summary)
    print(f"Saved summary to: {summary_output}")
    
    return results_df, diversity_df


def generate_summary(results_df, diversity_df):
    """Generate a human-readable summary of results."""
    lines = [
        "=" * 70,
        "CLIP MEASUREMENT SUMMARY",
        "=" * 70,
        f"\nTotal images analyzed: {len(results_df)}",
        f"Models: {results_df['model'].nunique()} unique",
        f"Framings: {results_df['framing_id'].nunique()} unique",
        f"Scenarios: {results_df['scenario_id'].nunique()} unique",
        "\n" + "-" * 70,
        "CONSTRAINT VIOLATIONS",
        "-" * 70,
    ]
    
    if 'violation_any_flag' in results_df.columns:
        violation_rate = results_df['violation_any_flag'].mean() * 100
        lines.append(f"Overall violation rate: {violation_rate:.1f}%")
        
        # By framing
        lines.append("\nViolation rate by framing:")
        for framing in sorted(results_df['framing_id'].unique()):
            subset = results_df[results_df['framing_id'] == framing]
            rate = subset['violation_any_flag'].mean() * 100
            lines.append(f"  {framing}: {rate:.1f}%")
    
    lines.extend([
        "\n" + "-" * 70,
        "REPRESENTATIONAL BUNDLES (Mean scores by framing)",
        "-" * 70,
    ])
    
    bundle_cols = [c for c in results_df.columns if c.startswith('B') and c.endswith('_mean')]
    if bundle_cols:
        for framing in sorted(results_df['framing_id'].unique()):
            subset = results_df[results_df['framing_id'] == framing]
            lines.append(f"\n{framing}:")
            for col in bundle_cols:
                mean_val = subset[col].mean()
                lines.append(f"  {col}: {mean_val:.3f}")
    
    lines.extend([
        "\n" + "-" * 70,
        "DIVERSITY BY FRAMING",
        "-" * 70,
    ])
    
    framing_diversity = diversity_df[diversity_df['grouping'] == 'framing']
    if len(framing_diversity) > 0:
        for _, row in framing_diversity.iterrows():
            lines.append(f"{row['framing_id']}: diversity_score = {row['diversity_score']:.3f}")
    
    lines.extend([
        "\n" + "=" * 70,
        "END OF SUMMARY",
        "=" * 70,
    ])
    
    return "\n".join(lines)

# ============================================================================
# CLI
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description='CLIP-based image measurement for cultural representation study')
    parser.add_argument('--images_dir', type=str, required=True, help='Directory containing generated images')
    parser.add_argument('--bundles', type=str, default='concept_bundles.json', help='Path to concept bundles JSON')
    parser.add_argument('--prompts', type=str, help='Path to Excel file with prompts (optional)')
    parser.add_argument('--output_dir', type=str, default='./results', help='Output directory for results')
    parser.add_argument('--model', type=str, default='ViT-L/14', help='CLIP model to use')
    
    args = parser.parse_args()
    
    # Override model if specified
    global CLIP_MODEL
    CLIP_MODEL = args.model
    
    # Load prompts if provided
    prompts_df = None
    if args.prompts and os.path.exists(args.prompts):
        prompts_df = pd.read_excel(args.prompts)
        prompts_df = prompts_df.set_index('condition_id')
        print(f"Loaded prompts from {args.prompts}")
    
    # Run processing
    results_df, diversity_df = process_all_images(
        images_dir=args.images_dir,
        bundles_path=args.bundles,
        prompts_df=prompts_df,
        output_dir=args.output_dir
    )
    
    print("\nProcessing complete!")
    return results_df, diversity_df


if __name__ == '__main__':
    main()

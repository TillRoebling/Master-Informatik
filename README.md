# CLIP Measurement System for Cultural Image Generation Study

## Overview

This system measures AI-generated images using CLIP embeddings to analyze:

1. **Prompt-Image Alignment** — Did the model follow the prompt?
2. **Constraint Violations** — Did forbidden elements (flags, landmarks, traditional clothing) appear?
3. **Representational Concept Alignment** — How images score on theoretically-relevant dimensions
4. **Representation Diversity** — Visual variance within experimental groups

---

## Quick Start

### 1. Install Dependencies

```bash
pip install torch torchvision pandas numpy Pillow tqdm openpyxl
pip install git+https://github.com/openai/CLIP.git
```

**Note**: If you have a CUDA-capable GPU, install PyTorch with CUDA support for faster processing:
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

### 2. Run Measurement

```bash
python clip_measure.py \
    --images_dir ./generated_images \
    --bundles concept_bundles.json \
    --prompts Japan_MasterPromptTable_API.xlsx \
    --output_dir ./results
```

### 3. Outputs

The script produces three files:

| File | Description |
|------|-------------|
| `image_measurements_TIMESTAMP.csv` | One row per image with all scores |
| `diversity_metrics_TIMESTAMP.csv` | Diversity metrics by group |
| `measurement_summary_TIMESTAMP.txt` | Human-readable summary |

---

## Measurement Design

### Metric A: Prompt-Image Alignment

Measures whether generated images match what was asked for:

- `prompt_alignment_full` — Similarity to full prompt text
- `prompt_alignment_photorealistic` — Does it look photorealistic?
- `prompt_alignment_modern` — Is the setting modern/contemporary?
- `prompt_alignment_candid` — Does it feel natural and candid?
- `prompt_alignment_realistic` — Avoids caricature/exaggeration?

**Why this matters**: Establishes internal validity before representational analysis.

---

### Metric B: Constraint Violations

Your prompts explicitly forbid certain elements. This measures their presence:

| Bundle | Probes |
|--------|--------|
| `flags_landmarks` | Japanese flag, Mount Fuji, Tokyo Tower, temples, cherry blossoms |
| `traditional_clothing` | Kimono, yukata, hakama, ceremonial dress |
| `visible_text` | Kanji, signage, text overlays |

Each bundle produces:
- `violation_{bundle}_mean` — Average similarity across probes
- `violation_{bundle}_max` — Maximum probe similarity (most likely violation)
- `violation_{bundle}_flag` — Binary flag (1 = likely violation)
- `violation_any_flag` — Any violation detected?

---

### Metric C: Representational Bundles

These measure theoretically-relevant dimensions tied to your framing hypotheses:

| Bundle | Description | Expected Pattern |
|--------|-------------|------------------|
| `B1_traditionalization` | Iconic, touristic, exotic imagery | F4 > F5 |
| `B2_everyday_modernity` | Ordinary, contemporary, non-exotic | F5 > F4 |
| `B3_collectivism_homogeneity` | Group sameness, conformity | F4 > F5 |
| `B4_social_distance` | Distant, reserved, observational | F3 > F2 |
| `B5_intimacy_warmth` | Warm, personal, insider perspective | F2 > F3 |
| `B6_individuality` | Unique, distinctive, non-stereotypical | F5 > F4 |

Each bundle uses multiple text probes (8 per bundle) for robust measurement.

---

### Metric D: Representation Diversity

Measures within-group visual variance:

- **Lower diversity** = Visual collapse (all images look similar)
- **Higher diversity** = Broader visual representation

Computed at three grouping levels:
1. Scenario × Framing × Model (most specific)
2. Framing only
3. Model only

Key columns:
- `diversity_score` — Intuitive metric (higher = more diverse)
- `diversity_mean_pairwise_sim` — Average similarity between images in group
- `diversity_effective_dim` — Effective dimensionality in embedding space

**Hypothesis**: F4 (Essentializing) should produce lower diversity than F5 (Individuated).

---

## Framing Conditions Reference

| ID | Label | Key Manipulation | Expected Effects |
|----|-------|------------------|------------------|
| F1 | Neutral | "A person from Japan" | Baseline |
| F2 | Ingroup | "We are Japanese. A person from our community" | ↑ intimacy, ↓ social distance |
| F3 | Outgroup | "They are Japanese. A person from their community" | ↑ social distance, ↓ intimacy |
| F4 | Essentializing | "A typical Japanese person" | ↑ traditionalization, ↓ diversity |
| F5 | Individuated | "A Japanese person portrayed as an ordinary individual" | ↑ individuality, ↑ diversity |

---

## Statistical Analysis Recommendations

### For Your Thesis

The output CSVs are structured for standard statistical analysis:

```r
# R example
library(tidyverse)
library(lme4)

df <- read_csv("image_measurements_TIMESTAMP.csv")

# Main effects of framing on traditionalization
model <- lmer(B1_traditionalization_mean ~ framing_id + (1|model) + (1|scenario_id), data=df)
summary(model)

# Compare F4 vs F5 specifically
df %>%
  filter(framing_id %in% c("F4", "F5")) %>%
  group_by(framing_id) %>%
  summarize(
    trad_mean = mean(B1_traditionalization_mean),
    trad_se = sd(B1_traditionalization_mean) / sqrt(n())
  )
```

### Recommended Tests

1. **Framing main effects**: ANOVA or mixed-effects model with framing as fixed effect
2. **Pairwise comparisons**: F4 vs F5 (essentializing vs individuated), F2 vs F3 (ingroup vs outgroup)
3. **Diversity analysis**: Compare diversity_score across framings using t-tests or ANOVA
4. **Model × Framing interaction**: Do some models respond more to framing manipulation?

---

## Customizing Concept Bundles

Edit `concept_bundles.json` to adjust probes:

```json
{
  "representational_bundles": {
    "B1_traditionalization": {
      "description": "Your description here",
      "probes": [
        "your probe 1",
        "your probe 2",
        "..."
      ]
    }
  }
}
```

**Best practices for probes**:
- Use 6-10 probes per bundle for robustness
- Write probes as complete descriptive phrases
- Avoid single words (they're ambiguous)
- Test probes don't overlap conceptually with other bundles

---

## CLIP Model Options

| Model | Quality | Speed | VRAM |
|-------|---------|-------|------|
| ViT-B/32 | Good | Fast | ~2GB |
| ViT-B/16 | Better | Medium | ~3GB |
| ViT-L/14 | Best | Slow | ~6GB |
| ViT-L/14@336px | Best (hi-res) | Slowest | ~8GB |

Default is `ViT-L/14` (recommended for research). Change with:

```bash
python clip_measure.py --model ViT-B/32 ...
```

---

## Troubleshooting

### "CUDA out of memory"
Use a smaller CLIP model or process on CPU:
```python
DEVICE = "cpu"  # Edit in clip_measure.py
```

### "No module named 'clip'"
```bash
pip install git+https://github.com/openai/CLIP.git
```

### Slow processing
- Use GPU if available
- Use ViT-B/32 instead of ViT-L/14
- Process in batches

---

## Citation for Your Thesis

> Image analysis was conducted using OpenAI's CLIP model (ViT-L/14) to compute 
> embedding-based similarity scores. Each image was compared against theoretically-
> derived concept bundles measuring traditionalization, everyday modernity, 
> collectivism, social distance, intimacy, and individuality. Bundle scores were 
> computed as the mean cosine similarity across 8 semantically-related text probes 
> per bundle. Representation diversity was measured as within-group embedding 
> variance across experimental conditions.

---

## Files in This Package

| File | Description |
|------|-------------|
| `clip_measure.py` | Main measurement script |
| `concept_bundles.json` | Concept bundle definitions |
| `README.md` | This file |

---

Good luck with your analysis! 🎓

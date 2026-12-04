# Week 14 — Can Stable Diffusion draw a correct medical image?

Text-to-image generation of chest X-rays and brain MRI, checked with CLIP Score **and a manual anatomical review**.

| Item | Detail |
|---|---|
| Model | [`stable-diffusion-v1-5/stable-diffusion-v1-5`](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5) (Diffusers) |
| Evaluation | CLIP Score (`openai/clip-vit-base-patch16`), CLIP zero-shot image-type check, manual anatomy review |
| Comparison | Real chest X-rays from `hf-vision/chest-xray-pneumonia` |
| Experiments | Medical prompts × 4 seeds, prompt engineering, steps, guidance scale, seed reproducibility |

## Results

| Image | CLIP Score | Heart and rib cage visible (manual) |
|---|---|---|
| Real chest X-ray | 35.4 / 35.9 | — |
| Generated: normal CXR | 29.9 | 0 / 4 |
| Generated: RLL pneumonia | 28.6 | 0 / 4 |
| Generated: left pneumothorax | 27.7 | 0 / 4 |
| Generated: brain MRI tumor | 30.7 | Not an axial FLAIR slice, no tumor |

- Prompt short → specific → + negative: CLIP 26.3 → 28.4 → 28.1
- Same seed twice: pixel difference 0.000 (vs 71.3 for a different seed)

## Key findings
- **No heart or rib cage in any of the 12 chest images.** The model draws "X-ray–style art", not radiographs; disease words did not change the image.
- CLIP Score reads style, not anatomy: the rough 5-step image scored highest (30.2), and CLIP labelled the art as X-rays. Expert human review is still required.
- A medical domain-adapted model (e.g. Stanford RoentGen) would be needed; realistic fake medical images also raise fraud and data-integrity risks.

## Files
- `14주차_실습_StableDiffusion_MedicalImage.ipynb` — notebook with outputs
- `w14_outputs/` — generated images, figures and result CSVs

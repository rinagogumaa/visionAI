# Week 13 — Medical VQA: Does the model really look at the scan?

Radiology image + question → answer, with a **language-bias test** (real scan vs blank image vs another patient's scan).

| Item | Detail |
|---|---|
| Data | [`flaviagiammarino/vqa-rad`](https://huggingface.co/datasets/flaviagiammarino/vqa-rad) — clinician-written QA on radiology images |
| Models | `dandelin/vilt-b32-finetuned-vqa` (zero-shot), `Salesforce/blip-vqa-base` (zero-shot + fine-tuned) |
| Metrics | Closed (yes/no) / Open / Overall accuracy, answer-kept rate under image removal |
| XAI | Question → image cross-attention |

## Results (test, 451 questions)

| Model | Closed | Open | Overall |
|---|---|---|---|
| Question-only baseline (no image) | 0.550 | 0.07 | 0.337 |
| ViLT zero-shot | 0.498 | 0.03 | 0.290 |
| BLIP zero-shot | 0.558 | 0.05 | 0.333 |
| **BLIP fine-tuned** | **0.665** | **0.17** | **0.446** |

**Language-bias test (BLIP fine-tuned):** real scan 0.665 → blank image 0.641 → another patient's scan 0.590 (closed accuracy). Most of the accuracy comes from the question, not the image.

## Key findings
- Zero-shot models were no better than a baseline that never sees the image.
- Different questions on the same scan produced identical attention maps, focused on burned-in text and image edges, not anatomy.
- Anatomically impossible answers (e.g. "right lateral ventricle" on an abdominal CT).
- Limitation: 202 of 203 test images also appear in the training set (known VQA-RAD overlap).

## Files
- `13주차_실습_Medical_VQA_LanguageBias.ipynb` — notebook with outputs
- `w13_outputs/` — figures and result CSVs

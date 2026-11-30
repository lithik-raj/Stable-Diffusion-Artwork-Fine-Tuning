# Stable Diffusion Artwork Fine-Tuning (LoRA & BLIP)

**Domain-specific diffusion model fine-tuning using Low-Rank Adaptation (LoRA), BLIP automated captioning, and PyTorch Diffusers.**

[![GitHub Repository](https://img.shields.io/badge/GitHub-Repository-181717?style=for-the-badge&logo=github)](https://github.com/lithik-raj/Stable-Diffusion-Artwork-Fine-Tuning)
[![Deploy with Vercel](https://img.shields.io/badge/Deploy%20with-Vercel-black?style=for-the-badge&logo=vercel)](https://vercel.com/new/clone?repository-url=https://github.com/lithik-raj/Stable-Diffusion-Artwork-Fine-Tuning)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-Vercel%20Production-1f2937?style=for-the-badge&logo=vercel)](https://stable-diffusion-artwork-fine-tunin.vercel.app)
![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg?style=for-the-badge)

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![Diffusers](https://img.shields.io/badge/Diffusers-HuggingFace-FFD21E?style=flat-square&logo=huggingface&logoColor=black)
![PEFT](https://img.shields.io/badge/PEFT-LoRA-8B5CF6?style=flat-square)
![BLIP](https://img.shields.io/badge/BLIP-Salesforce-00A4E4?style=flat-square)

---

## Live Deployments & Quick Links

| Resource | Direct Link | Description |
|---|---|---|
| **GitHub Repository** | [github.com/lithik-raj/Stable-Diffusion-Artwork-Fine-Tuning](https://github.com/lithik-raj/Stable-Diffusion-Artwork-Fine-Tuning) | Training notebook, Flask inference studio, and configs |
| **Vercel Live Application** | [stable-diffusion-artwork-fine-tunin.vercel.app](https://stable-diffusion-artwork-fine-tunin.vercel.app) | Live interactive artwork synthesis studio |
| **Vercel 1-Click Deploy** | [Deploy to Vercel](https://vercel.com/new/clone?repository-url=https://github.com/lithik-raj/Stable-Diffusion-Artwork-Fine-Tuning) | Instant cloud web deployment |

---

## Executive Summary

Base foundational latent diffusion models (such as vanilla Stable Diffusion v1.5) produce generic imagery across broad domains, but often fail to faithfully capture cohesive painterly styles, expressive brushstrokes, impasto texture, and curated color palettes.

This project delivers an end-to-end generative AI pipeline that adapts **Stable Diffusion** to an artistic domain using **Low-Rank Adaptation (LoRA)** and **BLIP (Bootstrapping Language-Image Pre-training)** captioning. By freezing base transformer attention weights and training low-rank decomposition matrices ($r=8, \alpha=16$), the pipeline achieves fast convergence and style fidelity on consumer GPU hardware.

---

## Architecture & Methodology

```mermaid
flowchart LR
    Dataset["Raw Artwork Images"] --> BLIP["BLIP Vision-Language Model\n(Automated Captioning)"]
    BLIP --> Pairs["(Image, Text Prompt) Pairs"]
    Pairs --> Tokenizer["CLIP Tokenizer\n(Text Embeddings)"]
    Tokenizer --> UNet["UNet Cross-Attention Layers\n(Frozen Base Weights)"]
    UNet --> LoRA["LoRA Injected Adapters\n(Rank r=8, Alpha=16)"]
    LoRA --> Loss["Noise Prediction Loss\n(MSE / AdamW Optimizer)"]
    Loss --> Sampler["DPMSolverMultistep Sampling"]
    Sampler --> Output["High-Resolution Artwork Canvas"]
```

---

## Interactive Web Studio

The deployed Flask web studio (`app.py` + `index.html`) provides live prompt-driven artwork synthesis with adjustable guidance scale (CFG), denoising steps, random/fixed seeds, and model conditioning weights:

- **Direct GPU Space Race**: Streams live Gradio inference results across fast diffusion backends.
- **Server Relay (`/api/fast`)**: Concurrent Flask backend fallback when direct browser requests are throttled.
- **Distributed Cluster Fallback (`/api/horde/start`, `/api/horde/status/<id>`)**: Asynchronous AI Horde queue polling for reliable fallback generation.

---

## Execution & Colab Reproduction

1. Open `Stable_Diffusion_Artwork_FineTuning.ipynb` in [Google Colab](https://colab.research.google.com).
2. Set the hardware runtime to **GPU (T4 / A100)**.
3. Install required training dependencies:
   ```bash
   pip install -r requirements-gpu.txt
   ```
4. Run all cells to execute BLIP captioning, LoRA rank injection, and fine-tuning.

---

## Local Web Server & Vercel Deployment

Run the web studio locally with Python 3.10+:

```bash
pip install -r requirements.txt
python app.py
```

For Vercel deployment, the repository is configured with `vercel.json` and `api/index.py` (`@vercel/python`):

1. Open [vercel.com/new](https://vercel.com/new)
2. Import `Stable-Diffusion-Artwork-Fine-Tuning`
3. Click **Deploy**

---

## License & Author

- **Author**: [Lithik Raj](https://github.com/lithik-raj)
- **License**: [MIT](LICENSE)

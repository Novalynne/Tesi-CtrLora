<center>
<h1>[University of Florence - UNIFI] Thesis on the Generation of Armchairs and Sofas using ControlLoRA Version 3 by HighCWu</h1>
<a href="https://huggingface.co/HighCWu/control-lora-v3">[Models]</a> | 
<a href="https://huggingface.co/spaces/HighCWu/control-lora-v3">[Spaces]</a>
</center>

---

## Overview

This repository contains modifications and additions to the original **ControlLoRA Version 3** project by HighCWu. The goal is to generate images of armchairs and sofas and provide APIs that can be called from a Django WebApp.

---

## Additions to the Original Repository

1. **`server.py`**  
   - Implements image generation and training APIs to interact with a Django WebApp.

2. **`output/` Directory**  
   - Stores all training outputs in case the push to HuggingFace fails.

3. **Deployment on RunPod AI**  
   - I used a **RTX 3090 Pod** on [RunPod AI](https://www.runpod.io/) to run the server.

---

## How to Run the Server on RunPod

Follow these steps to set up your pod and start the server:

1. **Enable Global Networking**  
   - Go to your pod details and enable **Global Networking**. This provides the URL for all API calls.

2. **Expose Port 3000**  
   - Edit your pod configuration to expose **port 3000** for HTTP services.

3. **Clone Repository and Install Dependencies**  
   Open a notebook on your pod and run:

   ```bash
   # do the rm command only if you've already cloned this repository once
   %rm -r Tesi-CtrLora
   !git clone https://github.com/Novalynne/Tesi-CtrLora.git
   %cd Tesi-CtrLora
   !pip install -r requirements.txt
   !python server.py

## Citation

    @software{wu2024controllorav3,
        author = {Wu Hecong},
        month = {7},
        title = {{ControlLoRA Version 3: LoRA Is All You Need to Control the Spatial Information of Stable Diffusion}},
        url = {https://github.com/HighCWu/control-lora-3},
        version = {1.0.0},
        year = {2024}
    }




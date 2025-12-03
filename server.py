import uvicorn
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import JSONResponse
from fastapi.responses import FileResponse
from io import BytesIO
import base64
import numpy as np
import torch
import time
import os, shutil, subprocess, threading, json
from PIL import Image

# IMPORT FROM HIGWU PROJECT
from model import UNet2DConditionModelEx
from pipeline import StableDiffusionControlLoraV3Pipeline
from diffusers import UniPCMultistepScheduler

# =========================================
# FASTAPI INSTANCE
# =========================================
app = FastAPI(title="RunPod Image Generator & Training Server")

# -----------------------------------------
# GLOBAL CACHE FOR MODELS/PIPELINE
# -----------------------------------------
cached_pipes = {}   # avoids slow installations

def load_generation_pipeline(model_name, lora_weight):
    """
    Carica U-Net + Pipeline + LoRA una sola volta
    """
    unet = UNet2DConditionModelEx.from_pretrained(
        model_name, subfolder="unet", torch_dtype=torch.float16
    )
    unet = unet.add_extra_conditions(["canny"])

    pipe = StableDiffusionControlLoraV3Pipeline.from_pretrained(
        model_name,
        unet=unet,
        torch_dtype=torch.float16
    )

    pipe.load_lora_weights(lora_weight)
    pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config)
    pipe.enable_model_cpu_offload()

    return pipe

# =========================================
# ENDPOINT /generate
# =========================================
@app.post("/generate")
async def generate_image(
    canvas_image: UploadFile = File(...),           
    prompt: str = Form(...),
    negative_prompt: str = Form(""),
    model_choice: str = Form(...),
    lora_weight: str = Form(...),
    guidance_scale: float = Form(6),
    conditioning_scale: float = Form(0.7),
    num_steps: int = Form(20)
):
    """
    Generate an image with all the inputs from the user on the website form
    """
    # Reads the image from the frontend
    image_bytes = await canvas_image.read()
    combined_image = Image.open(BytesIO(image_bytes)).convert("RGB")

    # Load or cache pipeline
    key = f"{model_choice}|{lora_weight}"
    if key not in cached_pipes:
        cached_pipes[key] = load_generation_pipeline(model_choice, lora_weight)
    pipe = cached_pipes[key]

    # Generate image
    generator = torch.manual_seed(0)
    result = pipe(
        prompt,
        negative_prompt=negative_prompt,
        num_inference_steps=num_steps,
        guidance_scale=guidance_scale,
        extra_condition_scale=conditioning_scale,
        generator=generator,
        image=combined_image
    ).images[0]

    # Convert the file to base64
    buffered = BytesIO()
    result.save(buffered, format="PNG")
    img_str = base64.b64encode(buffered.getvalue()).decode()

    return JSONResponse({
        "status": "success",
        "image_base64": img_str
    })

BASE_DIR = os.path.dirname(os.path.abspath(__file__))  # directory dove c'è server.py
OUTPUT_DIR = os.path.join(BASE_DIR, "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# stato dei job: name -> {"status": ..., "hf_url": ...}
training_jobs = {}

# =========================================
# ENDPOINT /train
# =========================================
@app.post("/train")
async def train_lora(
    name: str = Form(...),
    base_model: str = Form(...),
    steps: int = Form(...),
    rank: int = Form(16),
    lr: float = Form(0.0001),
    huggingFace_dataset: str = Form(...),
    hub_model_id: str = Form(...),
    hub_token: str = Form(...),
):
    """
    Starts LoRA training and publishes weights to HuggingFace
    Returns the final model URL
    """
    output_dir = os.path.join(OUTPUT_DIR, name)
    os.makedirs(output_dir, exist_ok=True)

    # registra job in memoria
    training_jobs[name] = {"status": "running", "hf_url": f"https://huggingface.co/{hub_model_id}"}

    # comando training
    TRAIN_CMD = [
        "accelerate", "launch", "train.py",
        "--pretrained_model_name_or_path", base_model,
        "--output_dir", output_dir,
        "--tracker_project_name", f"{name}_tracker",
        "--dataset_name", huggingFace_dataset,
        "--proportion_empty_prompts", "0.1",
        "--conditioning_image_column", "guide",
        "--image_column", "image",
        "--caption_column", "text",
        "--rank", str(rank),
        "--lora_adapter_name", name,
        "--init_lora_weights", "gaussian",
        "--loraplus_lr_ratio", "1.0",
        "--half_or_full_lora", "half_skip_attn",
        "--extra_lora_rank_modules", "conv_in",
        "--extra_lora_ranks", "64",
        "--resolution", "512",
        "--learning_rate", str(lr),
        "--seed", "42",
        "--train_batch_size", "4",
        "--gradient_accumulation_steps", "1",
        "--mixed_precision", "fp16",
        "--checkpointing_steps", "200",
        "--max_train_steps", str(steps),
        "--resume_from_checkpoint", "latest",
        "--push_to_hub",
        "--hub_model_id", hub_model_id,
        "--hub_token", hub_token
    ]

    def run_training():
        try:
            proc = subprocess.Popen(TRAIN_CMD)
            proc.wait()
            if proc.returncode == 0:
                training_jobs[name]["status"] = "completed"
            else:
                training_jobs[name]["status"] = "failed"
        except Exception as e:
            training_jobs[name]["status"] = "failed"

    threading.Thread(target=run_training, daemon=True).start()

    return JSONResponse({
        "status": "started",
        "name": name,
        "hf_url": training_jobs[name]["hf_url"]
    })


# =========================================
# ENDPOINT /status
# =========================================
@app.get("/status/{name}")
async def status(name: str):
    if name not in training_jobs:
        return JSONResponse({"status": "not_found"})
    return JSONResponse(training_jobs[name])

# =========================================
# RUN SERVER
# =========================================
if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=3000)

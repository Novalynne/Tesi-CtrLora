import uvicorn
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import JSONResponse
from io import BytesIO
import base64
import numpy as np
import torch
from PIL import Image

# IMPORT DAL PROGETTO DI HIGWU
from model import UNet2DConditionModelEx
from pipeline import StableDiffusionControlLoraV3Pipeline
from diffusers import UniPCMultistepScheduler

# =========================================
# FASTAPI INSTANCE
# =========================================
app = FastAPI(title="RunPod Image Generator & Training Server")

# -----------------------------------------
# GLOBAL CACHE PER MODELLI/PIPELINE
# -----------------------------------------
cached_pipes = {}   # evita ricariche lente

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
    canvas_image: UploadFile = File(...),           # il canvas combinato modificato dall’utente
    prompt: str = Form(...),
    negative_prompt: str = Form(""),
    model_choice: str = Form(...),
    lora_weight: str = Form(...),
    guidance_scale: float = Form(6),
    conditioning_scale: float = Form(0.7),
    num_steps: int = Form(20)
):
    """
    Genera immagine usando il canvas modificato dall’utente come guida
    """
    # 1️⃣ Leggi l'immagine inviata dal frontend
    image_bytes = await canvas_image.read()
    combined_image = Image.open(BytesIO(image_bytes)).convert("RGB")

    # 2️⃣ Load o cache pipeline
    key = f"{model_choice}|{lora_weight}"
    if key not in cached_pipes:
        cached_pipes[key] = load_generation_pipeline(model_choice, lora_weight)
    pipe = cached_pipes[key]

    # 3️⃣ Genera immagine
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

    # Converti in base64
    buffered = BytesIO()
    result.save(buffered, format="PNG")
    img_str = base64.b64encode(buffered.getvalue()).decode()

    return JSONResponse({
        "status": "success",
        "image_base64": img_str
    })

# =========================================
# ENDPOINT /train
# =========================================
@app.post("/train")
async def train_lora(
    name: str = Form(...),
    base_model: str = Form(...),
    steps: int = Form(...),
    rank: int = Form(...),
    lr: float = Form(...),
    huggingFace_dataset: str = Form(...)
):
    """
    Avvia il training LoRA sul pod
    """
    import subprocess

    TRAIN_CMD = f"""
    accelerate launch train.py \
     --pretrained_model_name_or_path={base_model} \
     --output_dir="/workspace/output/{name}" \
     --tracker_project_name={name} \
     --dataset_name="{huggingFace_dataset}" \
     --proportion_empty_prompts=0.1 \
     --conditioning_image_column=guide \
     --image_column=image \
     --caption_column=text \
     --rank={rank} \
     --learning_rate={lr} \
     --max_train_steps={steps} \
     --train_batch_size=4 \
     --gradient_accumulation_steps=1 \
     --mixed_precision=fp16 \
     --checkpointing_steps=200 \
     --seed=42 \
     --push_to_hub \
     --hub_model_id="urllamadrama/{name}"
    """

    subprocess.Popen(TRAIN_CMD, shell=True)

    return {"status": "training_started", "name": name}


# =========================================
# RUN SERVER
# =========================================
if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=3000)

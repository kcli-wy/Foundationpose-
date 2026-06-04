from io import BytesIO
import importlib.util

from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import JSONResponse
import uvicorn
import torch
import argparse
from typing import List
from PIL import Image
from transformers import AutoProcessor, AutoModelForImageTextToText, BitsAndBytesConfig
from qwen_vl_utils import process_vision_info


def _bitsandbytes_available():
    return importlib.util.find_spec("bitsandbytes") is not None


############################################
# Define Qwen2-VL Model
############################################
class Qwen2VLModel:
    def __init__(
            self, 
            weight_path: str, 
            device_map: str = "auto",
            accelerate: bool = False,
            quantization: str = "none",
    ):
        model_kwargs = {
            "pretrained_model_name_or_path": weight_path,
            "device_map": device_map,
        }
        quantization_config = self._build_quantization_config(quantization)
        if quantization_config is not None:
            model_kwargs["quantization_config"] = quantization_config
            if accelerate:
                model_kwargs["attn_implementation"] = "flash_attention_2"
        elif accelerate:
            model_kwargs["torch_dtype"] = torch.bfloat16
            model_kwargs["attn_implementation"] = "flash_attention_2"
        else:
            model_kwargs["torch_dtype"] = "auto"

        self.model = AutoModelForImageTextToText.from_pretrained(**model_kwargs)
        print(self.model.dtype)
        self.processor = AutoProcessor.from_pretrained(
                pretrained_model_name_or_path=weight_path,
        )

    @staticmethod
    def _build_quantization_config(quantization: str):
        if quantization == "none":
            return None
        if not _bitsandbytes_available():
            raise RuntimeError("Qwen quantization requires bitsandbytes. Install bitsandbytes before using --quantization 4bit or 8bit.")
        if quantization == "4bit":
            return BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
            )
        if quantization == "8bit":
            return BitsAndBytesConfig(load_in_8bit=True)
        raise ValueError("quantization should be one of: none, 4bit, 8bit.")

    def infer(
            self,
            images: List[Image.Image],
            text: str, 
    )->str:
        message = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "image": image,
                    }
                    for image in images
                ] + [
                    {
                        "type": "text", 
                        "text": text,
                    },
                ]
            }
        ]

        templated_text = self.processor.apply_chat_template(
            message, tokenize=False, add_generation_prompt=True
        )
        image_inputs, video_inputs = process_vision_info(message)
        inputs = self.processor(
            text=[templated_text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        )
        inputs = inputs.to("cuda")

        generated_ids = self.model.generate(**inputs, max_new_tokens=128)
        generated_ids_trimmed = [
            out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        output_text = self.processor.batch_decode(
            generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )

        return output_text
        

############################################
# Release Web API
############################################
app = FastAPI(title="Qwen2-VL Web API")

async def read_uploaded_images(uploaded_images: List[UploadFile]) -> List[Image.Image]:
    images = []
    for uploaded_image in uploaded_images:
        image_bytes = await uploaded_image.read()
        image = Image.open(BytesIO(image_bytes)).convert("RGB")
        images.append(image)
    return images

@app.post("/qwen2_vl")
async def generate_bounding_box(
    images: List[UploadFile] = File(...),
    text_input: str = Form(...),
):
    try:
        pil_images = await read_uploaded_images(images)
        output_text = qwen2_vl_model.infer(
            images=pil_images,
            text=text_input,
        )
        # bbox = _parse_qwen2_vl_output(output_text)
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})
    
    return {"output": output_text}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the SAM Web API")
    parser.add_argument("--weight_path", type=str, default="Qwen2-VL/pretrained_checkpoints/Qwen3-VL-4B-Instruct", help="The Qwen-VL weights")
    parser.add_argument("--accelerate_or_not", type=bool, default=False, help="Run Qwen with half precise and low CUDA memory. Though save the CUDA memory, it may decrease the correctness of the inference result.")
    parser.add_argument("--quantization", type=str, choices=["none", "4bit", "8bit"], default="4bit", help="Quantize Qwen with bitsandbytes. Use 4bit or 8bit to reduce CUDA memory.")
    parser.add_argument("--port", type=int, default=9003, help="Which port you want deploy your web api on")
    args = parser.parse_args()

    # Initialize Qwen-VL model with the checkpoint path
    qwen2_vl_model = Qwen2VLModel(
        weight_path = args.weight_path,
        accelerate=args.accelerate_or_not,
        quantization=args.quantization,
    )

    # Start the server
    uvicorn.run(app, host="192.168.5.8", port=args.port)

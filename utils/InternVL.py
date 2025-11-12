import math
import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image
from torchvision.transforms.functional import InterpolationMode
from transformers import AutoModel, AutoTokenizer, AutoConfig
import gc
import logging
import sys

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s: %(message)s')
logger = logging.getLogger(__name__)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

def build_transform(input_size=448):
    """
    Create a consistent image transformation pipeline
    """
    MEAN, STD = IMAGENET_MEAN, IMAGENET_STD
    transform = T.Compose([
        T.Lambda(lambda img: img.convert('RGB') if img.mode != 'RGB' else img),
        T.Resize((input_size, input_size), interpolation=InterpolationMode.BICUBIC),
        T.ToTensor(),
        T.Normalize(mean=MEAN, std=STD)
    ])
    return transform

def preprocess_image(img, input_size=448):
    """
    Unified image preprocessing method that handles both file paths and PIL Images
    """
    # If input is a file path, open the image
    if isinstance(img, str):
        img = Image.open(img).convert('RGB')
    
    # Ensure image is a PIL Image
    if not isinstance(img, Image.Image):
        raise ValueError("Input must be a file path or PIL Image")
    
    # Create transform
    transform = build_transform(input_size)
    
    # Apply transform and add batch dimension
    pixel_values = transform(img).unsqueeze(0)
    
    return pixel_values

def log_cuda_memory(context=''):
    """
    Log current CUDA memory usage with optional context
    """
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated() / 1024**2
        reserved = torch.cuda.memory_reserved() / 1024**2
        # logger.info(f"{context} - CUDA Memory Allocated: {allocated:.2f} MB")
        # logger.info(f"{context} - CUDA Memory Cached: {reserved:.2f} MB")
        return allocated, reserved
    return 0, 0

def aggressive_cuda_cleanup():
    """
    Perform aggressive CUDA memory cleanup
    """
    try:
        # Clear CUDA cache
        torch.cuda.empty_cache()
        
        # Force Python garbage collection
        gc.collect()
        
        # Additional CUDA-specific cleanup
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.ipc_collect()
    except Exception as e:
        logger.error(f"Error during CUDA cleanup: {e}")

def ini_Model(force_reinit=False):
    """
    Initialize the InternVL model with consistent settings and optional forced reinitialization
    """
    global _model, _tokenizer, _generation_config
    
    try:
        # Check if model exists and force reinitialization is requested
        if force_reinit or 'model' not in globals():
            path = 'OpenGVLab/InternVL3-8B'
            _model = AutoModel.from_pretrained(
                path,
                torch_dtype=torch.bfloat16,
                load_in_8bit=False,
                low_cpu_mem_usage=True,
                use_flash_attn=True,
                trust_remote_code=True,
                device_map="auto").eval()
            _tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=True, use_fast=False)
            _tokenizer.pad_token = _tokenizer.eos_token
            _generation_config = dict(max_new_tokens=1024, do_sample=True, pad_token_id=_tokenizer.pad_token_id)
        
        return _model, _tokenizer, _generation_config
    
    except Exception as e:
        logger.error(f"Model initialization error: {e}")
        raise

# def Gen_Caption(model, tokenizer, generation_config, scene_text, img=None, input_size=448, memory_threshold_mb=19000):
#     """
#     Robust image captioning function with enhanced memory management and monitoring
#     """
#     try:
#         # Aggressive memory cleanup before processing
#         aggressive_cuda_cleanup()
        
#         # Preprocess the image
#         if img is None:
#             raise ValueError("Image must be provided")
        
#         # Preprocess image and move to GPU with context management
#         with torch.no_grad():
#             pixel_values = preprocess_image(img, input_size).to(torch.bfloat16).cuda()
            
#             # Standardize the question format
#             question = f'<image>\nYou are an expert image captioner specializing in scene text. Generate a 4-to-6-sentence caption to describe the provided image, the text shown in the scene is "{scene_text}". The caption needs to include the following details: camera position (Angle, shot type, orientation), Verbatim every visible text snippet, Text Attributes (font style, color, size, orientation), Placement (e.g. bottom-left, top-center), Foreground and Background Description.'
            
#             # Generate response
#             response = model.chat(tokenizer, pixel_values, question, generation_config)
#         return response

#     except RuntimeError as e:
#         if "CUDA out of memory" in str(e):
#             logger.error("CUDA out of memory error occurred")
#             log_cuda_memory('OOM Error')
            
#             # Force model reinitialization
#             model, tokenizer, generation_config = ini_Model(force_reinit=True)
        
#         # Return a default response to allow loop continuation
#         return f"Caption generation failed: {str(e)}"

#     except Exception as e:
#         logger.error(f"Error in Gen_Caption: {e}")
#         return f"Caption generation failed: {str(e)}"

def Gen_Caption(model, tokenizer, generation_config,
                scene_text, img=None,
                input_size=448, memory_threshold_mb=19000):
    """
    Robust image captioning with explicit cache disabling and cleanup.
    """
    try:
        # 1) 记录调用前的显存
        allocated_before, _ = log_cuda_memory('Before Caption')

        # 2) 激进清理
        aggressive_cuda_cleanup()

        if img is None:
            raise ValueError("Image must be provided")

        # 3) 准备输入
        pixel_values = preprocess_image(img, input_size).to(
            torch.bfloat16, non_blocking=True).cuda()

        # 4) 关闭 Transformer KV cache
        old_use_cache = getattr(model.config, "use_cache", True)
        model.config.use_cache = False

        # 5) 推理
        with torch.no_grad():
            response_ids = model.chat(
                tokenizer,
                pixel_values,
                # 你的 prompt
                f'<image>\nYou are an expert image captioner specializing in scene text. Generate a 4-to-6-sentence caption to describe the provided image, the text shown in the scene is "{scene_text}". The caption needs to include the following details: camera position (Angle, shot type, orientation), Verbatim every visible text snippet, Text Attributes (font style, color, size, orientation), Placement (e.g. bottom-left, top-center), Foreground and Background Description.',
                generation_config
            )

        # 6) 恢复 cache 设置
        model.config.use_cache = old_use_cache

        # 7) 如果输出是 Tensor，就 detach+cpu
        if isinstance(response_ids, torch.Tensor):
            response_ids = response_ids.detach().cpu()
            response = tokenizer.batch_decode(
                response_ids, skip_special_tokens=True
            )[0]
        else:
            response = response_ids  # 假设已是 str

        # 8) 记录调用后的显存，并根据阈值决定是否重载模型
        allocated_after, _ = log_cuda_memory('After Caption')
        if allocated_after > memory_threshold_mb:
            logger.warning(f"Memory {allocated_after:.1f}MB > {memory_threshold_mb}MB; reinit model")
            model, tokenizer, generation_config = ini_Model(force_reinit=True)

        # 9) 清理所有临时变量并回收
        del pixel_values, response_ids
        aggressive_cuda_cleanup()

        return response

    except RuntimeError as e:
        if "CUDA out of memory" in str(e):
            logger.error("CUDA OOM during caption; reinit model")
            log_cuda_memory("OOM Error")
            model, tokenizer, generation_config = ini_Model(force_reinit=True)
        return f"Caption generation failed: {e}"

    except Exception as e:
        logger.error(f"Error in Gen_Caption: {e}")
        return f"Caption generation failed: {e}"

def main():
    """
    Example usage and testing
    """
    model, tokenizer, generation_config = ini_Model()
    image = Image.open("f1.png").convert('RGB')
    response = Gen_Caption(model, tokenizer, generation_config, "A might", img=image)
    print(f"Response: {response}")

if __name__ == '__main__':
    main()

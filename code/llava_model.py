from safetensors.torch import load_file
import torch
from transformers import AutoModel, AutoTokenizer
from transformers import AutoModel, LlavaForConditionalGeneration
from PIL import Image


def load_llava_video_model(model_path, device='cuda'):
    """
    Load LLaVA-Video model from a local directory containing .safetensors files.
    Args:
        model_path: Path to local directory with model files
        device: 'cuda' or 'cpu'
    Returns:
        model: Loaded LLaVA-Video model
    """
    model = LlavaForConditionalGeneration.from_pretrained(model_path, trust_remote_code=True)
    model.to(device)
    model.eval()
    return model


def ground_object(frames, text_prompt, model, device='cuda'):
    """
    Use the loaded LLaVA-Video model to ground the object in the video based on the text prompt.
    Args:
        frames: List of video frames (numpy arrays)
        text_prompt: Text instruction
        model: Loaded LLaVA-Video model
        device: 'cuda' or 'cpu'
    Returns:
        bbox: [x, y, w, h] for the detected object
    """
    # Convert frames to PIL images if required by the model
    pil_frames = [Image.fromarray(frame) for frame in frames]

    # Prepare input for the model (API may differ based on model implementation)
    # For LLaVA-Video, typically you pass images and text prompt
    # Example API: model.generate(images=..., prompt=...)
    # You may need to use the tokenizer for the prompt
    # If the model uses generate:

    output = model.generate(images=pil_frames, prompt=text_prompt)
    # Parse output for bounding box
    # The output format may differ; adjust as needed
    if 'boxes' in output:
        bbox = output['boxes'][0]  # [x, y, w, h] for the first detected object
    elif 'bbox' in output:
        bbox = output['bbox']
    else:
        raise ValueError('Bounding box not found in model output.')
    return bbox


import os
import cv2
import numpy as np
import torch
import warnings
warnings.filterwarnings("ignore")


import sys
sys.path.append(os.path.join(os.path.dirname(__file__), 'code'))

from grounding import ground_object_in_video
from tracking import track_object
from replacement import replace_object
from output import save_video
from llava_model import load_llava_video_model, ground_object

def read_text_prompt(prompt_path):
    with open(prompt_path, 'r') as f:
        return f.read().strip()

if __name__ == "__main__":
    # Define input/output/model paths
    input_path_folder = 'input'
    input_video_path = os.path.join(input_path_folder, 'video', 'input_video.mp4')
    replacement_img_path = os.path.join(input_path_folder, 'replacement_object', 'replacement.png')
    prompt_path = os.path.join(input_path_folder, 'input_text_prompt.txt')
    output_path_folder = 'output'
    output_video_path = os.path.join(output_path_folder, 'output_video.mp4')
    model_path = r"\\ozd3090w\SDF\Users\Prabhu\multimodel\llava-model"

    # Read text prompt
    text_prompt = read_text_prompt(prompt_path)

    # Load LLaVa-Video model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    llava_model = load_llava_video_model(model_path, device=device)
    print("LLaVa-Video model loaded.")

    # Extract frames from video
    cap = cv2.VideoCapture(input_video_path)
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)
    cap.release()

    # Step 1: Ground object using LLaVa-Video
    bbox = ground_object(frames, text_prompt, llava_model, device=device)
    print(f"Grounded bounding box: {bbox}")

    # # Step 2: Track object
    # tracked_frames, tracked_boxes = track_object(input_video_path, bbox)

    # # Step 3: Replace object
    # out_frames = replace_object(tracked_frames, tracked_boxes, replacement_img_path)

    # # Step 4: Save output
    # save_video(out_frames, output_video_path)

    # print(f"Processing complete. Output saved to {output_video_path}")

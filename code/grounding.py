import cv2

# Multimodal grounding using LLaVa-Video (pseudo-code, replace with actual API)

def ground_object_in_video(video_path, text_prompt, llava_model):
    """
    Use the real LLaVa-Video model to ground the object in the video based on the text prompt.
    Args:
        video_path: Path to input video
        text_prompt: Instruction describing the object
        llava_model: Pretrained LLaVa-Video model instance
    Returns:
        bbox: [x, y, w, h] for the first detected object matching the prompt
    """
    import cv2
    cap = cv2.VideoCapture(video_path)
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)
    cap.release()
    # Real model inference
    bbox = llava_model.ground(frames, text_prompt)
    return bbox

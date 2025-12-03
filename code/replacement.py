import cv2
import numpy as np


def replace_object(frames, tracked_boxes, replacement_img_path):
    import cv2
    import numpy as np
    replacement = cv2.imread(replacement_img_path, cv2.IMREAD_UNCHANGED)
    out_frames = []
    for frame, bbox in zip(frames, tracked_boxes):
        if bbox is not None:
            x, y, w, h = [int(v) for v in bbox]
            replacement_resized = cv2.resize(replacement, (w, h))
            # Simple overlay (no alpha blending)
            frame[y:y+h, x:x+w] = replacement_resized[:, :, :3]
        out_frames.append(frame)
    return out_frames

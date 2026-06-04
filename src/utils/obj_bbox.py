import re
import cv2
import argparse
import requests
import mimetypes
import time
from contextlib import ExitStack
from pathlib import Path
from PIL import Image
from typing import Union, List, Tuple
import numpy as np


def visualize_bbox(
        image: np.ndarray, 
        bbox_xyxy: Union[List, Tuple],
        output_path: str
):
    print(f"Visualizing bbox_xyxy: {bbox_xyxy} on the image and saving to {output_path}")
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

    if not isinstance(image, np.ndarray):
        raise ValueError("The image should be a numpy.ndarray.")

    if not (isinstance(bbox_xyxy, (list, tuple)) and len(bbox_xyxy) == 4):
        raise ValueError("The bbox should be a list or tuple with four elements (x1, y1, x2, y2).")

    x1, y1, x2, y2 = bbox_xyxy

    cv2.rectangle(image, (x1, y1), (x2, y2), color=(0, 0, 255), thickness=2)

    label = f"[{x1}, {y1}, {x2}, {y2}]"
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.5
    font_thickness = 1
    text_size = cv2.getTextSize(label, font, font_scale, font_thickness)[0]
    text_x = x1
    text_y = y1 - 10 if y1 - 10 > 10 else y1 + 10 + text_size[1]

    cv2.putText(image, label, (text_x, text_y), font, font_scale, (0, 0, 255), font_thickness)

    cv2.imwrite(output_path, image)


def _parse_qwen2_vl_output(
        output_text:str,
        img_H: int, 
        img_W: int,
)->List:
    """
    We assume the bbox in output_text is normalized xyxy: (x1, y1, x2, y2).
    """
    pattern = r'\((\d+),\s*(\d+),\s*(\d+),\s*(\d+)\)'
    
    matches = re.findall(pattern, output_text)
    
    bbox_xyxy_resized = [list(map(int, match)) for match in matches][0]
    
    bbox_xyxy = [
        bbox_xyxy_resized[0] * img_W / 1000,
        bbox_xyxy_resized[1] * img_H / 1000,
        bbox_xyxy_resized[2] * img_W / 1000,
        bbox_xyxy_resized[3] * img_H / 1000,
    ]
    bbox_xyxy = list(map(int, bbox_xyxy))

    return bbox_xyxy


def _build_image_uploads(image_paths, stack):
    uploads = []
    for image_path in image_paths:
        path = Path(image_path)
        mime_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        file_obj = stack.enter_context(open(path, "rb"))
        uploads.append(("images", (path.name, file_obj, mime_type)))
    return uploads


def request_bbox(
        frame_path: str,
        object_name: str,
        visualize_path: str,
        web_api_url: str,
        reference_img_path: str = None,
):    
    frame = np.array(Image.open(frame_path))
    img_H, img_W = frame.shape[0], frame.shape[1]

    if reference_img_path is not None:
        image_paths = [reference_img_path, frame_path]
        text_input = f"第1张图片里是一个{object_name}的照片，你能在第2图片里找到{object_name}的锚框吗？请用(x1,y1,x2,y2)的格式给我锚框"
    else:
        image_paths = [frame_path]
        text_input = f"你能在图片里找到{object_name}的锚框吗？请用(x1,y1,x2,y2)的格式给我锚框"

    with ExitStack() as stack:
        files = _build_image_uploads(image_paths, stack)
        request_start_time = time.perf_counter()
        response = requests.post(
            web_api_url,
            files=files,
            data={"text_input": text_input},
        )
        request_elapsed_time = time.perf_counter() - request_start_time

    print(f"Request-response time: {request_elapsed_time:.3f}s")

    if response.status_code == 200:
        output_text = response.json()['output'][0]
        bbox_xyxy = _parse_qwen2_vl_output(output_text, img_H, img_W)
        visualize_bbox(frame, bbox_xyxy, visualize_path)
        print(f"bbox_xyxy: {bbox_xyxy}")
        return bbox_xyxy
    else:
        print(f"Error: {response.status_code}, {response.json()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--frame_path", type=str, default="/home/lkc/backup_slai_4090/foundationpose/FoundationPose-plus-plus/test_data/640-480_Color.png", help="The target frame (.jpg/.png/...) path.")
    parser.add_argument("--object_name", type=str, default="最靠近相机的担架左前方，较短的黑色扶手", help="The object description. CHINESE will be better than English, for Qwen models.")
    parser.add_argument("--visualize_path", type=str, default="/home/lkc/backup_slai_4090/foundationpose/FoundationPose-plus-plus/test_data/960-540_vis.png", help="The visualization image with bbox overlapped on the target frame.")
    parser.add_argument("--web_api_url", type=str, default="http://192.168.5.8:9003/qwen2_vl")
    parser.add_argument("--reference_img_path", type=str, default=None, help="One-shot-learning prompt. With this prompt, the Qwen2-VL performance will be marginally better. \
                        NOTICE: only ONE reference image being provided can peak the best performace.")

    args = parser.parse_args()

    request_bbox(
            args.frame_path,
            args.object_name,
            args.visualize_path,
            args.web_api_url,
            args.reference_img_path,
    )

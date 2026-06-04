import json
import argparse
import mimetypes
import time
from contextlib import ExitStack
from pathlib import Path
import requests
from typing import List


def _build_image_upload(frame_path, stack):
    path = Path(frame_path)
    mime_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    file_obj = stack.enter_context(open(path, "rb"))
    return [("image", (path.name, file_obj, mime_type))]


def generate_mask(
        frame_path: str,
        bbox_xyxy: List,
        output_mask_path: str,
        web_api_url: str,
):
    try:
        with ExitStack() as stack:
            files = _build_image_upload(frame_path, stack)
            request_start_time = time.perf_counter()
            response = requests.post(
                web_api_url,
                files=files,
                data={
                    "bbox_xyxy": json.dumps(bbox_xyxy),
                },
            )
            request_elapsed_time = time.perf_counter() - request_start_time

        print(f"Request-response time: {request_elapsed_time:.3f}s")
        if response.status_code == 200:
            output_path = Path(output_mask_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_bytes(response.content)
            print(f"The mask has been saved at {output_mask_path}")
        else:
            print(f"Error: {response.status_code}, {response.json()}")

    except Exception as e:
        print(f"An error occurred: {e}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--frame_path", default="/home/lkc/backup_slai_4090/foundationpose/FoundationPose-plus-plus/test_data/960-540_Color.png")
    parser.add_argument("--bbox_xyxy", type=json.loads, default="[202, 297, 240, 353]")
    parser.add_argument("--output_mask_path", default="/home/lkc/backup_slai_4090/foundationpose/FoundationPose-plus-plus/test_data/960-540_mask.png")
    parser.add_argument("--web_api_url", type=str, default="http://192.168.5.8:9002/hq_sam")

    args = parser.parse_args()

    generate_mask(
        args.frame_path,
        args.bbox_xyxy,
        args.output_mask_path,
        args.web_api_url,   
    )

import argparse
import json
from pathlib import Path
from typing import Dict, List

from obj_bbox import request_bbox
from obj_mask import generate_mask


def _write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def load_prompts(prompts_json: str) -> List[Dict[str, str]]:
    prompts_path = Path(prompts_json)
    prompts = json.loads(prompts_path.read_text(encoding="utf-8"))
    if not isinstance(prompts, list):
        raise ValueError("prompts_json should be a JSON list.")

    seen_ids = set()
    for prompt in prompts:
        if not isinstance(prompt, dict) or "id" not in prompt or "name" not in prompt:
            raise ValueError("Each prompt should contain id and name.")
        object_id = str(prompt["id"])
        if object_id in seen_ids:
            raise ValueError(f"Duplicate prompt id: {object_id}")
        seen_ids.add(object_id)
        prompt["id"] = object_id
        prompt["name"] = str(prompt["name"])

    return prompts


def run_bbox_batch(
        frame_path: str,
        prompts: List[Dict[str, str]],
        bbox_output_json: str,
        bbox_visualize_dir: str,
        bbox_web_api_url: str,
        reference_img_path: str = None,
):
    bbox_visualize_dir = Path(bbox_visualize_dir)
    bbox_visualize_dir.mkdir(parents=True, exist_ok=True)
    results = []

    for prompt in prompts:
        object_id = prompt["id"]
        object_name = prompt["name"]
        bbox_visualize_path = bbox_visualize_dir / f"{object_id}_bbox.png"

        try:
            bbox_xyxy = request_bbox(
                frame_path=frame_path,
                object_name=object_name,
                visualize_path=str(bbox_visualize_path),
                web_api_url=bbox_web_api_url,
                reference_img_path=reference_img_path,
            )
            if bbox_xyxy is None:
                raise ValueError("No bbox returned.")

            results.append({
                "id": object_id,
                "name": object_name,
                "bbox_xyxy": bbox_xyxy,
                "bbox_visualize_path": str(bbox_visualize_path),
                "status": "ok",
            })
        except Exception as e:
            results.append({
                "id": object_id,
                "name": object_name,
                "status": "error",
                "error": str(e),
            })

    _write_json(bbox_output_json, results)
    return results


def run_mask_batch(
        frame_path: str,
        bbox_results: List[Dict],
        mask_output_dir: str,
        result_output_json: str,
        mask_web_api_url: str,
):
    mask_output_dir = Path(mask_output_dir)
    mask_output_dir.mkdir(parents=True, exist_ok=True)
    results = []

    for item in bbox_results:
        result = dict(item)
        if item.get("status") != "ok" or "bbox_xyxy" not in item:
            results.append(result)
            continue

        mask_path = mask_output_dir / f"{item['id']}.png"
        try:
            generate_mask(
                frame_path=frame_path,
                bbox_xyxy=item["bbox_xyxy"],
                output_mask_path=str(mask_path),
                web_api_url=mask_web_api_url,
            )
            result["mask_path"] = str(mask_path)
            result["status"] = "ok"
        except Exception as e:
            result["status"] = "error"
            result["error"] = str(e)

        results.append(result)

    _write_json(result_output_json, results)
    return results


def run_bbox_mask_batch(
        frame_path: str,
        prompts_json: str,
        bbox_output_json: str,
        mask_output_dir: str,
        result_output_json: str,
        bbox_visualize_dir: str,
        bbox_web_api_url: str,
        mask_web_api_url: str,
        reference_img_path: str = None,
):
    prompts = load_prompts(prompts_json)
    bbox_results = run_bbox_batch(
        frame_path=frame_path,
        prompts=prompts,
        bbox_output_json=bbox_output_json,
        bbox_visualize_dir=bbox_visualize_dir,
        bbox_web_api_url=bbox_web_api_url,
        reference_img_path=reference_img_path,
    )
    return run_mask_batch(
        frame_path=frame_path,
        bbox_results=bbox_results,
        mask_output_dir=mask_output_dir,
        result_output_json=result_output_json,
        mask_web_api_url=mask_web_api_url,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--frame_path", type=str, default="collect_data/frames_measure/rgb/color_000003.png")
    parser.add_argument("--prompts_json", type=str, default="collect_data/frames_measure/cup.json")
    parser.add_argument("--bbox_output_json", type=str, default="debug/bboxes.json")
    parser.add_argument("--mask_output_dir", type=str, default="debug/masks")
    parser.add_argument("--result_output_json", type=str, default="debug/mask_results.json")
    parser.add_argument("--bbox_visualize_dir", type=str, default="debug/bbox_visualization")
    parser.add_argument("--bbox_web_api_url", type=str, default="http://192.168.3.58:9003/qwen2_vl")
    parser.add_argument("--mask_web_api_url", type=str, default="http://192.168.3.58:9002/hq_sam")
    parser.add_argument("--reference_img_path", type=str, default=None)
    args = parser.parse_args()

    run_bbox_mask_batch(
        frame_path=args.frame_path,
        prompts_json=args.prompts_json,
        bbox_output_json=args.bbox_output_json,
        mask_output_dir=args.mask_output_dir,
        result_output_json=args.result_output_json,
        bbox_visualize_dir=args.bbox_visualize_dir,
        bbox_web_api_url=args.bbox_web_api_url,
        mask_web_api_url=args.mask_web_api_url,
        reference_img_path=args.reference_img_path,
    )

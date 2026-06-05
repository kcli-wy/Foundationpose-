#!/usr/bin/env python3
"""基于 RealSense 的 FoundationPose++ 实时位姿估计脚本."""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
FOUNDATIONPOSE_PATH = PROJECT_ROOT / "FoundationPose"
UTILS_PATH = SCRIPT_DIR / "utils"
DEFAULT_BBOX_WEB_API_URL = "http://192.168.5.8:9003/qwen2_vl"
DEFAULT_MASK_WEB_API_URL = "http://192.168.5.8:9002/hq_sam"
DEFAULT_APPLY_SCALE = 0.75
DEFAULT_REALSENSE_WARMUP_FRAMES = 30

for path in (PROJECT_ROOT, SCRIPT_DIR, FOUNDATIONPOSE_PATH, UTILS_PATH):
    path_str = str(path)
    if path_str not in sys.path:
        sys.path.append(path_str)


def should_estimate_pose(frame_id: int, interval: int) -> bool:
    """判断当前帧是否需要执行位姿估计。

    Args:
        frame_id: 当前帧编号，从 0 开始递增。
        interval: 位姿估计间隔。1 表示每帧估计，5 表示每 5 帧估计一次。

    Returns:
        当前帧需要执行位姿估计时返回 True，否则返回 False。

    Raises:
        ValueError: 当 interval 小于或等于 0 时抛出。
    """
    if interval <= 0:
        raise ValueError("--pose_estimate_interval must be positive")
    return frame_id % interval == 0


def pose_to_numpy(pose) -> np.ndarray:
    """将位姿矩阵统一转换为 4x4 NumPy 数组。

    Args:
        pose: FoundationPose 返回的位姿，可为 torch.Tensor 或 array-like 对象。

    Returns:
        形状为 (4, 4) 的 NumPy 位姿矩阵。
    """
    try:
        import torch

        is_tensor = torch.is_tensor(pose)
    except Exception:
        is_tensor = False

    if is_tensor:
        pose_np = pose.detach().cpu().numpy()
    else:
        pose_np = np.asarray(pose)
    if pose_np.ndim == 3:
        pose_np = pose_np[0]
    return pose_np.reshape(4, 4)


def make_pose_output_maps(
        pose_map_camera: Dict[str, np.ndarray],
        camera_to_robot: np.ndarray,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """根据相机坐标系位姿生成相机和机器人坐标系输出字典。

    Args:
        pose_map_camera: 目标 ID 到相机坐标系位姿矩阵的映射。
        camera_to_robot: 相机坐标系到机器人坐标系的 4x4 外参矩阵。

    Returns:
        二元组，分别为相机坐标系位姿字典和机器人坐标系位姿字典。
    """
    camera_to_robot = np.asarray(camera_to_robot, dtype=np.float64).reshape(4, 4)
    pose_map_camera_np = {}
    pose_map_robot_np = {}
    for object_id, pose in pose_map_camera.items():
        pose_camera = pose_to_numpy(pose)
        pose_map_camera_np[object_id] = pose_camera
        pose_map_robot_np[object_id] = camera_to_robot @ pose_camera
    return pose_map_camera_np, pose_map_robot_np


def format_pose_save_message(
        frame_id: int,
        object_id: str,
        object_name: str,
        robot_pose_path: Path,
        pose_robot: np.ndarray,
) -> str:
    """格式化保存机器人坐标系位姿后的终端输出信息。

    Args:
        frame_id: 当前保存位姿对应的帧号。
        object_id: 目标唯一 ID。
        object_name: 目标描述名称。
        robot_pose_path: 机器人坐标系位姿文件保存路径。
        pose_robot: 机器人坐标系下的 4x4 位姿矩阵。

    Returns:
        可直接打印的多行字符串。
    """
    matrix_text = np.array2string(np.asarray(pose_robot), precision=6, suppress_small=False)
    return (
        f"saved pose frame={frame_id} object={object_id} name={object_name} "
        f"path={robot_pose_path}\n{matrix_text}"
    )


def format_bbox_message(
        source: str,
        frame_id: int,
        object_id: str,
        object_name: str,
        bbox,
) -> str:
    """格式化 bbox 调试输出信息。

    Args:
        source: bbox 来源，例如 initial 或 tracker。
        frame_id: 当前 bbox 对应的帧号。
        object_id: 目标唯一 ID。
        object_name: 目标描述名称。
        bbox: bbox 数值，通常为 xyxy 或 xywh。

    Returns:
        可直接打印的单行字符串。
    """
    if isinstance(bbox, np.ndarray):
        bbox = bbox.tolist()
    return (
        f"bbox source={source} frame={frame_id} object={object_id} "
        f"name={object_name} bbox={bbox}"
    )


def write_json_atomic(path: Path, data) -> None:
    """以原子替换方式写入 JSON 文件。

    Args:
        path: JSON 输出路径。
        data: 可被 json.dumps 序列化的数据。
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp_path, path)


def write_pose_outputs(
        pose_map_camera,
        objects_by_id,
        camera_to_robot,
        pose_output_dir,
        pose_map_camera_path,
        pose_map_robot_path,
        frame_id,
) -> None:
    """保存每个目标的相机/机器人坐标系位姿并打印机器人位姿。

    Args:
        pose_map_camera: 目标 ID 到当前相机坐标系位姿的映射。
        objects_by_id: 目标 ID 到目标配置的映射，用于读取目标名称。
        camera_to_robot: 相机到机器人坐标系的 4x4 变换矩阵。
        pose_output_dir: 每个目标 .npy 位姿文件的输出目录。
        pose_map_camera_path: 相机坐标系 pose_map JSON 输出路径。
        pose_map_robot_path: 机器人坐标系 pose_map JSON 输出路径。
        frame_id: 当前保存位姿对应的帧号。
    """
    pose_output_dir = Path(pose_output_dir)
    pose_output_dir.mkdir(parents=True, exist_ok=True)
    pose_map_camera_np, pose_map_robot_np = make_pose_output_maps(
        pose_map_camera, camera_to_robot
    )

    for object_id, pose_camera in pose_map_camera_np.items():
        pose_robot = pose_map_robot_np[object_id]
        camera_pose_path = pose_output_dir / f"{object_id}_pose_camera_frame.npy"
        robot_pose_path = pose_output_dir / f"{object_id}_pose_robot_frame.npy"
        np.save(camera_pose_path, pose_camera)
        np.save(robot_pose_path, pose_robot)
        object_name = objects_by_id.get(object_id, {}).get("name", object_id)
        print(
            format_pose_save_message(
                frame_id=frame_id,
                object_id=object_id,
                object_name=object_name,
                robot_pose_path=robot_pose_path,
                pose_robot=pose_robot,
            ),
            flush=True,
        )

    write_json_atomic(
        pose_map_camera_path,
        {"pose_map": {k: v.tolist() for k, v in pose_map_camera_np.items()}},
    )
    write_json_atomic(
        pose_map_robot_path,
        {"pose_map": {k: v.tolist() for k, v in pose_map_robot_np.items()}},
    )


def get_pose_xy_from_image_point(ob_in_cam, K, x: float = -1.0, y: float = -1.0):
    """由图像点反算保持当前深度时的相机坐标系 x/y 平移。

    Args:
        ob_in_cam: 当前物体到相机的 4x4 位姿矩阵，可带 batch 维度。
        K: 相机内参矩阵。
        x: 目标图像点横坐标。
        y: 目标图像点纵坐标。

    Returns:
        对应的相机坐标系 tx 和 ty。
    """
    if ob_in_cam.ndim == 3:
        ob_in_cam_new = ob_in_cam[0].detach().cpu()
    else:
        ob_in_cam_new = ob_in_cam.detach().cpu()
    if x == -1.0 or y == -1.0:
        return x, y

    t = ob_in_cam_new[:3, 3]
    fx = K[0, 0]
    fy = K[1, 1]
    cx = K[0, 2]
    cy = K[1, 2]
    tz = t[2]
    tx = (x - cx) * tz / fx
    ty = (y - cy) * tz / fy
    return tx, ty


def adjust_pose_to_image_point(ob_in_cam, K, x: float = -1.0, y: float = -1.0):
    """调整位姿平移，使物体投影中心对齐到指定图像点。

    Args:
        ob_in_cam: 当前物体到相机的 4x4 位姿矩阵，可带 batch 维度。
        K: 相机内参矩阵。
        x: 目标图像点横坐标。
        y: 目标图像点纵坐标。

    Returns:
        更新 x/y 平移后的位姿矩阵，维度与输入保持一致。
    """
    import torch

    device = ob_in_cam.device
    dtype = ob_in_cam.dtype
    is_batched = ob_in_cam.ndim == 3
    if not is_batched:
        ob_in_cam = ob_in_cam.unsqueeze(0)

    ob_in_cam_new = torch.eye(4, device=device, dtype=dtype).repeat(ob_in_cam.shape[0], 1, 1)
    for i in range(ob_in_cam.shape[0]):
        rotation = ob_in_cam[i, :3, :3]
        translation = ob_in_cam[i, :3, 3]
        tx, ty = get_pose_xy_from_image_point(ob_in_cam[i], K, x, y)
        ob_in_cam_new[i, :3, :3] = rotation
        ob_in_cam_new[i, :3, 3] = torch.tensor(
            [tx, ty, translation[2]], device=device, dtype=dtype
        )
    return ob_in_cam_new if is_batched else ob_in_cam_new[0]


def get_mat_from_6d_pose_arr(pose_arr):
    """将 6D 位姿向量转换为 4x4 齐次变换矩阵。

    Args:
        pose_arr: 形如 [tx, ty, tz, rx, ry, rz] 的位姿向量，旋转为 xyz 欧拉角。

    Returns:
        形状为 (4, 4) 的齐次变换矩阵。
    """
    from scipy.spatial.transform import Rotation

    transform = np.eye(4)
    transform[:3, :3] = Rotation.from_euler(
        "xyz", pose_arr[3:], degrees=False
    ).as_matrix()
    transform[:3, 3] = pose_arr[:3]
    return transform


def get_6d_pose_arr_from_mat(pose):
    """将 4x4 位姿矩阵转换为 6D 位姿向量。

    Args:
        pose: 4x4 位姿矩阵，可为 torch.Tensor 或 array-like 对象。

    Returns:
        形如 [tx, ty, tz, rx, ry, rz] 的 NumPy 向量，旋转为 xyz 欧拉角。
    """
    from scipy.spatial.transform import Rotation

    pose_np = pose_to_numpy(pose)
    xyz = pose_np[:3, 3]
    euler_angles = Rotation.from_matrix(pose_np[:3, :3]).as_euler("xyz", degrees=False)
    return np.r_[xyz, euler_angles]


def load_objects_config(objects_json: str):
    """读取并校验实时跟踪目标配置文件。

    Args:
        objects_json: 目标配置 JSON 文件路径。

    Returns:
        二元组，包含 camera_to_robot 矩阵和目标配置列表。

    Raises:
        ValueError: 当 JSON 结构、camera_to_robot 或目标字段不符合要求时抛出。
    """
    path = Path(objects_json)
    config = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("--objects_json must be a JSON object")

    camera_to_robot = np.asarray(config.get("camera_to_robot"), dtype=np.float64)
    if camera_to_robot.shape != (4, 4):
        raise ValueError("--objects_json camera_to_robot must be a 4x4 matrix")

    objects = config.get("objects")
    if not isinstance(objects, list) or not objects:
        raise ValueError("--objects_json objects must be a non-empty list")

    parsed_objects = []
    seen_ids = set()
    for obj in objects:
        if not isinstance(obj, dict):
            raise ValueError("each object entry must be a JSON object")
        for key in ("id", "name", "mesh_path"):
            if key not in obj:
                raise ValueError(f"object entry is missing {key}")
        object_id = str(obj["id"])
        if object_id in seen_ids:
            raise ValueError(f"duplicate object id: {object_id}")
        seen_ids.add(object_id)
        try:
            apply_scale = float(obj.get("apply_scale", DEFAULT_APPLY_SCALE))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"object {object_id} apply_scale must be a number") from exc
        parsed_objects.append({
            "id": object_id,
            "name": str(obj["name"]),
            "mesh_path": str(obj["mesh_path"]),
            "apply_scale": apply_scale,
        })

    return camera_to_robot, parsed_objects


def write_initial_prompts(objects: List[Dict[str, str]], prompts_json: Path) -> None:
    """将目标配置转换为 bbox/mask 批处理使用的 prompts 文件。

    Args:
        objects: 目标配置列表，每项包含 id 和 name。
        prompts_json: prompts JSON 输出路径。
    """
    prompts = [{"id": obj["id"], "name": obj["name"]} for obj in objects]
    write_json_atomic(prompts_json, prompts)


def save_initial_debug_frame(color_rgb, depth_mm, debug_frame_dir: Path) -> Path:
    """保存第一帧 RGB 和原始深度图，供 mask 初始化与调试使用。

    Args:
        color_rgb: RealSense 读取到的 RGB 图像。
        depth_mm: 单位为毫米的 uint16 深度图。
        debug_frame_dir: 第一帧调试图像保存目录。

    Returns:
        保存后的第一帧 RGB 图像路径。
    """
    import cv2
    import imageio.v2 as imageio

    debug_frame_dir.mkdir(parents=True, exist_ok=True)
    color_path = debug_frame_dir / "color_000000.png"
    depth_path = debug_frame_dir / "depth_raw_000000.png"
    imageio.imwrite(color_path, color_rgb)
    cv2.imwrite(str(depth_path), depth_mm)
    return color_path


def run_initial_mask_generation(first_frame_path: Path, objects, args) -> Path:
    """对第一帧执行 bbox 检测和 mask 生成。

    Args:
        first_frame_path: 已保存的第一帧 RGB 图像路径。
        objects: 目标配置列表。
        args: 命令行参数命名空间，包含 API URL 和输出目录。

    Returns:
        mask 输出目录。每个目标的 mask 文件名为 ``<object_id>.png``。
    """
    from obj_bbox_mask_batch import run_bbox_mask_batch

    debug_mask_dir = Path(args.debug_mask_dir)
    debug_mask_dir.mkdir(parents=True, exist_ok=True)
    prompts_json = debug_mask_dir / "objects_prompts.json"
    bbox_output_json = debug_mask_dir / "init_bboxes.json"
    mask_result_output_json = debug_mask_dir / "mask_results.json"
    bbox_visualize_dir = Path(args.bbox_visualization_path)

    write_initial_prompts(objects, prompts_json)
    mask_results = run_bbox_mask_batch(
        frame_path=str(first_frame_path),
        prompts_json=str(prompts_json),
        bbox_output_json=str(bbox_output_json),
        mask_output_dir=str(debug_mask_dir),
        result_output_json=str(mask_result_output_json),
        bbox_visualize_dir=str(bbox_visualize_dir),
        bbox_web_api_url=args.bbox_web_api_url,
        mask_web_api_url=args.mask_web_api_url,
        reference_img_path=args.reference_img_path,
    )
    for item in mask_results:
        if item.get("status") == "ok" and "bbox_xyxy" in item:
            print(
                format_bbox_message(
                    source="initial",
                    frame_id=0,
                    object_id=item["id"],
                    object_name=item.get("name", item["id"]),
                    bbox=item["bbox_xyxy"],
                ),
                flush=True,
            )
    return debug_mask_dir


def realsense_intrinsics_to_cam_k(intrinsics) -> np.ndarray:
    """将 RealSense 内参对象转换为 3x3 相机内参矩阵。

    Args:
        intrinsics: RealSense video stream profile 返回的内参对象。

    Returns:
        形状为 (3, 3) 的相机内参矩阵。
    """
    return np.array(
        [
            [intrinsics.fx, 0.0, intrinsics.ppx],
            [0.0, intrinsics.fy, intrinsics.ppy],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def start_realsense(args):
    """启动 RealSense RGB-D 流并读取相机内参。

    Args:
        args: 命令行参数命名空间，包含 RealSense 分辨率、帧率和序列号。

    Returns:
        四元组，包含 pipeline、align 对象、深度比例和相机内参矩阵。

    Raises:
        RuntimeError: 当 pyrealsense2 未安装时抛出。
    """
    try:
        import pyrealsense2 as rs
    except ImportError as exc:
        raise RuntimeError("pyrealsense2 is required for this realtime script") from exc

    pipeline = rs.pipeline()
    config = rs.config()
    if args.rs_serial:
        config.enable_device(args.rs_serial)
    config.enable_stream(rs.stream.color, args.rs_width, args.rs_height, rs.format.rgb8, args.rs_fps)
    config.enable_stream(rs.stream.depth, args.rs_width, args.rs_height, rs.format.z16, args.rs_fps)

    profile = pipeline.start(config)
    depth_sensor = profile.get_device().first_depth_sensor()
    depth_scale = depth_sensor.get_depth_scale()
    color_profile = profile.get_stream(rs.stream.color).as_video_stream_profile()
    cam_k = realsense_intrinsics_to_cam_k(color_profile.get_intrinsics())
    align = rs.align(rs.stream.color)
    print(
        f"RealSense started: {args.rs_width}x{args.rs_height}@{args.rs_fps}, "
        f"depth_scale={depth_scale}",
        flush=True,
    )
    return pipeline, align, depth_scale, cam_k


def read_realsense_frame(pipeline, align, depth_scale):
    """从 RealSense 读取一帧对齐后的 RGB-D 数据。

    Args:
        pipeline: 已启动的 RealSense pipeline。
        align: 将 depth 对齐到 color 的 RealSense align 对象。
        depth_scale: RealSense 深度单位到米的比例。

    Returns:
        三元组 ``(color_rgb, depth_m, depth_mm)``。读取失败时返回
        ``(None, None, None)``。
    """
    frames = pipeline.wait_for_frames()
    frames = align.process(frames)
    color_frame = frames.get_color_frame()
    depth_frame = frames.get_depth_frame()
    if not color_frame or not depth_frame:
        return None, None, None

    color_rgb = np.asanyarray(color_frame.get_data())
    depth_raw = np.asanyarray(depth_frame.get_data())
    depth_m = depth_raw.astype(np.float32) * float(depth_scale)
    depth_m[(depth_m < 0.001) | ~np.isfinite(depth_m)] = 0
    depth_mm = np.clip(
        np.rint(depth_m * 1000.0),
        0,
        np.iinfo(np.uint16).max,
    ).astype(np.uint16)
    return color_rgb, depth_m, depth_mm


def warmup_realsense(pipeline, align, depth_scale) -> int:
    """丢弃相机启动后的初始有效帧，使 RGB-D 流稳定。

    Args:
        pipeline: 已启动的 RealSense pipeline。
        align: 将 depth 对齐到 color 的 RealSense align 对象。
        depth_scale: RealSense 深度单位到米的比例。

    Returns:
        已丢弃的有效帧数量。
    """
    discarded = 0
    while discarded < DEFAULT_REALSENSE_WARMUP_FRAMES:
        color_rgb, depth_m, _ = read_realsense_frame(pipeline, align, depth_scale)
        if color_rgb is None or depth_m is None:
            continue
        discarded += 1
    print(
        f"RealSense warmup finished: discarded {discarded} frames",
        flush=True,
    )
    return discarded


def load_tracking_mesh(mesh_path: str, apply_scale: float, args, trimesh_add_pure_colored_texture):
    """加载目标 mesh 并应用尺度和可选纯色纹理。

    Args:
        mesh_path: mesh 文件路径。
        apply_scale: 从目标 JSON 配置读取的 mesh 缩放比例。
        args: 命令行参数命名空间，包含颜色配置。
        trimesh_add_pure_colored_texture: FoundationPose 的纯色纹理工具函数。

    Returns:
        处理后的 trimesh mesh 对象。

    Raises:
        FileNotFoundError: 当 mesh_path 不存在时抛出。
    """
    import trimesh

    mesh_path = Path(mesh_path)
    if not mesh_path.exists():
        raise FileNotFoundError(f"mesh file not found: {mesh_path}")
    mesh = trimesh.load(str(mesh_path))
    if isinstance(mesh, trimesh.Scene):
        mesh = mesh.dump(concatenate=True)
    mesh.apply_scale(apply_scale)
    if args.force_apply_color:
        mesh = trimesh_add_pure_colored_texture(
            mesh, color=np.asarray(args.apply_color), resolution=10
        )
    return mesh


def load_object_mask(mask_path: Path) -> np.ndarray:
    """读取目标初始 mask 并转换为布尔数组。

    Args:
        mask_path: 目标初始 mask 图像路径。

    Returns:
        形状与 mask 图像一致的布尔数组。

    Raises:
        FileNotFoundError: 当 mask 图像不存在或无法读取时抛出。
    """
    import cv2

    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(f"failed to read initial mask: {mask_path}")
    return mask.astype(bool)


def build_object_states(
        objects,
        args,
        FoundationPose,
        ScorePredictor,
        PoseRefinePredictor,
        dr,
        trimesh_add_pure_colored_texture,
):
    """为每个目标创建独立的跟踪状态。

    Args:
        objects: 目标配置列表。
        args: 命令行参数命名空间。
        FoundationPose: FoundationPose estimator 类。
        ScorePredictor: FoundationPose 打分网络类。
        PoseRefinePredictor: FoundationPose refine 网络类。
        dr: nvdiffrast 渲染上下文模块。
        trimesh_add_pure_colored_texture: FoundationPose 的纯色纹理工具函数。

    Returns:
        每个目标的状态字典列表，包含 estimator、tracker、Kalman filter 和可视化信息。
    """
    import trimesh
    from VOT import Cutie
    from utils.kalman_filter_6d import KalmanFilter6D

    states = []
    debug_mask_dir = Path(args.debug_mask_dir)
    for obj in objects:
        object_id = obj["id"]
        mask_path = debug_mask_dir / f"{object_id}.png"
        mesh = load_tracking_mesh(
            obj["mesh_path"],
            obj["apply_scale"],
            args,
            trimesh_add_pure_colored_texture,
        )
        to_origin, extents = trimesh.bounds.oriented_bounds(mesh)
        bbox = np.stack([-extents / 2, extents / 2], axis=0).reshape(2, 3)

        scorer = ScorePredictor()
        refiner = PoseRefinePredictor()
        glctx = dr.RasterizeCudaContext()
        estimator = FoundationPose(
            model_pts=mesh.vertices,
            model_normals=mesh.vertex_normals,
            mesh=mesh,
            scorer=scorer,
            refiner=refiner,
            glctx=glctx,
        )
        states.append({
            "id": object_id,
            "name": obj["name"],
            "init_mask": load_object_mask(mask_path),
            "estimator": estimator,
            "tracker": Cutie() if args.activate_2d_tracker else None,
            "kf": KalmanFilter6D(args.kf_measurement_noise_scale)
            if args.activate_kalman_filter else None,
            "kf_mean": None,
            "kf_covariance": None,
            "pose": None,
            "to_origin": to_origin,
            "bbox": bbox,
        })
    return states


def object_frame_path(base_dir: str, object_id: str, frame_id: int) -> str:
    """生成按目标 ID 分目录保存的帧图像路径。

    Args:
        base_dir: 根输出目录。为空时不生成路径。
        object_id: 目标唯一 ID。
        frame_id: 当前帧编号。

    Returns:
        形如 ``base_dir/object_id/color_000001.png`` 的路径字符串；
        base_dir 为空时返回 None。
    """
    if not base_dir:
        return None
    path = Path(base_dir) / object_id
    path.mkdir(parents=True, exist_ok=True)
    return str(path / f"color_{frame_id:06d}.png")


def draw_and_save_pose_visualization(
        state,
        color_rgb,
        cam_k,
        frame_id,
        pose,
        draw_posed_3d_box,
        draw_xyz_axis,
        pose_visualization_path,
) -> None:
    """绘制当前位姿对应的 3D bbox 和坐标轴并保存可视化图。

    Args:
        state: 单个目标的跟踪状态字典。
        color_rgb: 当前 RGB 图像。
        cam_k: 相机内参矩阵。
        frame_id: 当前帧编号。
        pose: 当前目标在相机坐标系下的 4x4 位姿。
        draw_posed_3d_box: FoundationPose 3D bbox 绘制函数。
        draw_xyz_axis: FoundationPose 坐标轴绘制函数。
        pose_visualization_path: pose 可视化根目录。为空时跳过保存。
    """
    if not pose_visualization_path:
        return
    import imageio.v2 as imageio

    center_pose = pose @ np.linalg.inv(state["to_origin"])
    vis_color = draw_posed_3d_box(
        cam_k, img=color_rgb, ob_in_cam=center_pose, bbox=state["bbox"]
    )
    vis_color = draw_xyz_axis(
        vis_color,
        ob_in_cam=center_pose,
        scale=0.1,
        K=cam_k,
        thickness=3,
        transparency=0,
        is_input_rgb=True,
    )
    imageio.imwrite(
        object_frame_path(pose_visualization_path, state["id"], frame_id),
        vis_color,
    )


def initialize_state_tracking(state, color_rgb, args, frame_id) -> None:
    """使用第一帧 mask 初始化单个目标的 2D tracker。

    Args:
        state: 单个目标的跟踪状态字典。
        color_rgb: 当前 RGB 图像。
        args: 命令行参数命名空间。
        frame_id: 当前帧编号。
    """
    if state["tracker"] is None:
        return
    state["tracker"].initialize(
        color_rgb,
        init_info={"mask": state["init_mask"]},
        mask_visualization_path=object_frame_path(
            args.debug_mask_dir, state["id"], frame_id
        ),
        bbox_visualization_path=object_frame_path(
            args.bbox_visualization_path, state["id"], frame_id
        ),
    )


def estimate_states_for_frame(
        states,
        color_rgb,
        depth_m,
        cam_k,
        args,
        frame_id,
        draw_posed_3d_box,
        draw_xyz_axis,
):
    """对所有目标执行当前帧的位姿初始化或跟踪更新。

    Args:
        states: 多目标跟踪状态列表。
        color_rgb: 当前 RGB 图像。
        depth_m: 单位为米的深度图。
        cam_k: 相机内参矩阵。
        args: 命令行参数命名空间。
        frame_id: 当前帧编号。
        draw_posed_3d_box: FoundationPose 3D bbox 绘制函数。
        draw_xyz_axis: FoundationPose 坐标轴绘制函数。

    Returns:
        目标 ID 到当前相机坐标系位姿的映射。
    """
    import torch

    pose_map_camera = {}
    for state in states:
        estimator = state["estimator"]
        if state["pose"] is None:
            pose = estimator.register(
                K=cam_k,
                rgb=color_rgb,
                depth=depth_m,
                ob_mask=state["init_mask"].astype(np.uint8) * 255,
                iteration=args.est_refine_iter,
            )
            state["pose"] = pose
            if state["kf"] is not None:
                state["kf_mean"], state["kf_covariance"] = state["kf"].initiate(
                    get_6d_pose_arr_from_mat(pose)
                )
            initialize_state_tracking(state, color_rgb, args, frame_id)
        else:
            if state["tracker"] is not None:
                bbox_2d = state["tracker"].track(
                    color_rgb,
                    mask_visualization_path=object_frame_path(
                        args.debug_mask_dir, state["id"], frame_id
                    ),
                    bbox_visualization_path=object_frame_path(
                        args.bbox_visualization_path, state["id"], frame_id
                    ),
                )
                print(
                    format_bbox_message(
                        source="tracker",
                        frame_id=frame_id,
                        object_id=state["id"],
                        object_name=state["name"],
                        bbox=bbox_2d,
                    ),
                    flush=True,
                )
                center_x = bbox_2d[0] + bbox_2d[2] / 2
                center_y = bbox_2d[1] + bbox_2d[3] / 2
                if state["kf"] is None:
                    estimator.pose_last = adjust_pose_to_image_point(
                        ob_in_cam=estimator.pose_last,
                        K=cam_k,
                        x=center_x,
                        y=center_y,
                    )
                else:
                    state["kf_mean"], state["kf_covariance"] = state["kf"].update(
                        state["kf_mean"],
                        state["kf_covariance"],
                        get_6d_pose_arr_from_mat(estimator.pose_last),
                    )
                    measurement_xy = np.array(
                        get_pose_xy_from_image_point(
                            ob_in_cam=estimator.pose_last,
                            K=cam_k,
                            x=center_x,
                            y=center_y,
                        )
                    )
                    state["kf_mean"], state["kf_covariance"] = state["kf"].update_from_xy(
                        state["kf_mean"],
                        state["kf_covariance"],
                        measurement_xy,
                    )
                    estimator.pose_last = torch.from_numpy(
                        get_mat_from_6d_pose_arr(state["kf_mean"][:6])
                    ).unsqueeze(0).to(estimator.pose_last.device)

            pose = estimator.track_one(
                rgb=color_rgb,
                depth=depth_m,
                K=cam_k,
                iteration=args.track_refine_iter,
            )
            state["pose"] = pose
            if state["tracker"] is not None and state["kf"] is not None:
                state["kf_mean"], state["kf_covariance"] = state["kf"].predict(
                    state["kf_mean"], state["kf_covariance"]
                )

        draw_and_save_pose_visualization(
            state=state,
            color_rgb=color_rgb,
            cam_k=cam_k,
            frame_id=frame_id,
            pose=pose,
            draw_posed_3d_box=draw_posed_3d_box,
            draw_xyz_axis=draw_xyz_axis,
            pose_visualization_path=args.pose_visualization_path,
        )
        pose_map_camera[state["id"]] = pose

    return pose_map_camera


def parse_args():
    """解析实时位姿估计脚本的命令行参数。

    Returns:
        argparse.Namespace，包含 RealSense、目标配置、输出目录和估计参数。
    """
    parser = argparse.ArgumentParser(
        description="Realtime RealSense FoundationPose++ tracker."
    )
    parser.add_argument("--rs_width", type=int, default=640)
    parser.add_argument("--rs_height", type=int, default=480)
    parser.add_argument("--rs_fps", type=int, default=30)
    parser.add_argument("--rs_serial", default=None)
    parser.add_argument("--objects_json", required=True)
    parser.add_argument("--pose_output_dir", default=str(PROJECT_ROOT / "test_data" / "poses"))
    parser.add_argument("--pose_map_camera_path", default=None)
    parser.add_argument("--pose_map_robot_path", default=None)
    parser.add_argument("--debug_frame_dir", default=str(PROJECT_ROOT / "debug" / "realsense_frames"), help="initial color and depth images for mask generation and debugging")
    parser.add_argument("--debug_mask_dir", default=str(PROJECT_ROOT / "debug" / "realsense_masks"))
    parser.add_argument("--bbox_visualization_path", default=str(PROJECT_ROOT / "debug" / "realsense_bboxes"))
    parser.add_argument("--pose_visualization_path", default=str(PROJECT_ROOT / "debug" / "realsense_pose_visualization"))
    parser.add_argument("--bbox_web_api_url", default=DEFAULT_BBOX_WEB_API_URL)
    parser.add_argument("--mask_web_api_url", default=DEFAULT_MASK_WEB_API_URL)
    parser.add_argument("--reference_img_path", default=None)
    parser.add_argument("--pose_estimate_interval", type=int, default=1)
    parser.add_argument("--max_frames", type=int, default=0, help="0 means run forever")
    parser.add_argument("--est_refine_iter", type=int, default=10)
    parser.add_argument("--track_refine_iter", type=int, default=5)
    parser.add_argument("--activate_2d_tracker", action="store_true")
    parser.add_argument("--activate_kalman_filter", action="store_true")
    parser.add_argument("--kf_measurement_noise_scale", type=float, default=0.05)
    parser.add_argument("--force_apply_color", action="store_true")
    parser.add_argument("--apply_color", type=json.loads, default="[0, 159, 237]")
    return parser.parse_args()


def main():
    """脚本主入口，负责相机启动、mask 初始化、实时估计与输出保存."""
    args = parse_args()
    if args.pose_estimate_interval <= 0:
        raise ValueError("--pose_estimate_interval must be positive")

    pose_output_dir = Path(args.pose_output_dir)
    pose_map_camera_path = Path(args.pose_map_camera_path) if args.pose_map_camera_path else (
        pose_output_dir / "pose_map_camera.json"
    )
    pose_map_robot_path = Path(args.pose_map_robot_path) if args.pose_map_robot_path else (
        pose_output_dir / "pose_map_robot.json"
    )

    from FoundationPose.estimater import (
        FoundationPose,
        PoseRefinePredictor,
        ScorePredictor,
        dr,
        draw_posed_3d_box,
        draw_xyz_axis,
        trimesh_add_pure_colored_texture,
    )

    camera_to_robot, objects = load_objects_config(args.objects_json)
    objects_by_id = {obj["id"]: obj for obj in objects}
    pipeline, align, depth_scale, cam_k = start_realsense(args)

    try:
        warmup_realsense(pipeline, align, depth_scale)
        color_rgb, depth_m, depth_mm = None, None, None
        while color_rgb is None:
            color_rgb, depth_m, depth_mm = read_realsense_frame(
                pipeline, align, depth_scale
            )

        first_frame_path = save_initial_debug_frame(
            color_rgb=color_rgb,
            depth_mm=depth_mm,
            debug_frame_dir=Path(args.debug_frame_dir),
        )
        run_initial_mask_generation(first_frame_path, objects, args)
        states = build_object_states(
            objects=objects,
            args=args,
            FoundationPose=FoundationPose,
            ScorePredictor=ScorePredictor,
            PoseRefinePredictor=PoseRefinePredictor,
            dr=dr,
            trimesh_add_pure_colored_texture=trimesh_add_pure_colored_texture,
        )

        frame_id = 0
        while args.max_frames <= 0 or frame_id < args.max_frames:
            if frame_id > 0:
                color_rgb, depth_m, _ = read_realsense_frame(
                    pipeline, align, depth_scale
                )
                if color_rgb is None:
                    continue

            if should_estimate_pose(frame_id, args.pose_estimate_interval):
                pose_map_camera = estimate_states_for_frame(
                    states=states,
                    color_rgb=color_rgb,
                    depth_m=depth_m,
                    cam_k=cam_k,
                    args=args,
                    frame_id=frame_id,
                    draw_posed_3d_box=draw_posed_3d_box,
                    draw_xyz_axis=draw_xyz_axis,
                )
                write_pose_outputs(
                    pose_map_camera=pose_map_camera,
                    objects_by_id=objects_by_id,
                    camera_to_robot=camera_to_robot,
                    pose_output_dir=pose_output_dir,
                    pose_map_camera_path=pose_map_camera_path,
                    pose_map_robot_path=pose_map_robot_path,
                    frame_id=frame_id,
                )

            frame_id += 1
    finally:
        pipeline.stop()


if __name__ == "__main__":
    main()

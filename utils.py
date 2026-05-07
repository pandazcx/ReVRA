#!/usr/bin/env python3
import os
import cv2
import glob
import logging
from datetime import datetime
from pathlib import Path
from typing import List, Union
import shutil
from collections import Counter
import oss2

DEGS = {"noise":"Denoising","motion_blur":"Deblurring","compression_artifacts":"Decompression","low_resolution":"Super-Resolution"}

def init_log(output_path: Path, config: dict) -> logging.Logger:
    log_filename = datetime.now().strftime("%Y%m%d_%H%M%S") + ".log"
    log_path = output_path / log_filename
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_path, encoding='utf-8'),
            logging.StreamHandler()
        ]
    )
    logger = logging.getLogger(__name__)
    
    logger.info("=" * 50)
    logger.info("Agent Pipeline 启动")
    logger.info("=" * 50)
    logger.info(f"Output Path: {output_path}")
    logger.info("Config Parameters:")
    for section, params in config.items():
        logger.info(f"  [{section}]: {params}")
    logger.info("=" * 50)
    
    return logger, log_path


def prepare_dirs(output_path: Path, input_path: Path) -> Path:

    input_name = input_path.stem if input_path else "unknown"

    run_dir = output_path / input_name
    run_dir.mkdir(parents=True, exist_ok=True)

    src_dir = run_dir / "src"
    src_dir.mkdir(parents=True, exist_ok=True)
    
    return run_dir, src_dir



def prepare_frames(input_path: Path, src_dir: Path, result_path:Path, num_sample: int, max_frames: int = 30) -> List[str]:

    temp_dir = result_path
    temp_dir.mkdir(parents=True, exist_ok=True)
    
    if input_path.is_dir():
        frame_paths = sorted(
            glob.glob(str(input_path / "*.png")) + 
            glob.glob(str(input_path / "*.jpg")) +
            glob.glob(str(input_path / "*.jpeg"))
        )
        if max_frames > 0:
            frame_paths = frame_paths[:max_frames]
        copy_files_list(frame_paths, temp_dir)
        return sample_frames_uniformly(frame_paths, num_sample, src_dir)
    else:
        frame_paths = extract_video_frames(input_path, temp_dir, max_frames=max_frames)
        sampled_paths = sample_frames_uniformly(frame_paths, num_sample, src_dir)
        
        return sampled_paths


def extract_video_frames(video_path: Path, output_dir: Path, max_frames: int = -1) -> List[str]:

    cap = cv2.VideoCapture(str(video_path))
    frame_paths = []
    frame_idx = 0
    
    while True:
        if max_frames > 0 and frame_idx >= max_frames:
            break
        ret, frame = cap.read()
        if not ret:
            break
        frame_path = output_dir / f"frame_{frame_idx:06d}.png"
        cv2.imwrite(str(frame_path), frame)
        frame_paths.append(str(frame_path))
        frame_idx += 1
    
    cap.release()
    return frame_paths


def sample_frames_uniformly(frame_paths: List[str], num_sample: int, src_dir: Path) -> List[str]:

    if not frame_paths:
        return []
    

    if len(frame_paths) <= num_sample:
        selected_indices = list(range(len(frame_paths)))
    else:

        selected_indices = [round(i * (len(frame_paths) - 1) / (num_sample - 1)) for i in range(num_sample)]
    

    sampled_paths = []
    for i, idx in enumerate(selected_indices):
        src_frame_path = Path(frame_paths[idx])
        dst_frame_path = src_dir / f"frame_{i:06d}.png"

        if src_frame_path.parent == src_dir:
            sampled_paths.append(str(src_frame_path))
        else:

            import shutil
            shutil.copy2(str(src_frame_path), str(dst_frame_path))
            sampled_paths.append(str(dst_frame_path))
    
    return sampled_paths



def get_subdir_level(child_path, parent_path, singledeg_num):
    diff = Path(child_path).relative_to(Path(parent_path))
    level = len(diff.parts)
    diff = str(diff).split('/')
    counts = Counter(diff)
    exceed = [item for item, count in counts.items() if count >= singledeg_num]
    return level, exceed
    

def scan_folder(root_path: str) -> Path:

    current = Path(root_path)
    while True:

        subdirs = [p for p in current.iterdir() if p.is_dir()]

        if len(subdirs) == 1:
            current = subdirs[0]
        else:
            break
    return current


def clean_up(root: str, keep: str) -> None:
    r = Path(root).resolve()
    k = Path(keep).resolve() if keep else None
    if k:
        try: k.relative_to(r)
        except ValueError: raise ValueError("wrong")

    for p in r.iterdir():
        rp = p.resolve()
        if rp == k: continue
        try: rp.relative_to(r)
        except ValueError: raise RuntimeError(f"wrong {p}")
        if p.is_dir(): shutil.rmtree(p)

def copy_files(src: str, dst: str) -> None:
    dst_path = Path(dst)
    dst_path.mkdir(parents=True, exist_ok=True)
    for f in Path(src).iterdir():
        if f.is_file(): shutil.copy2(f, dst_path / f.name)

def copy_files_list(src: List[str], dst: str) -> None:
    dst_path = Path(dst)
    dst_path.mkdir(parents=True, exist_ok=True)
    for f in src:
        f = Path(f)
        if f.is_file(): shutil.copy2(f, dst_path / f.name)




def is_low_resolution(image_path: str, min_width: int = 960, min_height: int = 540) -> bool:
    try:
        img = cv2.imread(image_path)
        if img is None:
            print(f"[ERROR] {image_path}")
            return False
        height, width = img.shape[:2]
        short_side = min(width, height)
        long_side = max(width, height)
        return short_side <= min_height and long_side <= min_width
    except Exception as e:
        print(f"[ERROR] {image_path}: {e}")
        return False 

def is_high_resolution(image_path: str, max_width: int = 1920, max_height: int = 1080) -> bool:
    try:
        img = cv2.imread(image_path)
        if img is None:
            print(f"[ERROR] {image_path}")
            return False
        height, width = img.shape[:2]
        short_side = min(width, height)
        long_side = max(width, height)
        return short_side > max_height or long_side > max_width
    except Exception as e:
        print(f"[ERROR] {image_path}: {e}")
        return False 



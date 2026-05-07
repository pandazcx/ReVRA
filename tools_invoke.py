#!/usr/bin/env python3

import os
import subprocess
from pathlib import Path

SCRIPT_PATH = Path(__file__).parent / "agent_tools" / "run_video_restoration.sh"

def run_restoration(model: str, task: str, cuda: int, input_path: str, output_path: str) -> bool:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(cuda)
    
    cmd = ["bash", str(SCRIPT_PATH), model, task, input_path, output_path]
    print(cmd)

    result = subprocess.run(cmd, env=env, capture_output=True, text=True, cwd=str(SCRIPT_PATH.parent))
    
    if result.returncode != 0:
        print(f"[ERROR]: {result.stderr}")
        return False
    
    return True


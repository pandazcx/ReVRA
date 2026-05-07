import os
import argparse
from inference_pipeline import UGC_Video_Agent


def parse_args():
    parser = argparse.ArgumentParser(description="ReVRA Inference")
    parser.add_argument("--config", type=str, required=True,
                        help="Path to config yaml file")
    parser.add_argument("--dataset_path", type=str, required=True,
                        help="Path to the dataset directory")
    parser.add_argument("--experience", action="store_true",
                        help="Enable experience mode")
    return parser.parse_args()


def main():
    args = parse_args()

    if not os.path.isfile(args.config):
        raise FileNotFoundError(f"Config file not found: {args.config}")
    if not os.path.isdir(args.dataset_path):
        raise NotADirectoryError(f"Dataset path not found: {args.dataset_path}")

    agent = UGC_Video_Agent(args.config)

    for video in sorted(os.listdir(args.dataset_path)):
        video_path = os.path.join(args.dataset_path, video)
        if not os.path.isdir(video_path):
            continue
        print(f"Processing: {video_path}")
        agent.run(video_path, args.experience)


if __name__ == "__main__":
    main()

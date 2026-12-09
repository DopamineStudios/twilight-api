#!/usr/bin/env python3
import os
import sys
from huggingface_hub import hf_hub_download

def main():
    repo_id = os.getenv("HF_MODEL_REPO", "prism-ml/Ternary-Bonsai-2-2B-gguf")
    model_file = os.getenv("HF_MODEL_FILE", "Ternary-Bonsai-2-2B-PTQ1_0.gguf")
    mmproj_file = os.getenv("HF_MMPROJ_FILE", "Ternary-Bonsai-2-2B-mmproj-Q8_0.gguf")
    token = os.getenv("HF_TOKEN")
    local_dir = os.getenv("MODELS_DIR", "/data/models")

    os.makedirs(local_dir, exist_ok=True)

    print(f"Downloading model {model_file} from {repo_id}...")
    hf_hub_download(
        repo_id=repo_id,
        filename=model_file,
        local_dir=local_dir,
        token=token
    )

    print(f"Downloading multimodal projector {mmproj_file} from {repo_id}...")
    hf_hub_download(
        repo_id=repo_id,
        filename=mmproj_file,
        local_dir=local_dir,
        token=token
    )
    print("All model assets downloaded successfully.")

if __name__ == "__main__":
    main()

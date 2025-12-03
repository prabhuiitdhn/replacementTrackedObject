from huggingface_hub import snapshot_download

# Hugging Face token
hf_token = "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"

# Model repo and local directory
model_repo = "lmms-lab/LLaVA-Video-7B-Qwen2"
local_dir = "\\ozd3090w\SDF\Users\Prabhu\multimodel\llava-model\\LLaVA-Video-7B-Qwen2"

# Download the model
snapshot_download(
    repo_id=model_repo,
    local_dir=local_dir,
    resume_download=True,
    token=hf_token
)

print(f"Model downloaded to {local_dir}")

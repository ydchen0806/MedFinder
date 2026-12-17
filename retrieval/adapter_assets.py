"""Download the three files for the 317-series MedFinder adapter experiment."""
import hashlib
from pathlib import Path
from shutil import copyfileobj

from huggingface_hub import hf_hub_download


def fetch(dest, repo, filename, revision, digest, kind="dataset"):
    path = Path(dest)
    if not path.exists():
        source = hf_hub_download(repo, filename, repo_type=kind, revision=revision)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(source, "rb") as src, path.open("xb") as dst:
            copyfileobj(src, dst)
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Check the existing file and its revision: {path}")
    print("Verified", path)


if __name__ == "__main__":
    fetch("data/meta_1.zip", "cyd0806/BIMCV-R", "meta_1.zip",
          "4f5b6099f0c75bfd1a9b9fa80d2048142ede1844",
          "aa01c4a00e3979f89f74b862ce2411c84a8e7c3e459c02a153bc6f22c13947ce")
    fetch("data/features.npz", "chn123/spectre-ctrate-bimcv-500-benchmarks",
          "v5_corrected_spectre/spectre_bimcv_317_v5_embeddings.npz",
          "32a63a79bdfb491df8185b25259f129729ec9c5a",
          "3d795370fe2b17a5a31c97f7750475439a6e286b401c130d2c79d084dcbf624c")
    fetch("released/model.safetensors", "cyd0806/MedFinder-SPECTRE-Adapter",
          "model.safetensors", "1ce5872a91689231f30d441b2f04ee9ef2984dda",
          "380335192ad7ef1c057728b27739a198f394c5a9f44d1c7af3b9d5b4aae89b30",
          kind="model")

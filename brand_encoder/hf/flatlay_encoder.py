"""Minimal loader for the flat-lay brand encoders.

    from flatlay_encoder import load
    model = load("siglip2-so400m-ft12")          # or "fashionsiglip-ft6", or a local folder
    emb = model.embed([PIL.Image.open("garment.jpg")])   # (N, 512) L2-normalised

Matching: cosine similarity; a brand prototype is the mean of its k support embeddings.
"""
import json, os
import torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image

REPO = "radagon213/flatlay-brand-encoder"

class _PadSquare:
    def __call__(self, im):
        w, h = im.size; s = max(w, h)
        c = Image.new("RGB", (s, s), (255, 255, 255)); c.paste(im, ((s - w) // 2, (s - h) // 2)); return c

class FlatlayEncoder(nn.Module):
    def __init__(self, folder, device=None):
        super().__init__()
        import open_clip, torchvision.transforms as T
        from safetensors.torch import load_file
        cfg = json.load(open(os.path.join(folder, "config.json")))
        arch, pre = cfg["base_model_open_clip"], cfg["base_pretrained"]
        if arch.startswith("hf-hub:"):
            clip, _, pp = open_clip.create_model_and_transforms(arch)
        else:
            # build the architecture without downloading base weights, but with the base model's preprocessing
            pc = open_clip.get_pretrained_cfg(arch, pre)
            clip, _, pp = open_clip.create_model_and_transforms(
                arch, pretrained=None, image_mean=pc.get("mean"), image_std=pc.get("std"),
                image_interpolation=pc.get("interpolation"), image_resize_mode=pc.get("resize_mode"))
        self.visual = clip.visual
        sd = load_file(os.path.join(folder, "model.safetensors"))
        self.visual.load_state_dict({k[7:]: v.float() for k, v in sd.items() if k.startswith("visual.")})
        hs = {k[5:]: v for k, v in sd.items() if k.startswith("head.")}
        d_in, d_out = hs["0.weight"].shape[1], hs["2.weight"].shape[0]
        self.head = nn.Sequential(nn.Linear(d_in, 1024), nn.GELU(), nn.Linear(1024, d_out)); self.head.load_state_dict(hs)
        self.transform = T.Compose([_PadSquare(), pp])
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.to(self.device).eval()

    @torch.no_grad()
    def embed(self, images, batch_size=64):
        out = []
        for i in range(0, len(images), batch_size):
            x = torch.stack([self.transform(im.convert("RGB")) for im in images[i:i + batch_size]]).to(self.device)
            with torch.autocast(self.device if self.device != "cpu" else "cpu", dtype=torch.float16, enabled=self.device == "cuda"):
                z = self.head(self.visual(x).float())
            out.append(F.normalize(z.float(), dim=-1).cpu())
        return torch.cat(out)

def load(name_or_path, device=None):
    if os.path.isdir(name_or_path):
        return FlatlayEncoder(name_or_path, device)
    from huggingface_hub import snapshot_download
    root = snapshot_download(REPO, allow_patterns=[f"{name_or_path}/*"])
    return FlatlayEncoder(os.path.join(root, name_or_path), device)

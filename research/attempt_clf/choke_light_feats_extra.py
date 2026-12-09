"""Extra CLIP features (mirrored ViT-B-32, ViT-B-16 normal and mirrored) for the choke-on light, cached in data/attempt_clf/choke_light/."""
import numpy as np, torch, open_clip, sys
from PIL import Image, ImageOps
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
SP = ROOT / "data/attempt_clf/choke_light"  # cached CLIP features (LOCAL ONLY, git-ignored)
paths = list(np.load(SP / "feats_light.npz", allow_pickle=True)["p"])
for arch, pre, flip, name in [("ViT-B-32", "laion2b_s34b_b79k", True, "b32_flip"),
                              ("ViT-B-16", "laion2b_s34b_b88k", False, "b16"),
                              ("ViT-B-16", "laion2b_s34b_b88k", True, "b16_flip")]:
    out = SP / f"feats_{name}.npy"
    if out.exists(): continue
    model, _, prep = open_clip.create_model_and_transforms(arch, pretrained=pre); model.eval()
    X = []
    with torch.no_grad():
        for b in range(0, len(paths), 64):
            ims = []
            for p in paths[b:b+64]:
                im = Image.open(p).convert("RGB")
                ims.append(prep(ImageOps.mirror(im) if flip else im))
            e = model.encode_image(torch.stack(ims)); X.append((e / e.norm(dim=-1, keepdim=True)).numpy())
            if b % 3200 == 0: print(name, b, len(paths), flush=True)
    np.save(out, np.concatenate(X)); print("done", name, flush=True)

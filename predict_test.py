#!/usr/bin/env python3
import argparse
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
import matplotlib.pyplot as plt

import torch
import torchvision.transforms.functional as TF

from rfdetr import RFDETRBase  # choose *Base/Small/Medium/Large* to match your model

MEAN = [0.485, 0.456, 0.406]
STD  = [0.229, 0.224, 0.225]

def imread_rgb(path: str) -> Image.Image:
    return Image.open(path).convert("RGB")

def preprocess(pil_img: Image.Image, size: int, device):
    # PIL -> [0,1] -> resize -> normalize -> CxHxW on device
    t = TF.to_tensor(pil_img)
    t = TF.resize(t, [size, size], antialias=True)
    t = TF.normalize(t, mean=MEAN, std=STD)
    return t.to(device)

def draw_predictions(image_path: str, boxes, scores, labels, thresh=0.4, class_names=None):
    im = Image.open(image_path).convert("RGB")
    dr = ImageDraw.Draw(im)
    for (x1,y1,x2,y2), s, c in zip(boxes, scores, labels):
        if s < thresh:
            continue
        dr.rectangle([x1,y1,x2,y2], outline="red", width=3)
        name = str(int(c))
        if class_names and int(c) < len(class_names):
            name = class_names[int(c)]
        dr.text((x1, y1), f"{name}:{s:.2f}", fill="red")
    return im

def main():
    ap = argparse.ArgumentParser("RF-DETR fusion inference (FG||BG, diff computed inside model)")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--fg", required=True)
    ap.add_argument("--bg", required=True)
    ap.add_argument("--resolution", type=int, default=896)
    ap.add_argument("--num-classes", type=int, default=2)
    ap.add_argument("--threshold", type=float, default=0.4)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    device = torch.device(args.device)

    # 1) Build wrapper and load checkpoint
    detector = RFDETRBase(
        num_classes=args.num_classes,
        resolution=args.resolution,
        device=args.device,
        pretrain_weights=None,
        fusion=True, 
    )
    state = torch.load(args.weights, map_location='cpu', weights_only=False)
    detector.model.model.load_state_dict(state["model"], strict=True)
    detector.model.model.eval()

    # 2) Read images (FG and BG must be same original size)
    fg = imread_rgb(args.fg)
    bg = imread_rgb(args.bg)
    if (bg.width, bg.height) != (fg.width, fg.height):
        bg = bg.resize((fg.width, fg.height), Image.BILINEAR)

    H0, W0 = fg.height, fg.width  # original size for box rescaling

    # 3) Preprocess both streams identically; DO NOT compute diff here
    fg_t  = preprocess(fg, args.resolution, device)   # [3,H,W]
    bg_t  = preprocess(bg, args.resolution, device)   # [3,H,W]
    x6 = torch.cat([fg_t, bg_t], dim=0).unsqueeze(0)  # [1,6,H,W]

    # 4) Forward + postprocess (model computes diff/fusion internally)
    model = detector.model.model
    post  = detector.model.postprocessors["bbox"]
    with torch.inference_mode():
        outputs = model(x6)  # {'pred_logits','pred_boxes'}
        target_sizes = torch.tensor([[H0, W0]], device=device)
        result = post(outputs, target_sizes)[0]

    print(result['labels'])
    # 5) Visualize
    vis = draw_predictions(
        args.fg,
        boxes=result["boxes"].cpu().numpy(),
        scores=result["scores"].cpu().numpy(),
        labels=result["labels"].cpu().numpy(),
        thresh=args.threshold,
        class_names=getattr(detector.model, "class_names", None),
    )

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        vis.save(args.out)
        print(f"Saved: {args.out}")
    else:
        plt.imshow(np.asarray(vis)); plt.axis("off"); plt.tight_layout(); plt.show()

if __name__ == "__main__":
    main()

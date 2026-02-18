# evaluate_scenes100_masked.py
import argparse
import json
from pathlib import Path
from collections import defaultdict

import numpy as np
from PIL import Image, ImageDraw

import torch
from torch.utils.data import DataLoader
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from rfdetr import RFDETRBase, RFDETRMedium, RFDETRNano
from rfdetr.util.misc import NestedTensor, nested_tensor_from_tensor_list, collate_fn
from rfdetr.datasets.scenes100 import Scenes100DetrDataset, make_coco_transforms

video_id_list = SCENES=("001" "003"
"005" "006" "007" "008" "009" "011" "012" "013" "014" "015" 
  "016" "017" "019" "020" "023" "025" "027" "034" "036" "039" "040" "043" 
  "044" "046" "048" "049" "050" "051" "053" "054" "055" "056" "058" "059" 
  "060" "066" "067" "068" "069" "070" "071" "073" "074" "075" "076" "077" 
  "080" "085" "086" "087" "088" "090" "091" "092" "093" "094" "095" "098" 
  "099" "105" "108" "110" "112" "114" "115" "116" "117" "118" "125" "127" 
  "128" "129" "130" "131" "132" "135" "136" "141" "146" "148" "149" "150" 
  "152" "154" "156" "158" "159" "160" "161" "164" "169" "170" "171" 
  "172" "175" "178" "179"
)

COCO_STAT_KEYS = ["AP", "AP50", "AP75", "AP_small", "AP_medium", "AP_large", "AR1", "AR10", "AR100", "AR_small", "AR_medium", "AR_large"]

def _stats_to_dict(stats_arr: np.ndarray) -> dict:
    d = {}
    for i, k in enumerate(COCO_STAT_KEYS):
        try: v = float(stats_arr[i])
        except Exception: v = float('nan')
        d[k] = v
    return d

def _ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)

# --- Helper: IoU for Confusion Matrix ---
def _box_iou_numpy(box1, box2):
    area1 = (box1[:, 2] - box1[:, 0]) * (box1[:, 3] - box1[:, 1])
    area2 = (box2[:, 2] - box2[:, 0]) * (box2[:, 3] - box2[:, 1])
    lt = np.maximum(box1[:, None, :2], box2[:, :2])
    rb = np.minimum(box1[:, None, 2:], box2[:, 2:])
    wh = (rb - lt).clip(min=0)
    inter = wh[:, :, 0] * wh[:, :, 1]
    union = area1[:, None] + area2 - inter
    return inter / (union + 1e-6)

# --- Helper: Per Class Metrics ---
def calculate_per_class_metrics(coco_gt, coco_dt):
    per_class_ap = {}
    per_class_ap50 = {}
    cat_ids = sorted(coco_gt.getCatIds())
    for cat_id in cat_ids:
        cat_info = coco_gt.loadCats(cat_id)
        cat_name = cat_info[0]['name'] if cat_info else str(cat_id)
        
        # Skip "None" class
        if cat_name == 'None':
            continue

        coco_eval_cat = COCOeval(coco_gt, coco_dt, iouType="bbox")
        coco_eval_cat.params.catIds = [cat_id]
        
        import sys, io
        original_stdout = sys.stdout
        sys.stdout = io.StringIO()
        try:
            coco_eval_cat.evaluate()
            coco_eval_cat.accumulate()
            coco_eval_cat.summarize()
            ap_val = float(coco_eval_cat.stats[0])
            ap50_val = float(coco_eval_cat.stats[1])
            per_class_ap[cat_name] = ap_val if ap_val >= 0 else 0.0
            per_class_ap50[cat_name] = ap50_val if ap50_val >= 0 else 0.0
        except Exception:
            per_class_ap[cat_name] = float('nan')
            per_class_ap50[cat_name] = float('nan')
        finally:
            sys.stdout = original_stdout
    return per_class_ap, per_class_ap50

# --- Helper: Confusion Matrix ---
def calculate_confusion_matrix(coco_gt, coco_dt, iou_thresh=0.5, max_dets=100):
    # 1. Get all categories, but EXCLUDE "None"
    all_cat_ids = sorted(coco_gt.getCatIds())
    cat_ids = []
    for c in all_cat_ids:
        name = coco_gt.loadCats(c)[0]['name']
        if name != 'None':  # Explicitly remove None from the matrix
            cat_ids.append(c)
            
    cat2idx = {c: i for i, c in enumerate(cat_ids)}
    idx2name = {i: coco_gt.loadCats(c)[0]['name'] for c, i in cat2idx.items()}
    
    num_classes = len(cat_ids)
    matrix = np.zeros((num_classes + 1, num_classes + 1), dtype=int)
    img_ids = sorted(coco_gt.getImgIds())
    
    for img_id in img_ids:
        # Load GT
        ann_ids = coco_gt.getAnnIds(imgIds=img_id)
        anns = coco_gt.loadAnns(ann_ids)
        gt_boxes = []
        gt_classes = []
        for a in anns:
            if 'bbox' in a:
                if a['category_id'] in cat2idx: # Only valid classes
                    gt_boxes.append(_xywh_to_xyxy(a['bbox']))
                    gt_classes.append(cat2idx[a['category_id']])
        
        gt_boxes = np.array(gt_boxes) if gt_boxes else np.empty((0, 4))
        gt_classes = np.array(gt_classes, dtype=int)
        gt_matched = np.zeros(len(gt_classes), dtype=bool)

        # Load Dets
        dt_anns = coco_dt.getAnnIds(imgIds=img_id)
        dt_anns = coco_dt.loadAnns(dt_anns)
        
        # -----------------------------------------------------------------------

        dt_boxes = []
        dt_classes = []
        for d in dt_anns:
            if d['category_id'] in cat2idx: # Only valid classes
                dt_boxes.append(_xywh_to_xyxy(d['bbox']))
                dt_classes.append(cat2idx[d['category_id']])
            
        dt_boxes = np.array(dt_boxes) if dt_boxes else np.empty((0, 4))
        dt_classes = np.array(dt_classes, dtype=int)
        
        # If no valid preds, all GTs are Missed
        if len(dt_boxes) == 0:
            for g_cls in gt_classes: matrix[g_cls, num_classes] += 1
            continue
        # If no valid GTs, all Preds are False Positives
        if len(gt_boxes) == 0:
            for d_cls in dt_classes: matrix[num_classes, d_cls] += 1
            continue
        
        # Calculate IoU [Num_DT, Num_GT]
        
        ious = _box_iou_numpy(dt_boxes, gt_boxes)
        
        for i, dt_cls in enumerate(dt_classes):
            max_iou = -1.0
            best_gt_idx = -1
            if ious.shape[1] > 0:
                best_gt_idx = np.argmax(ious[i])
                max_iou = ious[i, best_gt_idx]
            
            if max_iou >= iou_thresh and not gt_matched[best_gt_idx]:
                gt_cls = gt_classes[best_gt_idx]
                matrix[gt_cls, dt_cls] += 1 
                gt_matched[best_gt_idx] = True
            else:
                matrix[num_classes, dt_cls] += 1
                
        for i, gt_cls in enumerate(gt_classes):
            if not gt_matched[i]:
                matrix[gt_cls, num_classes] += 1
                
    return matrix, idx2name


@torch.no_grad()
def evaluate_one_video(args, model, post, device, vid: str) -> dict:
    root = Path(args.scenes100_path)
    ann_file_valid = root / "annotation" / vid / "annotations.json"
    assert ann_file_valid.exists(), f"Missing {ann_file_valid}"

    transforms = make_coco_transforms("norm", args.resolution)
    dset = Scenes100DetrDataset(
        scenes100_path=str(root),
        video_id=vid,
        ann_file=str(ann_file_valid),
        image_set="val",
        transforms=transforms,
        debug=True,
        include_background=args.include_background,
        background_strategy=args.background_strategy,
    )
    
    # --- Statistics (Frames & GT) ---
    coco_gt_stat = dset.coco
    total_frames = len(dset)
    total_gt = len(coco_gt_stat.getAnnIds())
    gt_per_class = {}
    print(total_gt)
    

    none_cat_id = None
    valid_cat_ids_for_eval = []
    
    for cid, cinfo in dset.coco.cats.items():
        if cinfo['name'] == 'None':
            none_cat_id = cid
        else:
            valid_cat_ids_for_eval.append(cid)
            
    for cat_id in valid_cat_ids_for_eval:
        cat_name = coco_gt_stat.loadCats(cat_id)[0]['name']
        count = len(coco_gt_stat.getAnnIds(catIds=[cat_id]))
        gt_per_class[cat_name] = count
    
    loader = DataLoader(
        dset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=collate_fn,
    )
    
    first = dset.coco.loadImgs(dset.img_ids[0])[0]
    mask_bool = load_video_mask(root, vid, int(first["width"]), int(first["height"]))
    #print(mask_bool)
    if mask_bool is None:
        print(f"⚠️ ALERT: No mask loaded for video {vid}! Filter will be skipped.")

    if mask_bool is not None and args.save_viz:
        print("mask overlay")
        sample_img_path = dset.coco.imgs[first["id"]]["file_name"]
        preview_path = Path(args.viz_dir) / vid / f"{vid}_mask_preview.png"
        _ensure_dir(preview_path.parent)
        save_mask_overlay(sample_img_path, mask_bool, str(preview_path))

    results = []

    for imgs, targets in loader:
        if isinstance(imgs, NestedTensor):
            samples = imgs.to(device)
        else:
            samples = nested_tensor_from_tensor_list([im.to(device) for im in imgs])

        outputs = model(samples)
        sizes = torch.stack([t["orig_size"] for t in targets]).to(device)
        pred_list = post(outputs, sizes)

        for dets, tgt in zip(pred_list, targets):
            image_id = int(tgt["image_id"])
            img_path = dset.coco.imgs[image_id]["file_name"]

            scores = dets["scores"].cpu().numpy()
            labels = dets["labels"].cpu().numpy().astype(int)
            boxes  = dets["boxes"].cpu().numpy()
            

            # Filter "None"
            if none_cat_id is not None:
                keep_valid = labels != none_cat_id
                scores, labels, boxes = scores[keep_valid], labels[keep_valid], boxes[keep_valid]

            keep = scores >= args.conf_thresh
            scores, labels, boxes = scores[keep], labels[keep], boxes[keep]
            
            if args.remap_to_2class:
                is_person = (labels == COCO_INDEX["person"])
                is_vehicle = np.isin(labels, list(VEHICLE_SET))
                keep_mask = is_person | is_vehicle
                scores = scores[keep_mask]
                labels = labels[keep_mask] 
                boxes = boxes[keep_mask]
                is_person_kept = is_person[keep_mask]
                if len(labels) > 0:
                    labels = np.where(is_person_kept, 0, 1)

            if mask_bool is not None:
                keep2 = np.array([not bbox_corners_in_mask(b, mask_bool) for b in boxes], dtype=bool)
                scores, labels, boxes = scores[keep2], labels[keep2], boxes[keep2]

            for s, c, b in zip(scores, labels, boxes):
                results.append({
                    "image_id": image_id,
                    "category_id": int(c),
                    "bbox": xyxy_to_xywh(b),
                    "score": float(s),
                })

            if args.save_viz:
                coco_gt = dset.coco
                ann_ids = coco_gt.getAnnIds(imgIds=[image_id])
                gt_xywh_list = coco_gt.loadAnns(ann_ids)

                det_xyxy_list = [
                    {"bbox": [float(x1), float(y1), float(x2), float(y2)],
                     "category_id": int(c),
                     "score": float(s)}
                    for (x1, y1, x2, y2), c, s in zip(boxes, labels, scores)
                ]
                vid_viz_dir = Path(args.viz_dir) / vid
                _ensure_dir(vid_viz_dir)
                stem = f"{vid}_{image_id}"
                save_gt_and_det_visuals_with_mask(
                    img_path=img_path,
                    mask_bool=mask_bool,
                    gt_xywh_list=gt_xywh_list,
                    det_xyxy_list=det_xyxy_list,
                    out_dir=str(vid_viz_dir),
                    stem=stem,
                )

    print(f"[eval:{vid}] {total_frames} images, {len(results)} detections, {total_gt} GTs")

    coco_gt: COCO = dset.coco
    if 'info' not in coco_gt.dataset: coco_gt.dataset['info'] = {}
    if 'licenses' not in coco_gt.dataset: coco_gt.dataset['licenses'] = []
    coco_gt.createIndex()

    per_class_ap = {}
    per_class_ap50 = {}
    conf_matrix = None
    matrix_names = {}

    if len(results) == 0:
        print(f"[eval:{vid}] No detections to evaluate.")
        stats = np.full(12, np.nan, dtype=float)
        metrics = _stats_to_dict(stats)
    else:
        coco_dt = coco_gt.loadRes(results)
        
        coco_eval = COCOeval(coco_gt, coco_dt, iouType="bbox")
        
        # Exclude None from Global Mean AP
        if len(valid_cat_ids_for_eval) > 0:
            coco_eval.params.catIds = valid_cat_ids_for_eval

        coco_eval.evaluate()
        coco_eval.accumulate()
        coco_eval.summarize()
        stats = coco_eval.stats.copy()
        metrics = _stats_to_dict(stats)
        
        per_class_ap, per_class_ap50 = calculate_per_class_metrics(coco_gt, coco_dt)
        # --- NEW: Pass max_dets=100 here ---
        conf_matrix, matrix_names = calculate_confusion_matrix(coco_gt, coco_dt, max_dets=100)

    out_root = Path(getattr(args, 'output_dir', 'eval_results'))
    vid_dir = out_root / vid
    _ensure_dir(vid_dir)
    with open(vid_dir / f"detections_{vid}.json", "w") as f:
        json.dump(results, f)
        
    metrics_to_save = {
        "video_id": vid, 
        "total_frames": total_frames,
        "total_ground_truth": total_gt,
        "ground_truth_per_class": gt_per_class,
        "num_detections": len(results), 
        "metrics": metrics,
        "per_class_ap": per_class_ap,
        "per_class_ap50": per_class_ap50,
        "confusion_matrix": conf_matrix.tolist() if conf_matrix is not None else [],
        "matrix_labels": list(matrix_names.values()) + ["background"] if matrix_names else []
    }
    with open(vid_dir / f"metrics_{vid}.json", "w") as f:
        json.dump(metrics_to_save, f, indent=2)

    return {
        "video_id": vid,
        "stats": stats,
        "metrics": metrics,
        "per_class_ap": per_class_ap,
        "per_class_ap50": per_class_ap50,
        "confusion_matrix": conf_matrix,
        "matrix_names": matrix_names
    }

# ---------------- Utils & Main ----------------
COCO_INDEX = { "person": 1, "bicycle": 2, "car": 3, "motorcycle": 4, "bus": 6, "train": 7, "truck": 8, "boat": 9 }
VEHICLE_SET = (COCO_INDEX["car"], COCO_INDEX["bus"], COCO_INDEX["truck"])

def load_video_mask(scenes100_root: Path, video_id: str, ref_w: int, ref_h: int):
    mask_json = scenes100_root / "masks.json"
    if not mask_json.exists(): return None
    with open(mask_json, "r") as f: all_masks = json.load(f)
    polys = next((item.get("polygons", []) for item in all_masks if str(item.get("video")) == str(video_id)), None)
    if not polys: return None
    mask_img = Image.new("L", (ref_w, ref_h), 0)
    draw = ImageDraw.Draw(mask_img)
    for poly in polys:
        if isinstance(poly, dict): pts = list(zip(poly["all_points_x"], poly["all_points_y"]))
        else: it = iter(poly); pts = list(zip(it, it))
        if len(pts) >= 3:
            draw.polygon([(int(round(x)), int(round(y))) for x, y in pts], outline=1, fill=1)
    return np.array(mask_img, dtype=np.uint8) > 0

def save_mask_overlay(sample_img_path: str, mask_bool: np.ndarray, out_path: str):
    img = Image.open(sample_img_path).convert("RGB")
    mask_vis = Image.fromarray((mask_bool.astype(np.uint8) * 255)).resize(img.size, Image.NEAREST)
    overlay = Image.new("RGBA", img.size, (255, 0, 0, 120))
    base = img.convert("RGBA")
    base.paste(overlay, (0, 0), mask_vis)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    base.save(out_path)

def bbox_corners_in_mask(b, mask_bool):
    if mask_bool is None: return False
    x1, y1, x2, y2 = b
    H, W = mask_bool.shape
    x1, x2 = int(np.clip(x1, 0, W - 1)), int(np.clip(x2, 0, W - 1))
    y1, y2 = int(np.clip(y1, 0, H - 1)), int(np.clip(y2, 0, H - 1))
    return mask_bool[y1, x1] or mask_bool[y1, x2] or mask_bool[y2, x1] or mask_bool[y2, x2]

def xyxy_to_xywh(b):
    x1, y1, x2, y2 = b
    return [float(x1), float(y1), float(max(0.0, x2 - x1)), float(max(0.0, y2 - y1))]

def _xywh_to_xyxy(b):
    x, y, w, h = map(float, b)
    return [x, y, x + w, y + h]

def _draw_boxes(img: Image.Image, anns, color=(0, 255, 0), width=3, with_labels=True):
    out = img.copy()
    drw = ImageDraw.Draw(out)
    for a in anns:
        x1, y1, x2, y2 = a['bbox']
        drw.rectangle([x1, y1, x2, y2], outline=color, width=width)
        if with_labels:
            label = f"{a['category_id']}:{a['score']:.2f}" if 'score' in a else str(a['category_id'])
            drw.text((x1 + 3, y1), label, fill=(255, 255, 255))
    return out

def _overlay_mask(img: Image.Image, mask_bool: np.ndarray | None, alpha=0.3):
    if mask_bool is None: return img
    h, w = mask_bool.shape
    if img.size != (w, h):
        mask_img = Image.fromarray(mask_bool.astype(np.uint8) * 255, 'L').resize(img.size, Image.NEAREST)
        mask = np.array(mask_img) > 0
    else: mask = mask_bool
    rgba = img.convert("RGBA")
    overlay = Image.new("RGBA", rgba.size, (255, 0, 0, int(255 * alpha)))
    mask_img = Image.fromarray((mask.astype(np.uint8) * 255), 'L')
    out = Image.alpha_composite(rgba, Image.composite(overlay, Image.new("RGBA", rgba.size, (0, 0, 0, 0)), mask_img))
    return out.convert("RGB")

def save_gt_and_det_visuals_with_mask(img_path, mask_bool, gt_xywh_list, det_xyxy_list, out_dir, stem):
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    base = Image.open(img_path).convert("RGB")
    gts_xyxy = [{'bbox': _xywh_to_xyxy(g['bbox']), 'category_id': int(g['category_id'])} for g in gt_xywh_list]
    dets_xyxy = [{'bbox': list(map(float, d['bbox'])), 'category_id': int(d['category_id']), 'score': float(d['score'])} for d in det_xyxy_list]
    
    def _keep(ann): return not bbox_corners_in_mask(ann['bbox'], mask_bool) if mask_bool is not None else True
    gts_f, dets_f = [a for a in gts_xyxy if _keep(a)], [a for a in dets_xyxy if _keep(a)]

    img_gt = _draw_boxes(_overlay_mask(base, mask_bool), gts_f, color=(0, 255, 0))
    img_gt.save(str(Path(out_dir) / f"{stem}_gt_masked.jpg"))
    img_dt = _draw_boxes(_overlay_mask(base, mask_bool), dets_f, color=(255, 215, 0))
    img_dt.save(str(Path(out_dir) / f"{stem}_det_masked.jpg"))

@torch.no_grad()
def main():
    ap = argparse.ArgumentParser("Scenes100 masked validation (RF-DETR)")
    ap.add_argument("--scenes100_path", type=str, required=True, help="Path to scenes100 root")
    ap.add_argument("--video_id", type=str, required=True, help='e.g. 001, or "all"')
    ap.add_argument("--checkpoint", type=str, required=True, help="RF-DETR checkpoint (.pth)")
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--batch_size", type=int, default=2)
    ap.add_argument("--num_workers", type=int, default=0)
    ap.add_argument("--resolution", type=int, default=640)
    ap.add_argument("--include_background", action="store_true")
    ap.add_argument("--background_strategy", choices=["nearest", "last"], default="nearest")
    ap.add_argument("--fusion", action="store_true")
    ap.add_argument("--topk", type=int, default=100)
    ap.add_argument("--conf_thresh", type=float, default=0.0)
    ap.add_argument("--remap_to_2class", action="store_true")
    ap.add_argument("--save_viz", action="store_true")
    ap.add_argument("--viz_dir", type=str, default="viz_masked")
    ap.add_argument("--output_dir", type=str, default="eval_results_640Base")
    ap.add_argument("--scale", type=str ,default="nano")
    args = ap.parse_args()
    
    device = torch.device(args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu")
    if(args.scale == "medium"):
        trainer = RFDETRMedium(device=str(device), pretrain_weights=args.checkpoint, fusion=args.fusion)
    else:
        trainer = RFDETRNano(device=str(device), pretrain_weights=args.checkpoint, fusion=args.fusion)
        
    model = trainer.model.model.to(device).eval()
    post = trainer.model.postprocessors["bbox"]
    print(f"Inspecting checkpoint: {args.checkpoint} ...")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    if 'ema_model' in checkpoint:
        print("✅ Found 'ema_model' in checkpoint. Overwriting with EMA weights.")
        ema_state_dict = checkpoint['ema_model']
        
        # Clean up 'module.' prefix if necessary
        new_state_dict = {k.replace('module.', ''): v for k, v in ema_state_dict.items()}
        
        # Load the EMA weights
        model.load_state_dict(new_state_dict, strict=True)
    else:
        print("⚠️ No 'ema_model' found in checkpoint. Continuing with standard (non-EMA) weights.")

    # 3. Proceed with evaluation
    post = trainer.model.postprocessors["bbox"]

    vids = list(video_id_list) if args.video_id.lower() == "all" else [v.strip() for v in args.video_id.split(",") if v.strip()]

    all_stats = []
    all_per_class_ap = defaultdict(list)
    all_per_class_ap50 = defaultdict(list)
    global_confusion_matrix = None
    global_matrix_names = {}

    for vid in vids:
        res = evaluate_one_video(args, model, post, device, vid)
        all_stats.append(res["stats"])
        
        for cat, val in res.get("per_class_ap", {}).items():
            if not np.isnan(val): all_per_class_ap[cat].append(val)
        for cat, val in res.get("per_class_ap50", {}).items():
            if not np.isnan(val): all_per_class_ap50[cat].append(val)
            
        mat = res.get("confusion_matrix")
        names = res.get("matrix_names")
        if mat is not None and names:
            if global_confusion_matrix is None:
                global_confusion_matrix = mat
                global_matrix_names = names
            elif global_confusion_matrix.shape == mat.shape:
                global_confusion_matrix += mat

    if len(all_stats) > 0:
        M = np.stack(all_stats, axis=0)
        mean_dict = _stats_to_dict(np.nanmean(M, axis=0))
        std_dict  = _stats_to_dict(np.nanstd(M, axis=0, ddof=0))
        
        mean_per_class_ap = {k: float(np.mean(v)) for k, v in all_per_class_ap.items()}
        mean_per_class_ap50 = {k: float(np.mean(v)) for k, v in all_per_class_ap50.items()}

        out_root = Path(getattr(args, 'output_dir', 'eval_results'))
        _ensure_dir(out_root)
        summary = {
            "videos": vids,
            "mean": mean_dict,
            "std": std_dict,
            "mean_per_class_ap": mean_per_class_ap,
            "mean_per_class_ap50": mean_per_class_ap50,
            "global_confusion_matrix": global_confusion_matrix.tolist() if global_confusion_matrix is not None else [],
            "matrix_labels": list(global_matrix_names.values()) + ["background"]
        }
        with open(out_root / "summary.json", "w") as f:
            json.dump(summary, f, indent=2)

        print("\n===== Aggregate across videos =====")
        for k in COCO_STAT_KEYS:
            print(f"{k:>9}: mean={mean_dict[k]:.4f}  std={std_dict[k]:.4f}")
            
        print("\n===== Mean AP / AP50 per Class =====")
        cats = sorted(mean_per_class_ap.keys())
        print(f"{'Class':<15} {'AP':<8} {'AP50':<8}")
        print("-" * 35)
        for cat in cats:
            print(f"{cat:<15} {mean_per_class_ap[cat]:.4f}   {mean_per_class_ap50.get(cat, 0):.4f}")

        if global_confusion_matrix is not None:
            print("\n===== Global Confusion Matrix =====")
            labels = list(global_matrix_names.values()) + ["background"]
            print("Rows = GT, Cols = Pred")
            print(f"{'':<12} " + " ".join([f"{l[:10]:>10}" for l in labels]))
            for i, row_label in enumerate(labels):
                row_str = " ".join([f"{val:>10d}" for val in global_confusion_matrix[i]])
                print(f"{row_label[:10]:<12} {row_str}")

if __name__ == "__main__":
    main()
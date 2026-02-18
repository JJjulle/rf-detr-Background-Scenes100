import torch
import gzip
import json
from pathlib import Path
from PIL import Image, ImageDraw
import matplotlib.pyplot as plt
import argparse
import random


from pycocotools.coco import COCO
from .coco import make_coco_transforms, ConvertCoco, make_coco_transforms_square_div_64
from .training_frames import TrainingFrames
import torch
import re, bisect
from torchvision.utils import draw_bounding_boxes
import torchvision.transforms.functional as F
import torchvision






import numpy as np
import copy
import torch








def load_valid_mask(mask_path, size_wh):
   # Returns a boolean HxW array for the image size
   mask = Image.open(mask_path).convert('L')
   # ensure mask matches image size
   if mask.size != size_wh:
       mask = mask.resize(size_wh, resample=Image.NEAREST)
   return np.array(mask) > 0


def center_in_mask(box_xyxy, valid_mask):
   x1,y1,x2,y2 = box_xyxy
   cx = int(round((x1 + x2) * 0.5))
   cy = int(round((y1 + y2) * 0.5))
   h, w = valid_mask.shape
   if cx < 0 or cy < 0 or cx >= w or cy >= h:
       return False
   return bool(valid_mask[cy, cx])
from shapely.geometry import Polygon, box as shp_box


def frac_box_inside_polys(box_xyxy, polys_xy):
   """
   polys_xy: list of polygons, each as list of [x,y] points
   Returns fraction of box area that overlaps union of polygons
   """
   B = shp_box(*box_xyxy)  # (x1,y1,x2,y2)
   if B.is_empty:
       return 0.0
   # union of valid region
   union_poly = None
   for pts in polys_xy:
       P = Polygon(pts)
       union_poly = P if union_poly is None else union_poly.union(P)
   if union_poly is None or union_poly.is_empty:
       return 0.0
   inter = B.intersection(union_poly).area
   return float(inter / max(B.area, 1e-6))


def filter_annotations_by_mask(anns, valid_mask=None, polys=None, mode='center', frac_thr=0.5):
   """anns: list of dicts with 'bbox' in XYXY (abs px), 'category_id', 'score?'"""
   kept = []
   for a in anns:
       x1,y1,x2,y2 = map(float, a['bbox'])
       if x2 <= x1 or y2 <= y1:
           continue
       keep = True
       if valid_mask is not None:
           keep = center_in_mask((x1,y1,x2,y2), valid_mask) if mode=='center' \
                  else frac_box_inside_polys((x1,y1,x2,y2), polys) >= frac_thr
       elif polys is not None:
           keep = frac_box_inside_polys((x1,y1,x2,y2), polys) >= frac_thr
       if keep:
           kept.append(a)
   return kept


def build_coco_inputs_for_eval(img_info_list, gt_per_image, det_per_image):
   """
   img_info_list: [{image_id, width, height, valid_mask_path?, valid_polys?}, ...]
   gt_per_image:  list of GT anns (per image), XYXY abs px
   det_per_image: list of DET anns (per image), XYXY abs px, with 'score'
   Returns filtered (images, annotations, detections) COCO-style lists.
   """
   coco_images, coco_anns, coco_dets = [], [], []
   ann_id = 1
   for info, gts, dets in zip(img_info_list, gt_per_image, det_per_image):
       W, H = info['width'], info['height']
       coco_images.append(dict(id=info['image_id'], width=W, height=H, file_name=info['file_name']))


       valid_mask = None
       if 'valid_mask_path' in info:
           valid_mask = load_valid_mask(info['valid_mask_path'], (W, H))
       polys = info.get('valid_polys')  # optional


       # Filter GT and DETS
       gts_f = filter_annotations_by_mask(gts, valid_mask, polys, mode='center', frac_thr=0.5)
       dets_f = filter_annotations_by_mask(dets, valid_mask, polys, mode='center', frac_thr=0.5)


       # GT to COCO
       for g in gts_f:
           # COCO expects XYWH; convert
           x1,y1,x2,y2 = g['bbox']
           coco_anns.append(dict(
               id=ann_id,
               image_id=info['image_id'],
               category_id=int(g['category_id']),
               bbox=[x1, y1, x2-x1, y2-y1],
               area=float((x2-x1)*(y2-y1)),
               iscrowd=int(g.get('iscrowd', 0))
           ))
           ann_id += 1


       # DETS to COCO
       for d in dets_f:
           x1,y1,x2,y2 = d['bbox']
           coco_dets.append(dict(
               image_id=info['image_id'],
               category_id=int(d['category_id']),
               bbox=[x1, y1, x2-x1, y2-y1],
               score=float(d['score'])
           ))
   return coco_images, coco_anns, coco_dets






class Scenes100DetrDataset(torch.utils.data.Dataset):
   def __init__(self, scenes100_path: str, video_id: str, ann_file: str,
                image_set='train', transforms=None, debug=True,
                include_background=False, background_strategy='nearest'):
       self.debug = debug
       image_folder_path = Path(scenes100_path) / 'images'
       self.scenes100_path = scenes100_path
       self.image_set = image_set
       self.ann_file = ann_file
       self.include_background = include_background
       self.background_strategy = background_strategy
       self.video_id = video_id
       # Only load TrainingFrames for train split
       if self.image_set == 'train':
           self.training_frames = TrainingFrames(video_id, image_folder_path)
           # filename lookup maps (train only)
           self.ifilelist = list(self.training_frames.ifilelist)
           self._basename_to_idx = {Path(f).name: i for i, f in enumerate(self.ifilelist)}
           self._basename_lower_to_idx = {Path(f).name.lower(): i for i, f in enumerate(self.ifilelist)}
           self._stem_to_idx = {Path(f).stem: i for i, f in enumerate(self.ifilelist)}
       else:
           self.training_frames = None
           # empty maps for non-train splits
           self.ifilelist = []
           self._basename_to_idx = {}
           self._basename_lower_to_idx = {}
           self._stem_to_idx = {}
       self.num_classes= 3
       self.class_names = ["person", "vehicle", "None"]


       self._load_coco_annotations(ann_file)


       #mapping of backgorund image
       self._build_background_map()   
       #print(self._bg_for_basename )


       # Same converter RF-DETR uses for COCO
       self.prepare = ConvertCoco()
       self._transforms = transforms
      


       # Only run this sanity check for train split
       if self.debug and self.image_set == 'train':
           # sanity: which COCO filenames aren’t in LMDB list?
           missing = []
           for img_id in self.img_ids:
               fname = self.coco.imgs[img_id]['file_name']
               if (fname not in self._basename_to_idx) and (fname.lower() not in self._basename_lower_to_idx) and (Path(fname).stem not in self._stem_to_idx):
                   missing.append(fname)
           if missing[:10]:
               print("[Scenes100DetrDataset] ⚠️  Some COCO filenames not found in TrainingFrames (showing up to 10):")
               print(len(missing))
               for m in missing[:10]:
                   print("   -", m)
               print("   (Tip: exporter basenames must match TrainingFrames.ifilelist)")
              
   @staticmethod
   def _digits_stem(name: str) -> int:
       # e.g. "00162809.jpg" -> 162809
       m = re.search(r'(\d+)', Path(name).stem)
       return int(m.group(1)) if m else -1


   def _build_background_map(self):
       self._bg_for_basename = {}
       if not self.include_background:
           return


       # choose root by split
       root = Path(self.scenes100_path)
       bg_root = root / (
           "valid_background" if self.image_set in ("val", "test") else "train_background"
       ) / self.video_id / "inpaint"


       if not bg_root.exists():
           if self.debug:
               print(f"[Scenes100] No background dir: {bg_root}")
           return


       bg_files = sorted(bg_root.glob("*.jpg"))
       if not bg_files:
           if self.debug:
               print(f"[Scenes100] No background files in: {bg_root}")
           return


       # index backgrounds by numeric stem
       bg_index = []
       bg_paths = []
       for p in bg_files:
           k = self._digits_stem(p.name)
           if k >= 0:
               bg_index.append(k)
               bg_paths.append(str(p))
       if not bg_paths:
           return


       last_bg = bg_paths[-1]


       # map each dataset image to a background
       for img_id in self.img_ids:
           info = self.coco.loadImgs(img_id)[0]
           base = Path(info["file_name"]).name
           k = self._digits_stem(base)


           if self.background_strategy == "last":
               self._bg_for_basename[base] = last_bg
               continue


           # nearest (default)
           if k < 0:
               # fallback to last if filename has no digits
               self._bg_for_basename[base] = last_bg
               continue


           pos = bisect.bisect_left(bg_index, k)
           candidates = []
           if pos < len(bg_index):
               candidates.append((abs(bg_index[pos] - k), bg_paths[pos]))
           if pos > 0:
               candidates.append((abs(bg_index[pos - 1] - k), bg_paths[pos - 1]))
           chosen = min(candidates, key=lambda t: t[0])[1] if candidates else last_bg
           self._bg_for_basename[base] = chosen


 
   def _load_coco_annotations(self, ann_file: str):
       """
       Load annotations that may be:
       • True COCO dict: {"images", "annotations", "categories"}
       • Scenes100 manual list: [
               {"file_name": "...jpg", "image_id": int, "height": H, "width": W,
               "annotations": [{"bbox": [x1,y1,x2,y2], "category_id": int, ...}, ...]
               }, ...
           ]
       - rewrites image file paths for val/test to point to .../unmasked/<file_name>
       - for train, keeps only basenames (works with TrainingFrames)
       """
       self.ann_file = ann_file  # remember the path


       # --- Load json or json.gz ---
       if ann_file.endswith(".gz"):
           with gzip.open(ann_file, "rt", encoding="utf-8") as f:
               data = json.load(f)
       else:
           with open(ann_file, "r") as f:
               data = json.load(f)


       # categories are hardcoded from self.class_names
       class_names = getattr(self, "class_names", ["person", "vehicle", "None"])
       categories = [{"id": i, "name": name, "supercategory": "none"} for i, name in enumerate(class_names)]
       valid_cat_ids = set(range(len(class_names)))
       fallback_cid = len(class_names) - 1  # map unknowns to last ("None")


       # ---  into COCO-like dict ---
       if isinstance(data, dict) and all(k in data for k in ("images", "annotations", "categories")):
           # honor provided images/annotations but replace categories with our hardcoded list
           coco_like = {
               "images": list(data.get("images", [])),
               "annotations": list(data.get("annotations", [])),
               "categories": categories,
           }


           # Ensure unique image ids (validation files may reuse ids)
           img_ids = [img.get("id") for img in coco_like["images"]]
           if len(set(img_ids)) != len(img_ids):
               id_map = {}
               new_images = []
               for new_id, img in enumerate(coco_like["images"], start=1):
                   old_id = img.get("id")
                   id_map[old_id] = new_id
                   new_images.append({**img, "id": new_id})
               for ann in coco_like["annotations"]:
                   oid = ann.get("image_id")
                   if oid in id_map:
                       ann["image_id"] = id_map[oid]
               coco_like["images"] = new_images


           # Clamp category ids into valid range
           for ann in coco_like["annotations"]:
               cid = int(ann.get("category_id", fallback_cid))
               if cid not in valid_cat_ids:
                   ann["category_id"] = fallback_cid


       else:
           # Expecting list-of-images manual format
           assert isinstance(data, list), "Expected list[...] for manual Scenes100 annotation file"


           images, annotations = [], []
           ann_id = 1
           for new_img_id, per_img in enumerate(data, start=1):
               w = int(per_img["width"])
               h = int(per_img["height"])
               # keep only basename here; we'll rewrite full path for val/test below
               fname = Path(per_img["file_name"]).name


               images.append({
                   "id": new_img_id,
                   "file_name": fname,
                   "width": w,
                   "height": h,
               })


               for obj in per_img.get("annotations", []):
                   # Incoming manual labels are XYXY; convert to XYWH for COCO
                   x1, y1, x2, y2 = map(float, obj["bbox"])
                   bw = max(0.0, x2 - x1)
                   bh = max(0.0, y2 - y1)
                   if bw <= 0.0 or bh <= 0.0:
                       continue
                   # Heuristic: drop tiny border slivers stuck to image edges (common artifact)
                   # Treat as artifact if it touches an edge AND is small vs image size
                   #touches_edge = (x1 <= 1.0) or (y1 <= 1.0) or (x2 >= float(w) - 1.0) or (y2 >= float(h) - 1.0)
                   #small_rel = (bw <= 0.03 * float(w)) or (bh <= 0.03 * float(h))
                   #if touches_edge and small_rel:
                   #    continue

                   #THIS MADE VALIDATION change, and the issue is it lead to 0.2% worse pefromance
                   # across scene 001
                   area = float(obj.get("area", bw * bh))
                   cid = int(obj.get("category_id", fallback_cid))
                   if cid not in valid_cat_ids:
                       cid = fallback_cid
                   annotations.append({
                       "id": ann_id,
                       "image_id": new_img_id,
                       "category_id": cid,
                       "bbox": [x1, y1, bw, bh],      # COCO expects XYWH
                       "area": area,
                       "iscrowd": int(obj.get("iscrowd", 0)),
                       "segmentation": [],
                   })
                   ann_id += 1


           coco_like = {"images": images, "annotations": annotations, "categories": categories}




       # --- Rewrite image paths depending on split ---
       split = getattr(self, "image_set", "train")
       if split in ("val", "test"):
           # Scenes100 val/test images live under: <ann_dir>/unmasked/<filename>
           base_dir = Path(self.ann_file).parent / "unmasked"
           for img in coco_like["images"]:
               p = Path(img.get("file_name", ""))
               if not p.is_absolute():
                   img["file_name"] = str(base_dir / p.name)
       else:
           # Train: keep only basename to match TrainingFrames.ifilelist mapping
           for img in coco_like["images"]:
               img["file_name"] = Path(img.get("file_name", "")).name


       #  COCO API
       self.coco = COCO()
       self.coco.dataset = coco_like
       self.coco.createIndex()
       self.img_ids = sorted(self.coco.getImgIds())


       # stats
       total_anns = len(self.coco.dataset.get("annotations", []))
       imgs_with_any = sum(1 for img_id in self.img_ids if len(self.coco.getAnnIds(imgIds=img_id)) > 0)
       if self.debug:
           print(f"[COCO] total annotations: {total_anns} | images with ≥1 anno: {imgs_with_any} / {len(self.coco.dataset.get('images', []))}")


   def __len__(self):
       return len(self.img_ids)


   def _resolve_frame_index(self, filename: str):
       # exact basename
       idx = self._basename_to_idx.get(filename)
       if idx is not None:
           return idx
       # case-insensitive
       idx = self._basename_lower_to_idx.get(filename.lower())
       if idx is not None:
           return idx
       # stem only
       idx = self._stem_to_idx.get(Path(filename).stem)
       if idx is not None:
           return idx
       return None


   def __getitem__(self, idx):
       coco_image_id = self.img_ids[idx]
       img_info = self.coco.loadImgs(coco_image_id)[0]
       filename = img_info['file_name']


       # --- load PIL image (FG) in split-specific way ---
       if self.image_set == 'train':
           frame_loader_index = self._resolve_frame_index(Path(filename).name)
           if frame_loader_index is None:
               raise FileNotFoundError(f"Frame {filename} not found in TrainingFrames")
           np_img, _, _, _ = self.training_frames[frame_loader_index]
           img_pil = Image.fromarray(np_img).convert("RGB")
       else:
           img_pil = Image.open(filename).convert("RGB")


       # --- scale COCO boxes from annotation size -> current image size (PIL width/height) ---
       ann_ids = self.coco.getAnnIds(imgIds=coco_image_id)
       coco_annotations = self.coco.loadAnns(ann_ids)


       coco_W, coco_H = float(img_info['width']), float(img_info['height'])
       img_W, img_H = img_pil.size
       sx = (img_W / coco_W) if coco_W > 0 else 1.0
       sy = (img_H / coco_H) if coco_H > 0 else 1.0
  
       anns_scaled = []
       for obj in coco_annotations:
           x, y, w, h = obj["bbox"]
           if w <= 0 or h <= 0:
               continue
           anns_scaled.append({
               "bbox": [x * sx, y * sy, w * sx, h * sy],
               "category_id": int(obj["category_id"]),
               "iscrowd": int(obj.get("iscrowd", 0)),
               "area": float((w * sx) * (h * sy)),
           })


       # --- raw COCO-style targets (keep a pristine copy for BG) ---
       #target
       tgt_fg_raw = {"image_id": int(coco_image_id), "annotations": anns_scaled}
       tgt_bg_raw = copy.deepcopy(tgt_fg_raw)
       # --- resolve background path (by basename) ---
       bg_tensor = None
       bg_path = None
       if self.include_background:
           key = Path(filename).name  # works for both train/val/test
           bg_path = self._bg_for_basename.get(key, None)


       # --- PREP + TRANSFORMS (FG & BG with IDENTICAL random ops) ---
       # Save RNG BEFORE any transforms so BG can replay exact same randomness
       _py = random.getstate()
       _np = np.random.get_state()
       _th = torch.get_rng_state()


       # FG: prepare -> transforms
       img_fg, tgt_fg = self.prepare(img_pil, tgt_fg_raw)
       if self._transforms is not None:
           img_fg, tgt_fg = self._transforms(img_fg, tgt_fg)


       # BG: load/resize/optionally diff -> prepare -> transforms (with RNG restored)
       if bg_path:
           bg_pil = Image.open(bg_path).convert("RGB")
           if bg_pil.size != (img_W, img_H):
               bg_pil = bg_pil.resize((img_W, img_H), Image.BILINEAR)


           if getattr(self, "fusion_input", "bg") == "diff":
               # ompute diff in uint8 space like your Detectron code
               fg_np = np.array(img_pil, dtype=np.float16)
               bg_np = np.array(bg_pil, dtype=np.float16)
               diff = ((fg_np - bg_np + 255.0) * 0.5).clip(0, 255).astype(np.uint8)
               bg_pil = Image.fromarray(diff, mode="RGB")


           # replay the same randomness for BG
           random.setstate(_py)
           np.random.set_state(_np)
           torch.set_rng_state(_th)


           bg_img_pre, _ = self.prepare(bg_pil, tgt_bg_raw)
           if self._transforms is not None:
               bg_tensor, _ = self._transforms(bg_img_pre, tgt_bg_raw)
           else:
               bg_tensor = F.to_tensor(bg_img_pre)


           # stash for your visual test
           #tgt_fg["bg_path"] = bg_path


       # --- return 6ch (FG||BG) or just FG ---
       if self.include_background and (bg_tensor is not None):
           x6 = torch.cat([img_fg, bg_tensor], dim=0)  # [6,H,W]
           return x6, tgt_fg
       else:
           return img_fg, tgt_fg


def denorm_to_uint8(img, mean=(0.485,0.456,0.406), std=(0.229,0.224,0.225)):
   """
   img: torch.Tensor CxHxW float (normalized)
   returns: torch.uint8 CxHxW in [0,255]
   """
   if not isinstance(img, torch.Tensor):
       img = torchvision.transforms.functional.pil_to_tensor(img)  # PIL->uint8
       return img
   mean = torch.tensor(mean, device=img.device).view(-1,1,1)
   std  = torch.tensor(std,  device=img.device).view(-1,1,1)
   img = (img * std + mean).clamp(0,1)
   return (img * 255).to(torch.uint8)


def boxes_norm_cxcywh_to_xyxy_pixels(b_norm, H, W):
   """
   b_norm: Nx4 tensor in normalized cx,cy,w,h (after Normalize)
   returns: Nx4 tensor xyxy in absolute pixels
   """
   if b_norm.numel() == 0:
       return b_norm
   # scale to pixels
   scale = b_norm.new_tensor([W, H, W, H])
   b = b_norm * scale
   # cxcywh -> xyxy
   cx, cy, w, h = b.unbind(-1)
   x1 = cx - w/2
   y1 = cy - h/2
   x2 = cx + w/2
   y2 = cy + h/2
   return torch.stack([x1, y1, x2, y2], dim=-1)








def build_scenes100(image_set, args, resolution):


   include_background = getattr(args, "fusion", False)
   background_strategy = "nearest" if include_background else None
   if(image_set == 'train'):
       annot = args.ann_file
   else:
       annot = args.ann_file_valid
   if(image_set =='test'):
       transforms = make_coco_transforms_square_div_64(image_set, resolution)
   else:
       transforms = make_coco_transforms('norm', resolution)
   dataset = Scenes100DetrDataset(
       scenes100_path=args.scenes100_path,
       video_id=args.video_id,
       ann_file=annot,
       transforms=transforms,
       image_set= image_set,
       include_background = include_background,
       background_strategy=background_strategy
   )
   return dataset






def denorm_to_uint8(img, mean=(0.485,0.456,0.406), std=(0.229,0.224,0.225)):
   if not isinstance(img, torch.Tensor):  # PIL -> tensor
       img = torchvision.transforms.functional.pil_to_tensor(img) 
       return img
   mean = torch.tensor(mean, device=img.device).view(-1,1,1)
   std  = torch.tensor(std,  device=img.device).view(-1,1,1)
   img = (img * std + mean).clamp(0,1)
   return (img * 255).to(torch.uint8)


if __name__ == '__main__':
   parser = argparse.ArgumentParser(description="Test Scenes100DetrDataset.")
   parser.add_argument('--scenes100_path', type=str, required=True)
   parser.add_argument('--ann_file', type=str, required=True)
   parser.add_argument('--video_id', type=str, default='003')
   parser.add_argument('--use_transforms', action='store_true')
   args = parser.parse_args()


   mean = torch.tensor([0.485, 0.456, 0.406], device='cpu').view(1,3,1,1)
   std  = torch.tensor([0.229, 0.224, 0.225], device='cpu').view(1,3,1,1)


   print("--- Running Dataset Sanity Check ---")
   transforms = make_coco_transforms('norm', 896) if args.use_transforms else None
   dataset = Scenes100DetrDataset(
       scenes100_path=getattr(args, "scenes100_path", "/path/to/scenes100"),
       video_id=getattr(args, "video_id", "003"),
       ann_file=getattr(args, "ann_file", "/path/to/scenes100/train_pseudo_label/train_003_refine_r101-fpn-3x_sanitized.json.gz"),
       transforms=transforms,
       debug=True,
       image_set=getattr(args, "image_set", "train"),
       include_background=getattr(args, "include_background", True),  # or False if you want opt-in
       background_strategy=getattr(args, "background_strategy", "nearest")
       )
   # Build a mapping from category_id -> name for nicer bbox labels
   cat_id_to_name = {int(c.get("id", -1)): c.get("name", str(c.get("id", "?"))) for c in dataset.coco.dataset.get("categories", [])}
   if not cat_id_to_name and hasattr(dataset, "class_names"):
       cat_id_to_name = {i: name for i, name in enumerate(dataset.class_names)}
   if len(dataset) == 0:
       print("Error: Dataset is empty. Check paths and files.")
   else:
       num_to_show = 3
   for i in range(num_to_show):
       print(f"\n--- Visualizing sample {i+1}/{num_to_show} ---")
       idx = random.randint(0, len(dataset) - 1)
       image_tensor, target = dataset[idx]


       # figure out channels
       if not isinstance(image_tensor, torch.Tensor):
           raise TypeError("Expected dataset to return torch.Tensor image")
       C, H, W = image_tensor.shape
       if C == 6:
           img_fg = image_tensor[:3]
           img_bg = image_tensor[3:]
       else:
           img_fg = image_tensor
           img_bg = None


       # draw GT boxes on FG
       print(img_fg.shape)
       print(img_bg.shape if img_bg is not None else None)
       vis = denorm_to_uint8(img_fg)
       boxes_xyxy = boxes_norm_cxcywh_to_xyxy_pixels(target["boxes"], H, W)
       # Include both category id and readable name on each bbox label
       labels_txt = []
       for l in target["labels"]:
           lid = int(l)
           lname = cat_id_to_name.get(lid, str(lid))
           labels_txt.append(f"{lid}:{lname}")
       vis_drawn = draw_bounding_boxes(
           vis, boxes_xyxy, colors="red", width=3, labels=labels_txt
       ).permute(1, 2, 0).cpu().numpy()


       # try showing the background (from target metadata if present)
       bg_path = target.get("bg_path", None)
       print("BG strategy:", getattr(args, "background_strategy", "nearest"))
       # fallback: if we have 6ch but no path, show BG channels from tensor
       if img_bg is not None:
           #print(img_bg)
          
           #print(m_mask)
           bg_vis = denorm_to_uint8(img_bg).permute(1, 2, 0).cpu().numpy()
           diff = img_fg - img_bg
           k = 3.0  # display scale
           dv = (diff / k).clamp(-1, 1)
           m_vis = ((dv + 1) * 0.5 * 255).to(torch.uint8).permute(1,2,0).cpu().numpy()


           fig, axs = plt.subplots(1, 3, figsize=(12, 6))


           axs[0].imshow(vis_drawn); axs[0].set_title("FG (with boxes)"); axs[0].axis("off")
           axs[1].imshow(bg_vis);    axs[1].set_title("BG (tensor)");      axs[1].axis("off")
           axs[2].imshow(m_vis);     axs[2].set_title("Object Mask (tensor)"); axs[2].axis("off")
           fig.tight_layout()
           fig.savefig(f"{idx}.png", dpi=150)
           plt.show()
           plt.close(fig)
       else:
           fig, ax = plt.subplots(1, 1, figsize=(8, 6))
           ax.imshow(vis_drawn); ax.axis("off")
           fig.tight_layout()
           fig.savefig(f"{idx}.png", dpi=150)
           plt.show()
           plt.close(fig)






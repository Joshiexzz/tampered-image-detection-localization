"""
gradcam_table_metrics.py
========================
Computes ONLY the metrics needed for the comparison table:
  - Overall F1, IoU, AUC, EER for GradCAM
  - Per-class IoU for GradCAM (copymove, enhancement, removal, splicing)
  - Best and weakest class

Treats GradCAM heatmap as a localization method by binarizing it
and comparing against ground truth masks.

Usage:
    python gradcam_table_metrics.py
"""

import os
import json
import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from torchvision.transforms import InterpolationMode
from PIL import Image
from tqdm import tqdm
from sklearn.metrics import roc_auc_score, roc_curve

from config import Config
from models import ResNet50Classifier

CLASSIFIER_WEIGHTS = os.path.join(Config.SAVE_DIR, "best_classifier.pth")
OUTPUT_DIR         = "eval_gradcam"

MEAN = torch.tensor([0.485, 0.456, 0.406] * 3).view(9, 1, 1)
STD  = torch.tensor([0.229, 0.224, 0.225] * 3).view(9, 1, 1)


# ─────────────────────────────────────────────────────────────────────────────
# GradCAM
# ─────────────────────────────────────────────────────────────────────────────
class GradCAM:
    def __init__(self, model):
        self.model       = model
        self.gradients   = None
        self.activations = None
        self._hooks      = []
        target = self.model.model.layer4[-1]

        def fwd(m, i, o): self.activations = o.detach()
        def bwd(m, gi, go): self.gradients = go[0].detach()

        self._hooks.append(target.register_forward_hook(fwd))
        self._hooks.append(target.register_full_backward_hook(bwd))

    def remove(self):
        for h in self._hooks: h.remove()

    def generate(self, x, class_idx=None):
        self.model.eval()
        x      = x.clone().requires_grad_(True)
        logits = self.model(x)
        probs  = torch.softmax(logits, dim=1)

        if class_idx is None:
            class_idx = logits.argmax(dim=1).item()

        self.model.zero_grad()
        logits[0, class_idx].backward()

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam     = F.relu((weights * self.activations).sum(dim=1, keepdim=True))
        cam     = F.interpolate(cam,
                                size=(Config.IMAGE_SIZE, Config.IMAGE_SIZE),
                                mode="bilinear", align_corners=False)
        cam     = cam.squeeze().cpu().numpy()

        if cam.max() > cam.min():
            cam = (cam - cam.min()) / (cam.max() - cam.min())
        else:
            cam = np.zeros_like(cam)

        return cam, class_idx, probs.detach().cpu().numpy()[0]


# ─────────────────────────────────────────────────────────────────────────────
# Load image → 9ch tensor
# ─────────────────────────────────────────────────────────────────────────────
def load_tensor(rgb_path, ela_path, noi_path):
    rgb   = Image.open(rgb_path).convert("RGB")
    ela   = (Image.open(ela_path).convert("RGB")
             if os.path.exists(ela_path)
             else Image.new("RGB", rgb.size, 0))
    noise = (Image.open(noi_path).convert("RGB")
             if os.path.exists(noi_path)
             else Image.new("RGB", rgb.size, 0))

    sz    = (Config.IMAGE_SIZE, Config.IMAGE_SIZE)
    rgb_t = TF.to_tensor(TF.resize(rgb,   sz, InterpolationMode.BILINEAR))
    ela_t = TF.to_tensor(TF.resize(ela,   sz, InterpolationMode.BILINEAR))
    noi_t = TF.to_tensor(TF.resize(noise, sz, InterpolationMode.BILINEAR))

    x = torch.cat([rgb_t, ela_t, noi_t], dim=0)
    return (x - MEAN) / STD


# ─────────────────────────────────────────────────────────────────────────────
# Pixel metrics from cam vs mask
# ─────────────────────────────────────────────────────────────────────────────
def pixel_metrics(cam_flat, mask_flat, threshold=0.5):
    """cam_flat and mask_flat are 1D numpy arrays in [0,1]."""
    cam_bin  = (cam_flat  >= threshold).astype(int)
    mask_bin = (mask_flat >= 0.5      ).astype(int)

    tp  = ((cam_bin==1) & (mask_bin==1)).sum()
    fp  = ((cam_bin==1) & (mask_bin==0)).sum()
    fn  = ((cam_bin==0) & (mask_bin==1)).sum()
    tn  = ((cam_bin==0) & (mask_bin==0)).sum()

    prec = tp / (tp + fp + 1e-8)
    rec  = tp / (tp + fn + 1e-8)
    f1   = 2 * prec * rec / (prec + rec + 1e-8)
    iou  = tp / (tp + fp + fn + 1e-8)

    return float(f1), float(iou)


def compute_eer(y_true, y_score):
    try:
        fpr, tpr, _ = roc_curve(y_true, y_score)
        fnr         = 1.0 - tpr
        idx         = np.argmin(np.abs(fpr - fnr))
        return float((fpr[idx] + fnr[idx]) / 2.0)
    except Exception:
        return None


# ─────────────────────────────────────────────────────────────────────────────
# Main evaluation
# ─────────────────────────────────────────────────────────────────────────────
def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device : {device}\n")

    # ── Load model ────────────────────────────────────────────────────────
    ckpt  = torch.load(CLASSIFIER_WEIGHTS, map_location=device)
    state = ckpt.get("model_state_dict", ckpt.get("state_dict", ckpt))
    model = ResNet50Classifier(pretrained=False).to(device)
    model.load_state_dict(state, strict=False)
    model.eval()
    gradcam = GradCAM(model)
    print(f"Classifier loaded: epoch={ckpt.get('epoch','?')}  "
          f"val_acc={ckpt.get('val_accuracy','?')}\n")

    # ── Collect test samples (tampered only — need GT masks) ──────────────
    all_cams   = []   # flat cam arrays
    all_masks  = []   # flat mask arrays
    class_data = {cls: {"cams": [], "masks": []}
                  for cls in Config.TAMPERED_CLASSES}

    for cls in Config.TAMPERED_CLASSES:
        idx_path = os.path.join(Config.DATASET_ROOT, "test", cls, "index.txt")
        if not os.path.exists(idx_path):
            print(f"  [SKIP] {idx_path}")
            continue

        with open(idx_path) as f:
            fnames = [l.strip() for l in f if l.strip()]

        print(f"Processing {cls} ({len(fnames)} images) ...")

        for fname in tqdm(fnames, desc=f"  {cls}", leave=False):
            base      = os.path.splitext(fname)[0]
            rgb_path  = os.path.join(Config.FEATURES_ROOT, cls, "rgb",   fname)
            ela_path  = os.path.join(Config.FEATURES_ROOT, cls, "ela",   base+".png")
            noi_path  = os.path.join(Config.FEATURES_ROOT, cls, "noise", base+".png")
            mask_path = os.path.join(Config.RAW_ROOT, cls, "masks",
                                     base + Config.MASK_SUFFIX + Config.MASK_EXT)

            if not os.path.exists(rgb_path) or not os.path.exists(mask_path):
                continue

            try:
                x   = load_tensor(rgb_path, ela_path, noi_path)
                cam, _, _ = gradcam.generate(x.unsqueeze(0).to(device))

                mask_img = np.array(
                    Image.open(mask_path).convert("L").resize(
                        (Config.IMAGE_SIZE, Config.IMAGE_SIZE), Image.NEAREST
                    )
                ).astype(np.float32) / 255.0

                cam_flat  = cam.flatten()
                mask_flat = mask_img.flatten()

                all_cams.append(cam_flat)
                all_masks.append(mask_flat)
                class_data[cls]["cams"].append(cam_flat)
                class_data[cls]["masks"].append(mask_flat)

            except Exception as e:
                continue

    gradcam.remove()

    # ── Overall metrics ───────────────────────────────────────────────────
    print("\nComputing overall metrics ...")
    all_cam_arr  = np.concatenate(all_cams)
    all_mask_arr = np.concatenate(all_masks)

    overall_f1, overall_iou = pixel_metrics(all_cam_arr, all_mask_arr)

    try:
        mask_bin    = (all_mask_arr >= 0.5).astype(int)
        overall_auc = roc_auc_score(mask_bin, all_cam_arr)
    except Exception:
        overall_auc = None

    overall_eer = compute_eer(
        (all_mask_arr >= 0.5).astype(int), all_cam_arr
    )

    # ── Per-class IoU ─────────────────────────────────────────────────────
    print("Computing per-class metrics ...")
    per_class = {}
    for cls in Config.TAMPERED_CLASSES:
        if not class_data[cls]["cams"]:
            per_class[cls] = {"f1": None, "iou": None}
            continue

        cc = np.concatenate(class_data[cls]["cams"])
        cm = np.concatenate(class_data[cls]["masks"])
        f1, iou = pixel_metrics(cc, cm)
        per_class[cls] = {"f1": round(f1, 4), "iou": round(iou, 4)}

    # ── Best and worst class ──────────────────────────────────────────────
    valid_iou = {c: per_class[c]["iou"] for c in Config.TAMPERED_CLASSES
                 if per_class[c]["iou"] is not None}
    best_cls    = max(valid_iou, key=valid_iou.get) if valid_iou else "N/A"
    weakest_cls = min(valid_iou, key=valid_iou.get) if valid_iou else "N/A"

    # ── Print results ─────────────────────────────────────────────────────
    print("\n" + "="*58)
    print("  GRADCAM LOCALIZATION METRICS (for comparison table)")
    print("="*58)
    print(f"\n  Overall Metrics (pixel-level):")
    print(f"    F1   : {overall_f1:.4f}")
    print(f"    IoU  : {overall_iou:.4f}")
    print(f"    AUC  : {overall_auc:.4f}" if overall_auc else "    AUC  : N/A")
    print(f"    EER  : {overall_eer:.4f}" if overall_eer else "    EER  : N/A")
    print(f"\n  Per-Class IoU:")
    for cls in Config.TAMPERED_CLASSES:
        m = per_class[cls]
        print(f"    {cls:20s}  F1={m['f1']}  IoU={m['iou']}")
    print(f"\n  Best class    : {best_cls}  (IoU={valid_iou.get(best_cls, 'N/A'):.4f})")
    print(f"  Weakest class : {weakest_cls}  (IoU={valid_iou.get(weakest_cls, 'N/A'):.4f})")
    print("="*58)

    # ── Save results ──────────────────────────────────────────────────────
    results = {
        "method": "GradCAM (ResNet50)",
        "note": ("GradCAM binarized at threshold=0.5 and compared "
                 "against ground truth masks pixel-by-pixel"),
        "overall": {
            "f1":  round(float(overall_f1),  4),
            "iou": round(float(overall_iou), 4),
            "auc": round(float(overall_auc), 4) if overall_auc else None,
            "eer": round(float(overall_eer), 4) if overall_eer else None,
        },
        "per_class": per_class,
        "best_class":    best_cls,
        "weakest_class": weakest_cls,
    }

    json_path = os.path.join(OUTPUT_DIR, "gradcam_table_metrics.json")
    with open(json_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n  Results saved → {json_path}")

    # ── Print ready-to-use LaTeX values ───────────────────────────────────
    print("\n── Ready for LaTeX table ─────────────────────────────────────")
    print(f"  Overall F1  : {overall_f1:.4f}")
    print(f"  Overall IoU : {overall_iou:.4f}")
    print(f"  Overall AUC : {overall_auc:.4f}" if overall_auc else "  Overall AUC : N/A")
    print(f"  Overall EER : {overall_eer:.4f}" if overall_eer else "  Overall EER : N/A")
    for cls in Config.TAMPERED_CLASSES:
        m = per_class[cls]
        print(f"  {cls:20s} IoU : {m['iou']}")
    print(f"  Best class    : {best_cls}")
    print(f"  Weakest class : {weakest_cls}")


if __name__ == "__main__":
    main()

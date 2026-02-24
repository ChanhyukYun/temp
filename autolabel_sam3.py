import os
import inspect
from pathlib import Path

import numpy as np
import torch
from PIL import Image
import cv2
from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor


# Configurations
IMAGES_DIR = Path('../frames/falling')
OUT_LABELS_DIR = Path('../frames/labeled')
OUT_LABELS_DIR.mkdir(parents=True, exist_ok=True)

CKPT_PATH = os.path.dirname(os.path.abspath(__file__)) + "/checkpoints/sam3.pt"
CFG_PATH = os.path.dirname(os.path.abspath(__file__)) + "/checkpoints/config.json"

BATCH = 8
GPU = 0

CONF = {
    "person": 0.65,
    "vehicle": 0.60,
    "motorbike": 0.60,
    "face": 0.55,
    "license plate": 0.55,
}

CLASS_ID = {
    "person": 0,
    "vehicle": 1,
    "motorbike": 2,
    "license plate": 3,
    "face": 4,
}

NMS_IOU = {
    "person": 0.60,
    "vehicle": 0.60,
    "motorbike": 0.60,
}

PROMPTS_VEHICLE = ["car", "truck", "bus"]
PROMPTS_MOTORBIKE = ["bike", "motorbike"]
PROMPT_PERSON = "person"
PROMPT_FACE = "face"
PROMPT_LP = "license plate"
PROMPT_QWEN = "Identify the object in given bounding box. Select one between 'person, vehicle, motorbike, face, license plate, and etc'."

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

####################################################################################################
####################################################################################################


def clip_box(box, W, H):
    x1, y1, x2, y2 = box
    x1 = max(0.0, min(float(W - 1), float(x1)))
    y1 = max(0.0, min(float(H - 1), float(y1)))
    x2 = max(0.0, min(float(W - 1), float(x2)))
    y2 = max(0.0, min(float(H - 1), float(y2)))
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    return (x1, y1, x2, y2)

def box_area(b):
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])

def drop_if_touch_border(box, W, H, eps=2.0):
    x1, y1, x2, y2 = box
    return (x1 <= eps) or (y1 <= eps) or (x2 >= (W - eps)) or (y2 >= (H - eps))

def iou(a, b):
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    iw = max(0.0, x2 - x1)
    ih = max(0.0, y2 - y1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    ua = box_area(a) + box_area(b) - inter
    return float(inter / ua) if ua > 0 else 0.0

def nms(boxes, scores, thr):
    if len(boxes) == 0:
        return []
    idxs = np.argsort(np.asarray(scores, dtype=np.float32))[::-1].tolist()
    keep = []
    while idxs:
        i = idxs.pop(0)
        keep.append(i)
        bi = boxes[i]
        rem = []
        for j in idxs:
            if iou(bi, boxes[j]) < thr:
                rem.append(j)
        idxs = rem
    return keep

def _to_np_boxes_scores(out):
    boxes = out.get("boxes", None)
    scores = out.get("scores", None)
    if boxes is None or scores is None:
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32)
    if isinstance(boxes, torch.Tensor):
        boxes = boxes.detach().float().cpu().numpy()
    else:
        boxes = np.asarray(boxes, dtype=np.float32)
    if isinstance(scores, torch.Tensor):
        scores = scores.detach().float().cpu().numpy()
    else:
        scores = np.asarray(scores, dtype=np.float32)
    if boxes.ndim == 1:
        boxes = boxes.reshape(1, 4)
    if scores.ndim == 0:
        scores = scores.reshape(1,)
    return boxes.astype(np.float32), scores.astype(np.float32)

def run_prompt_batch(processor, state, prompt, bsz):
    with torch.no_grad():
        out = processor.set_text_prompt(state=state, prompt=prompt)
    boxes, scores = _to_np_boxes_scores(out)
    if boxes.ndim == 2:
        boxes = boxes.reshape(1, -1, 4)
    if scores.ndim == 1:
        scores = scores.reshape(1, -1)
    if boxes.shape[0] != bsz:
        if boxes.shape[0] == 1 and bsz > 1:
            boxes = np.repeat(boxes, bsz, axis=0)
        else:
            boxes = boxes[:bsz]
    if scores.shape[0] != bsz:
        if scores.shape[0] == 1 and bsz > 1:
            scores = np.repeat(scores, bsz, axis=0)
        else:
            scores = scores[:bsz]
    return boxes, scores

def collect_class_dets_batch(processor, state, prompts, cls_name, conf_th, WHs, border_drop=True):
    bsz = len(WHs)
    out_boxes = [[] for _ in range(bsz)]
    out_scores = [[] for _ in range(bsz)]
    for p in prompts:
        boxes_b, scores_b = run_prompt_batch(processor, state, p, bsz)
        for bi in range(bsz):
            W, H = WHs[bi]
            s = scores_b[bi]
            b = boxes_b[bi]
            m = s >= float(conf_th)
            if m.any():
                bb = b[m]
                ss = s[m]
                for box_arr, sc in zip(bb, ss):
                    box = clip_box(tuple(map(float, box_arr)), W, H)
                    if box_area(box) <= 1.0:
                        continue
                    if border_drop and drop_if_touch_border(box, W, H):
                        continue
                    out_boxes[bi].append(box)
                    out_scores[bi].append(float(sc))
    if cls_name in NMS_IOU:
        thr = float(NMS_IOU[cls_name])
        for bi in range(bsz):
            keep = nms(out_boxes[bi], out_scores[bi], thr)
            out_boxes[bi] = [out_boxes[bi][i] for i in keep]
            out_scores[bi] = [out_scores[bi][i] for i in keep]
    return out_boxes, out_scores

def best_in_crop(processor, crop_img, prompt, conf_th):
    state_c = processor.set_image(crop_img)
    with torch.no_grad():
        out = processor.set_text_prompt(state=state_c, prompt=prompt)
    b, s = _to_np_boxes_scores(out)
    m = s >= float(conf_th)
    if not m.any():
        return None, None
    b = b[m]
    s = s[m]
    boxes = [tuple(map(float, bb)) for bb in b]
    scores = [float(ss) for ss in s]
    areas = np.asarray([box_area((bx[0], bx[1], bx[2], bx[3])) for bx in boxes], dtype=np.float32)
    metric = np.asarray(scores, dtype=np.float32) * areas
    k = int(metric.argmax())
    return boxes[k], scores[k]

def xyxy_to_yolo(box, W, H):
    x1, y1, x2, y2 = box
    bw = (x2 - x1) / float(W)
    bh = (y2 - y1) / float(H)
    xc = (x1 + x2) / 2.0 / float(W)
    yc = (y1 + y2) / 2.0 / float(H)
    xc = min(max(xc, 0.0), 1.0)
    yc = min(max(yc, 0.0), 1.0)
    bw = min(max(bw, 0.0), 1.0)
    bh = min(max(bh, 0.0), 1.0)
    return xc, yc, bw, bh

def video_to_images(video_path: str, target_dir: str, secs: int):
    if not os.path.isfile(video_path):
        print("Could not find : ", video_path)
    
    video = cv2.VideoCapture(video_path)
    if not video.isOpened():
        print('Could not open : ', video_path)
        exit(0)
    
    # length = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
    # width = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
    # height = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = video.get(cv2.CAP_PROP_FPS)

    count = 0
    while(video.isOpened()):
        _, img = video.read()
        if(int(video.get(1)) % (fps * secs) == 0):
            cv2.imwrite(target_dir + f'/frame-{count}.jpg', img)
    video.release()

def autolabel_sam3():
    # Device setting
    if torch.cuda.is_available():
        torch.cuda.set_device(GPU)
        device = torch.device(f"cuda:{GPU}")
        torch.backends.cudnn.benchmark = True
    else:
        device = torch.device("cpu")

    sig = inspect.signature(build_sam3_image_model)
    kw = {}
    for k in sig.parameters:
        lk = k.lower()
        if "cfg" in lk or "config" in lk:
            kw[k] = CFG_PATH
        if ("ckpt" in lk or "checkpoint" in lk or "weight" in lk or "model" in lk) and lk not in {
            "model_size", "model_type", "model_name"
        }:
            kw[k] = CKPT_PATH

    model = build_sam3_image_model(**kw).to(device).eval()
    processor = Sam3Processor(model)

    all_imgs = [p for p in IMAGES_DIR.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXTS]
    all_imgs.sort()

    total = len(all_imgs)
    done = 0

    for i in range(0, total, BATCH):
        batch_paths = all_imgs[i:i + BATCH]
        pil_imgs = [Image.open(p).convert("RGB") for p in batch_paths]
        WHs = [im.size for im in pil_imgs]
        bsz = len(pil_imgs)

        try:
            state = processor.set_image(pil_imgs)
            batched_ok = True
        except Exception:
            batched_ok = False

        if batched_ok:
            person_boxes_b, person_scores_b = collect_class_dets_batch(
                processor, state, [PROMPT_PERSON], "person", CONF["person"], WHs, border_drop=True
            )
            vehicle_boxes_b, vehicle_scores_b = collect_class_dets_batch(
                processor, state, PROMPTS_VEHICLE, "vehicle", CONF["vehicle"], WHs, border_drop=True
            )
            motor_boxes_b, motor_scores_b = collect_class_dets_batch(
                processor, state, PROMPTS_MOTORBIKE, "motorbike", CONF["motorbike"], WHs, border_drop=True
            )
        else:
            person_boxes_b, person_scores_b = [], []
            vehicle_boxes_b, vehicle_scores_b = [], []
            motor_boxes_b, motor_scores_b = [], []
            for im in pil_imgs:
                W, H = im.size
                st = processor.set_image(im)
                pb, ps = collect_class_dets_batch(processor, st, [PROMPT_PERSON], "person", CONF["person"], [(W, H)], True)
                vb, vs = collect_class_dets_batch(processor, st, PROMPTS_VEHICLE, "vehicle", CONF["vehicle"], [(W, H)], True)
                mb, ms = collect_class_dets_batch(processor, st, PROMPTS_MOTORBIKE, "motorbike", CONF["motorbike"], [(W, H)], True)
                person_boxes_b.append(pb[0]); person_scores_b.append(ps[0])
                vehicle_boxes_b.append(vb[0]); vehicle_scores_b.append(vs[0])
                motor_boxes_b.append(mb[0]); motor_scores_b.append(ms[0])

        for bi, (img_path, img) in enumerate(zip(batch_paths, pil_imgs)):
            W, H = img.size
            person_boxes = person_boxes_b[bi]
            person_scores = person_scores_b[bi]
            vehicle_boxes = vehicle_boxes_b[bi]
            vehicle_scores = vehicle_scores_b[bi]
            motor_boxes = motor_boxes_b[bi]
            motor_scores = motor_scores_b[bi]

            face_boxes = []
            for pb, ps in zip(person_boxes, person_scores):
                px1, py1, px2, py2 = pb
                cx1, cy1, cx2, cy2 = int(px1), int(py1), int(px2), int(py2)
                if (cx2 - cx1) < 2 or (cy2 - cy1) < 2:
                    continue
                crop = img.crop((cx1, cy1, cx2, cy2))
                best_b, best_s = best_in_crop(processor, crop, PROMPT_FACE, CONF["face"])
                if best_b is None:
                    continue
                bx1, by1, bx2, by2 = best_b
                gb = clip_box((bx1 + px1, by1 + py1, bx2 + px1, by2 + py1), W, H)
                if box_area(gb) <= 1.0:
                    continue
                if drop_if_touch_border(gb, W, H):
                    continue
                face_boxes.append(gb)

            lp_boxes = []
            for vb, vs in zip(vehicle_boxes, vehicle_scores):
                vx1, vy1, vx2, vy2 = vb
                cx1, cy1, cx2, cy2 = int(vx1), int(vy1), int(vx2), int(vy2)
                if (cx2 - cx1) < 2 or (cy2 - cy1) < 2:
                    continue
                crop = img.crop((cx1, cy1, cx2, cy2))
                best_b, best_s = best_in_crop(processor, crop, PROMPT_LP, CONF["license plate"])
                if best_b is None:
                    continue
                bx1, by1, bx2, by2 = best_b
                gb = clip_box((bx1 + vx1, by1 + vy1, bx2 + vx1, by2 + vy1), W, H)
                if box_area(gb) <= 1.0:
                    continue
                if drop_if_touch_border(gb, W, H):
                    continue
                lp_boxes.append(gb)

            lines = []

            for b in person_boxes:
                xc, yc, bw, bh = xyxy_to_yolo(b, W, H)
                if bw > 0 and bh > 0:
                    lines.append(f"{CLASS_ID['person']} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")

            for b in vehicle_boxes:
                xc, yc, bw, bh = xyxy_to_yolo(b, W, H)
                if bw > 0 and bh > 0:
                    lines.append(f"{CLASS_ID['vehicle']} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")

            for b in motor_boxes:
                xc, yc, bw, bh = xyxy_to_yolo(b, W, H)
                if bw > 0 and bh > 0:
                    lines.append(f"{CLASS_ID['motorbike']} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")

            for b in lp_boxes:
                xc, yc, bw, bh = xyxy_to_yolo(b, W, H)
                if bw > 0 and bh > 0:
                    lines.append(f"{CLASS_ID['license plate']} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")

            for b in face_boxes:
                xc, yc, bw, bh = xyxy_to_yolo(b, W, H)
                if bw > 0 and bh > 0:
                    lines.append(f"{CLASS_ID['face']} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")

            rel = img_path.relative_to(IMAGES_DIR)
            out_txt = (OUT_LABELS_DIR / rel).with_suffix(".txt")
            out_txt.parent.mkdir(parents=True, exist_ok=True)
            out_txt.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

            done += 1
            rem = total - done
            pct = (done / total) * 100 if total else 100.0
            print(f"\rGPU {GPU if torch.cuda.is_available() else 'cpu'} | {done}/{total} ({pct:.1f}%) | remaining {rem}", end="", flush=True)

        for im in pil_imgs:
            try:
                im.close()
            except Exception:
                pass

    print(f"\n{OUT_LABELS_DIR}")

if __name__ == '__main__':
    autolabel_sam3()
"""Real Object Detector Wrappers for CPU/ONNX and MOT Challenge Detections.

Supports:
  1. ONNXYOLOXDetector: Runs pretrained YOLOX-Nano / YOLOX-Tiny ONNX weights via
     onnxruntime (matching ByteTrack's native YOLOX detector family!).
  2. OpenCVHOGPersonDetector: Zero-dependency CPU fallback for pedestrian video.
  3. MOTDetectionReader: Reads precomputed det.txt files for MOT17/MOT20/DanceTrack.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None

try:
    import onnxruntime as ort
except ImportError:  # pragma: no cover
    ort = None


COCO_CLASSES: Tuple[str, ...] = (
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light",
    "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle",
    "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant", "bed",
    "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave", "oven",
    "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush",
)


def _nms_xyxy(
    boxes: np.ndarray,
    scores: np.ndarray,
    iou_thresh: float,
    class_ids: Optional[np.ndarray] = None,
    contain_thresh: float = 0.85,
    contain_score_ratio: float = 0.65,
    contain_max_score: float = 0.55,
) -> List[int]:
    """Class-aware NMS with nested sub-part containment suppression."""
    if len(boxes) == 0:
        return []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]
    keep: List[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        union = np.maximum(areas[i] + areas[rest] - inter, 1e-6)
        iou = inter / union

        if class_ids is not None:
            same_cls = class_ids[rest] == class_ids[i]
        else:
            same_cls = np.ones(len(rest), dtype=bool)

        iou_suppress = same_cls & (iou > iou_thresh)
        if contain_thresh > 0.0:
            io_self = inter / np.maximum(areas[rest], 1e-6)
            contain_suppress = (
                same_cls
                & (io_self >= contain_thresh)
                & (areas[rest] < 0.75 * areas[i])
                & (scores[rest] < contain_score_ratio * scores[i])
                & (scores[rest] < contain_max_score)
            )
            suppress = iou_suppress | contain_suppress
        else:
            suppress = iou_suppress

        inds = np.where(~suppress)[0]
        order = rest[inds]
    return keep


def _suppress_closeup_person_limbs(
    boxes: np.ndarray,
    scores: np.ndarray,
    class_ids: np.ndarray,
    frame_h: int,
    frame_w: int,
    close_up_limb_suppression: bool = True,
    max_persons: int = 0,
) -> List[int]:
    """Suppress close-up attached arm/hand person fragments while preserving non-person classes.

    - Non-person detections (class_id != 0, e.g., teddy bear, cell phone) are always kept.
    - When max_persons > 0 (e.g., Single Person Lock = 1), keeps only the top max_persons
      person detections ranked by dominance (score * sqrt(area)).
    - When close_up_limb_suppression=True, suppresses smaller/lower-dominance person boxes
      anatomically attached to a large close-up foreground subject (area >= 14% of frame):
        (A) Partial/heavy overlap limb (io_self >= 0.35, area < 92% of body)
        (B) Side-attached arm touching bottom edge below head level (x_gap <= 10% frame_w)
        (C) Wide/square close-up hand blob touching/overlapping torso (w/h >= 0.72)
    """
    n = len(boxes)
    if n == 0:
        return []

    non_person_idx = [i for i in range(n) if int(class_ids[i]) != 0]
    person_idx = [i for i in range(n) if int(class_ids[i]) == 0]
    if len(person_idx) <= 1:
        return list(range(n))

    ws = np.maximum(0.0, boxes[:, 2] - boxes[:, 0])
    hs = np.maximum(0.0, boxes[:, 3] - boxes[:, 1])
    areas = np.maximum(ws * hs, 1.0)
    frame_area = float(max(frame_w * frame_h, 1))

    # Rank person boxes by dominance so the full head+torso subject precedes arms/hands
    person_sorted = sorted(
        person_idx,
        key=lambda i: float(scores[i]) * float(np.sqrt(areas[i])),
        reverse=True,
    )

    if max_persons > 0:
        kept_persons = person_sorted[:max_persons]
        return sorted(non_person_idx + kept_persons)

    if not close_up_limb_suppression:
        return list(range(n))

    kept_persons: List[int] = []
    for cand in person_sorted:
        cb = boxes[cand]
        ca = areas[cand]
        cs = float(scores[cand])
        cw, ch = float(ws[cand]), float(hs[cand])
        suppressed = False

        for dom in kept_persons:
            da = areas[dom]
            # Only apply close-up limb suppression relative to a close-up foreground subject
            if da < 0.14 * frame_area:
                continue
            db = boxes[dom]
            ds = float(scores[dom])
            dh = float(hs[dom])

            xx1 = max(float(cb[0]), float(db[0]))
            yy1 = max(float(cb[1]), float(db[1]))
            xx2 = min(float(cb[2]), float(db[2]))
            yy2 = min(float(cb[3]), float(db[3]))
            inter = max(0.0, xx2 - xx1) * max(0.0, yy2 - yy1)
            io_self = inter / ca

            # Horizontal gap between boxes (0 if overlapping horizontally)
            x_gap = max(0.0, max(float(cb[0]) - float(db[2]), float(db[0]) - float(cb[2])))
            y_overlap = max(0.0, yy2 - yy1)

            # (A) Partial or heavy overlap limb (front-of-torso or half-protruding arm)
            cond_a = (io_self >= 0.35) and (ca < 0.92 * da) and (cs <= ds + 0.05)

            # (B) Side-attached arm touching bottom edge below dominant head level
            cond_b = (
                (x_gap <= 0.10 * frame_w)
                and (y_overlap > 0.0)
                and (float(cb[3]) >= 0.82 * frame_h)
                and (float(cb[1]) >= float(db[1]) + 0.05 * dh)
                and (ca < 0.88 * da)
                and (cs < 0.90)
            )

            # (C) Wide/square close-up hand blob touching or overlapping torso
            aspect_wh = cw / max(ch, 1.0)
            cond_c = (
                (aspect_wh >= 0.72)
                and (io_self >= 0.18 or (x_gap <= 0.06 * frame_w and y_overlap > 0.0))
                and (ca < 0.80 * da)
            )

            if cond_a or cond_b or cond_c:
                suppressed = True
                break

        if not suppressed:
            kept_persons.append(cand)

    return sorted(non_person_idx + kept_persons)


class ONNXYOLOXDetector:
    """YOLOX ONNX detector using onnxruntime (ByteTrack's native detector family).

    Compatible with official Megvii/FoundationVision YOLOX ONNX exports
    (e.g., yolox_nano.onnx with 416x416 input or yolox_s.onnx with 640x640 input).
    """

    def __init__(
        self,
        model_path: str | Path,
        input_size: Tuple[int, int] = (416, 416),
        score_thresh: float = 0.10,
        nms_thresh: float = 0.45,
        target_classes: Optional[Tuple[int, ...]] = (0,),  # COCO class 0 = person
        p6: bool = False,
        contain_thresh: float = 0.85,
        contain_score_ratio: float = 0.65,
        contain_max_score: float = 0.55,
        close_up_limb_suppression: bool = False,
        max_persons: int = 0,
    ) -> None:
        if ort is None or cv2 is None:
            raise RuntimeError("onnxruntime and opencv-python are required for ONNXYOLOXDetector")
        self.model_path = Path(model_path)
        self.input_size = input_size
        self.score_thresh = float(score_thresh)
        self.nms_thresh = float(nms_thresh)
        self.target_classes = target_classes
        self.p6 = p6
        self.contain_thresh = float(contain_thresh)
        self.contain_score_ratio = float(contain_score_ratio)
        self.contain_max_score = float(contain_max_score)
        self.close_up_limb_suppression = bool(close_up_limb_suppression)
        self.max_persons = int(max_persons)

        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        so.enable_cpu_mem_arena = True
        so.enable_mem_pattern = True

        self.session = ort.InferenceSession(
            str(self.model_path), sess_options=so, providers=["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name
        in_shape = self.session.get_inputs()[0].shape
        if isinstance(in_shape[2], int) and isinstance(in_shape[3], int):
            self.input_size = (int(in_shape[2]), int(in_shape[3]))

        # Auto-detect YOLOv8 / YOLO11 ([1, 4+C, N]) vs YOLOX ([1, N, 5+C]) ONNX format
        out_shape = self.session.get_outputs()[0].shape
        self.is_yolov8_format = (
            len(out_shape) == 3
            and isinstance(out_shape[1], int)
            and isinstance(out_shape[2], int)
            and out_shape[1] < out_shape[2]
        )
        self._grids, self._expanded_strides = self._build_grids(self.input_size)
        ih, iw = self.input_size
        self._padded = np.full((ih, iw, 3), 114, dtype=np.uint8)
        self._last_resized_hw: Tuple[int, int] = (0, 0)

    def _build_grids(self, img_size: Tuple[int, int]) -> Tuple[np.ndarray, np.ndarray]:
        strides = [8, 16, 32, 64] if self.p6 else [8, 16, 32]
        hsizes = [img_size[0] // s for s in strides]
        wsizes = [img_size[1] // s for s in strides]
        grids = []
        expanded_strides = []
        for hsize, wsize, stride in zip(hsizes, wsizes, strides):
            xv, yv = np.meshgrid(np.arange(wsize), np.arange(hsize))
            grid = np.stack((xv, yv), axis=2).reshape(1, -1, 2)
            grids.append(grid)
            expanded_strides.append(np.full((*grid.shape[:2], 1), stride, dtype=np.float32))
        return (
            np.concatenate(grids, axis=1).astype(np.float32),
            np.concatenate(expanded_strides, axis=1).astype(np.float32),
        )

    def _preprocess(self, img: np.ndarray) -> Tuple[np.ndarray, float]:
        ih, iw = self.input_size
        r = min(ih / img.shape[0], iw / img.shape[1])
        nh = int(img.shape[0] * r)
        nw = int(img.shape[1] * r)
        if (nh, nw) != self._last_resized_hw:
            self._padded.fill(114)
            self._last_resized_hw = (nh, nw)
        self._padded[:nh, :nw] = cv2.resize(
            img, (nw, nh), interpolation=cv2.INTER_LINEAR
        )
        if self.is_yolov8_format:
            blob = cv2.dnn.blobFromImage(
                self._padded, scalefactor=1.0 / 255.0, size=(iw, ih), swapRB=True, crop=False
            )
        else:
            blob = cv2.dnn.blobFromImage(
                self._padded, scalefactor=1.0, size=(iw, ih), swapRB=False, crop=False
            )
        return blob, float(r)

    def detect(self, frame: np.ndarray, return_classes: bool = False) -> np.ndarray:
        """Run YOLOX or YOLOv8/YOLO11 ONNX inference.

        Returns (N, 5) [x1,y1,x2,y2,score] or (N, 6) with class_id.
        """
        empty_cols = 6 if return_classes else 5
        blob, ratio = self._preprocess(frame)
        raw = self.session.run(None, {self.input_name: blob})[0][0]

        if self.is_yolov8_format:
            # Output shape (4 + num_classes, num_anchors) -> transpose to (num_anchors, 4 + C)
            preds = raw.T
            num_cls = preds.shape[1] - 4
            if num_cls <= 0:
                return np.empty((0, empty_cols), dtype=np.float64)
            if self.target_classes is not None:
                target_arr = np.asarray(self.target_classes, dtype=int)
                target_arr = target_arr[(target_arr >= 0) & (target_arr < num_cls)]
                if target_arr.size == 0:
                    return np.empty((0, empty_cols), dtype=np.float64)
                cls_mat = preds[:, 4 + target_arr]
                local_cls = cls_mat.argmax(axis=1)
                scores = cls_mat[np.arange(len(preds)), local_cls]
                all_cls_ids = target_arr[local_cls]
            else:
                cls_mat = preds[:, 4:]
                all_cls_ids = cls_mat.argmax(axis=1)
                scores = cls_mat[np.arange(len(preds)), all_cls_ids]

            keep_mask = scores >= self.score_thresh
            if not np.any(keep_mask):
                return np.empty((0, empty_cols), dtype=np.float64)

            s = scores[keep_mask]
            cls_ids = all_cls_ids[keep_mask]
            cxcy = preds[keep_mask, :2]
            wh = preds[keep_mask, 2:4]
        else:
            # Early objectness pruning avoids decoding & exp() on ~98% background anchors
            prelim = np.where(raw[:, 4] >= self.score_thresh)[0]
            if prelim.size == 0:
                return np.empty((0, empty_cols), dtype=np.float64)

            sub_raw = raw[prelim]
            num_cls = sub_raw.shape[1] - 5
            if num_cls <= 0:
                return np.empty((0, empty_cols), dtype=np.float64)
            obj_conf = sub_raw[:, 4:5]
            if self.target_classes is not None:
                target_arr = np.asarray(self.target_classes, dtype=int)
                target_arr = target_arr[(target_arr >= 0) & (target_arr < num_cls)]
                if target_arr.size == 0:
                    return np.empty((0, empty_cols), dtype=np.float64)
                cls_probs = sub_raw[:, 5 + target_arr]
                cls_matrix = obj_conf * cls_probs
                local_cls = cls_matrix.argmax(axis=1)
                scores = cls_matrix[np.arange(len(sub_raw)), local_cls]
                all_cls_ids = target_arr[local_cls]
            else:
                cls_matrix = obj_conf * sub_raw[:, 5:]
                all_cls_ids = cls_matrix.argmax(axis=1)
                scores = cls_matrix[np.arange(len(sub_raw)), all_cls_ids]

            keep_mask = scores >= self.score_thresh
            if not np.any(keep_mask):
                return np.empty((0, empty_cols), dtype=np.float64)

            idx = prelim[keep_mask]
            s = scores[keep_mask]
            cls_ids = all_cls_ids[keep_mask]
            sub_boxes = raw[idx, :4]
            grids = self._grids[0, idx]
            strides = self._expanded_strides[0, idx]

            cxcy = (sub_boxes[:, :2] + grids) * strides
            wh = np.exp(sub_boxes[:, 2:4]) * strides

        xyxy = np.empty((len(s), 4), dtype=np.float32)
        half_w = wh[:, 0] * 0.5
        half_h = wh[:, 1] * 0.5
        inv_r = 1.0 / ratio
        xyxy[:, 0] = (cxcy[:, 0] - half_w) * inv_r
        xyxy[:, 1] = (cxcy[:, 1] - half_h) * inv_r
        xyxy[:, 2] = (cxcy[:, 0] + half_w) * inv_r
        xyxy[:, 3] = (cxcy[:, 1] + half_h) * inv_r

        h, w = frame.shape[:2]
        xyxy[:, [0, 2]] = np.clip(xyxy[:, [0, 2]], 0, w - 1)
        xyxy[:, [1, 3]] = np.clip(xyxy[:, [1, 3]], 0, h - 1)

        keep = _nms_xyxy(
            xyxy,
            s,
            self.nms_thresh,
            class_ids=cls_ids,
            contain_thresh=self.contain_thresh,
            contain_score_ratio=self.contain_score_ratio,
            contain_max_score=self.contain_max_score,
        )
        if not keep:
            return np.empty((0, empty_cols), dtype=np.float64)

        if self.close_up_limb_suppression or self.max_persons > 0:
            sub_keep = _suppress_closeup_person_limbs(
                xyxy[keep],
                s[keep],
                cls_ids[keep],
                frame_h=h,
                frame_w=w,
                close_up_limb_suppression=self.close_up_limb_suppression,
                max_persons=self.max_persons,
            )
            keep = [keep[k] for k in sub_keep]
            if not keep:
                return np.empty((0, empty_cols), dtype=np.float64)

        if return_classes:
            return np.column_stack([xyxy[keep], s[keep], cls_ids[keep]]).astype(np.float64)
        return np.column_stack([xyxy[keep], s[keep]]).astype(np.float64)


class OpenCVHOGPersonDetector:
    """Zero-dependency OpenCV HOG+SVM pedestrian detector fallback."""

    def __init__(self, score_thresh: float = 0.10, nms_thresh: float = 0.45) -> None:
        if cv2 is None:
            raise RuntimeError("opencv-python is required")
        self.hog = cv2.HOGDescriptor()
        self.hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
        self.score_thresh = float(score_thresh)
        self.nms_thresh = float(nms_thresh)

    def detect(self, frame: np.ndarray, return_classes: bool = False) -> np.ndarray:
        empty_cols = 6 if return_classes else 5
        rects, weights = self.hog.detectMultiScale(
            frame, winStride=(6, 6), padding=(8, 8), scale=1.05
        )
        if len(rects) == 0:
            return np.empty((0, empty_cols), dtype=np.float64)
        boxes = np.array(
            [[x, y, x + w, y + h] for (x, y, w, h) in rects], dtype=np.float64
        )
        # Convert SVM margin weights smoothly to [0, 1] probability via sigmoid
        w_arr = np.asarray(weights, dtype=np.float64).ravel()
        scores = 1.0 / (1.0 + np.exp(-1.5 * (w_arr - 0.3)))
        mask = scores >= self.score_thresh
        boxes, scores = boxes[mask], scores[mask]
        keep = _nms_xyxy(boxes, scores, self.nms_thresh)
        if not keep:
            return np.empty((0, empty_cols), dtype=np.float64)
        if return_classes:
            zeros = np.zeros(len(keep), dtype=np.float64)
            return np.column_stack([boxes[keep], scores[keep], zeros]).astype(np.float64)
        return np.column_stack([boxes[keep], scores[keep]]).astype(np.float64)

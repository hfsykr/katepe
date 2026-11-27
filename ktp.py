import json
import re
from pathlib import Path
from typing import Any
import tempfile

import cv2
import numpy as np
from deepface import DeepFace
from paddleocr import PaddleOCR
from retinaface import RetinaFace

_KTP_LABEL_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("nik", re.compile(r"^n\s*i\s*k\b", re.IGNORECASE)),
    ("nama", re.compile(r"^na[mn]a\b", re.IGNORECASE)),
]

def _clean_value(val: str) -> str:
    cleaned = re.sub(r"^[\s:=\-–—]+", "", val).strip()

    return re.sub(r"\s{2,}", " ", cleaned)

def _match_label(text: str) -> tuple[str, str] | None:
    stripped = text.strip()

    for field_key, pattern in _KTP_LABEL_PATTERNS:
        match = pattern.match(stripped)

        if match:
            remainder = _clean_value(stripped[match.end() :])
            return field_key, remainder
        
    return None

def _group_ocr_into_rows(
    rec_texts: list[str],
    rec_scores: list[float],
    rec_boxes: list[list[int]],
    y_tolerance_ratio: float = 0.6,
) -> list[list[dict[str, Any]]]:
    items: list[dict[str, Any]] = []
    for text, score, box in zip(rec_texts, rec_scores, rec_boxes):
        x1, y1, x2, y2 = [int(v) for v in box]
        items.append(
            {
                "text": text.strip(),
                "score": round(float(score), 4),
                "bbox": [x1, y1, x2, y2],
                "y_center": (y1 + y2) / 2.0,
                "height": max(1, y2 - y1),
            }
        )

    
    items.sort(key=lambda item: (item["y_center"], item["bbox"][0]))

    rows: list[list[dict[str, Any]]] = []
    for item in items:
        if not rows:
            rows.append([item])
            continue
        ref_row = rows[-1]
        avg_y = sum(x["y_center"] for x in ref_row) / len(ref_row)
        avg_h = sum(x["height"] for x in ref_row) / len(ref_row)
        if abs(item["y_center"] - avg_y) <= max(avg_h, item["height"]) * y_tolerance_ratio:
            ref_row.append(item)
        else:
            rows.append([item])

    for row in rows:
        row.sort(key=lambda item: item["bbox"][0])

    return rows

def extract_nik_and_name(rows: list[list[dict[str, Any]]]) -> dict[str, str]:
    TARGET_FIELDS = {"nik", "nama"}
    result: dict[str, str] = {"nik": "", "nama": ""}


    for row_idx, row in enumerate(rows):
        for item_idx, item in enumerate(row):
            matched = _match_label(item["text"])
            if not matched:
                continue

            field_key, inline_val = matched
            if field_key not in TARGET_FIELDS or result[field_key]:
                continue

            if inline_val:
                result[field_key] = inline_val
                continue

            right_texts = [
                _clean_value(x["text"])
                for x in row[item_idx + 1 :]
                if _match_label(x["text"]) is None
            ]

            right_joined = " ".join(t for t in right_texts if t)
            
            if right_joined:
                result[field_key] = _clean_value(right_joined)
                continue

            if row_idx + 1 < len(rows):
                next_row = sorted(rows[row_idx + 1], key=lambda x: x["bbox"][0])
                next_texts = [
                    _clean_value(x["text"])
                    for x in next_row
                    if _match_label(x["text"]) is None
                ]
                next_joined = " ".join(t for t in next_texts if t)
                if next_joined:
                    result[field_key] = _clean_value(next_joined)

    return result

def parse_ktp_fields(ocr_items: list[dict[str, Any]],) -> dict[str, Any]:
    rows = _group_ocr_into_rows(
        [item["text"] for item in ocr_items],
        [item["score"] for item in ocr_items],
        [item["bbox"] for item in ocr_items],
    )

    return extract_nik_and_name(rows)

def create_ocr_engine(
    det_model_name: str = "PP-OCRv5_mobile_det",
    rec_model_name: str = "en_PP-OCRv5_mobile_rec",
    cpu_threads: int = 4,
) -> PaddleOCR:
    return PaddleOCR(
        text_detection_model_name=det_model_name,
        text_recognition_model_name=rec_model_name,
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
        device="cpu",
        enable_mkldnn=False,
        cpu_threads=cpu_threads,
    )

def run_ktp_ocr(image_path: Path, ocr: PaddleOCR) -> list[dict[str, Any]]:
    results = ocr.predict(str(image_path))
    
    items: list[dict[str, Any]] = []
    for res in results:
        for text, score, box in zip(res["rec_texts"], res["rec_scores"], res["rec_boxes"]):
            items.append(
                {
                    "text": str(text),
                    "score": round(float(score), 4),
                    "bbox": [int(v) for v in box],
                }
            )
            
    return items

def extract_face_photo(
    image: np.ndarray,
    output_face_path: Path,
    threshold: float = 0.9,
    padding_ratio: float = 0.35,
) -> dict[str, Any]:
    detections = RetinaFace.detect_faces(image, threshold=threshold)

    if not isinstance(detections, dict) or not detections:
        return {"detected": False, "saved_path": None}

    best_face = max(detections.values(), key=lambda face: float(face["score"]))
    x1, y1, x2, y2 = [int(v) for v in best_face["facial_area"]]
    img_h, img_w = image.shape[:2]

    box_w = x2 - x1
    box_h = y2 - y1
    pad_x = int(box_w * padding_ratio)
    pad_top = int(box_h * padding_ratio)
    pad_bottom = int(box_h * (padding_ratio + 0.1))

    crop_x1 = max(0, x1 - pad_x)
    crop_y1 = max(0, y1 - pad_top)
    crop_x2 = min(img_w, x2 + pad_x)
    crop_y2 = min(img_h, y2 + pad_bottom)

    cropped = image[crop_y1:crop_y2, crop_x1:crop_x2]
    output_face_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_face_path), cropped)

    return {
        "detected": True,
        "score": round(float(best_face["score"]), 4),
        "facial_area": [x1, y1, x2, y2],
        "crop_box": [crop_x1, crop_y1, crop_x2, crop_y2],
        "saved_path": str(output_face_path),
    }

def extract_face_embedding(
    face_image_path: Path,
    output_vector_path: Path,
    model_name: str = "Facenet512",
    l2_normalize: bool = True,
) -> dict[str, Any]:
    if not face_image_path.is_file():
        return {"extracted": False, "reason": "face image not found", "npy_path": None}

    try:
        reps = DeepFace.represent(
            img_path=str(face_image_path),
            model_name=model_name,
            detector_backend="retinaface",
            enforce_detection=True,
            align=True,
            max_faces=1,
            l2_normalize=l2_normalize,
        )
    except ValueError:
        reps = DeepFace.represent(
            img_path=str(face_image_path),
            model_name=model_name,
            detector_backend="skip",
            enforce_detection=False,
            align=False,
            l2_normalize=l2_normalize,
        )

    if not reps:
        return {"extracted": False, "reason": "empty representation", "npy_path": None}

    vector = [float(v) for v in reps[0]["embedding"]]
    output_vector_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(str(output_vector_path), np.asarray(vector, dtype=np.float32))

    return {
        "extracted": True,
        "model": model_name,
        "dimensions": len(vector),
        "l2_normalized": l2_normalize,
        "npy_path": str(output_vector_path),
        "vector": vector,
    }

def process_ktp(
    image_path: Path, 
    output_dir: Path = Path("output"), 
    face_threshold: float = 0.9,
    face_padding: float = 0.35,
    cpu_threads: int = 4,
    facenet_model: str = "Facenet512",
    l2_normalize: bool = True,
) -> tuple[dict[str, str], list[float]]:
    if not image_path.is_file():
        raise FileNotFoundError(f"Input image not found: {image_path}")

    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"Unable to decode image: {image_path}")

    output_dir.mkdir(parents=True, exist_ok=True)
    face_output_path = output_dir / f"{image_path.stem}_face.jpg"
    vector_output_path = output_dir / f"{image_path.stem}_face_vector.npy"
    json_output_path = output_dir / f"{image_path.stem}_data.json"

    id_photo = extract_face_photo(
        image=image,
        output_face_path=face_output_path,
        threshold=face_threshold,
        padding_ratio=face_padding,
    )

    if id_photo.get("detected"):
        face_embedding = extract_face_embedding(
            face_image_path=face_output_path,
            output_vector_path=vector_output_path,
            model_name=facenet_model,
            l2_normalize=l2_normalize,
        )
    else:
        face_embedding = {
            "extracted": False,
            "reason": "no face detected",
            "npy_path": None,
        }

    ocr = create_ocr_engine(cpu_threads=cpu_threads)
    ocr_items = run_ktp_ocr(image_path=image_path, ocr=ocr)

    ktp_fields = parse_ktp_fields(ocr_items=ocr_items,)

    payload = {
        "input_image": str(image_path),
        "device": "cpu",
        "ktp_data": ktp_fields,
        "face": id_photo,
        "face_embedding": face_embedding,
        "raw_ocr": ocr_items,
    }

    json_output_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    return (ktp_fields, face_embedding.get("vector"))

def get_face_embedding(image_path: Path) -> list[float]:
    if not image_path.is_file():
        return []

    image = cv2.imread(str(image_path))
    if image is None:
        return []

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        face_photo_path = tmp_path / "face.jpg"
        vector_path = tmp_path / "embedding.npy"

        photo_result = extract_face_photo(
            image=image,
            output_face_path=face_photo_path,
        )
        if not photo_result.get("detected") or not photo_result.get("saved_path"):
            return []

        embedding_result = extract_face_embedding(
            face_image_path=Path(photo_result["saved_path"]),
            output_vector_path=vector_path,
            model_name="Facenet512",
            l2_normalize=True,
        )
        if not embedding_result.get("extracted"):
            return []

        vector = embedding_result.get("vector")
        if not vector:
            return []

        return [float(v) for v in vector]
    
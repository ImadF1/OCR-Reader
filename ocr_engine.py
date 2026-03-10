from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import os
import shutil

import cv2
import numpy as np

ImageArray = np.ndarray


@dataclass(frozen=True)
class OCRWord:
    text: str
    confidence: float
    left: int
    top: int
    width: int
    height: int


@dataclass(frozen=True)
class OCRResult:
    text: str
    words: list[OCRWord]
    average_confidence: float


def _import_pytesseract():
    try:
        import pytesseract
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "pytesseract n'est pas installe. Lance `pip install -r requirements.txt`."
        ) from exc
    return pytesseract


def find_tesseract_cmd(custom_path: str | None = None) -> str | None:
    candidates = [
        custom_path,
        os.environ.get("TESSERACT_CMD"),
        shutil.which("tesseract"),
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
    ]

    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            return str(Path(candidate))

    return None


def preprocess_image(
    image: ImageArray,
    threshold_mode: str = "Aucune",
    denoise: bool = False,
    invert: bool = False,
    scale: float = 1.0,
) -> ImageArray:
    rgb_image = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    gray_image = rgb_image.copy()

    if scale != 1.0:
        gray_image = cv2.resize(
            gray_image,
            None,
            fx=float(scale),
            fy=float(scale),
            interpolation=cv2.INTER_CUBIC,
        )

    if denoise:
        gray_image = cv2.GaussianBlur(gray_image, (3, 3), 0)

    if threshold_mode == "Otsu":
        _, gray_image = cv2.threshold(
            gray_image,
            0,
            255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU,
        )
    elif threshold_mode == "Adaptive":
        gray_image = cv2.adaptiveThreshold(
            gray_image,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            31,
            11,
        )

    if invert:
        gray_image = 255 - gray_image

    return gray_image.astype(np.uint8)


def extract_text(
    image: ImageArray,
    language: str = "eng",
    psm: int = 6,
    oem: int = 3,
    tesseract_cmd: str | None = None,
) -> OCRResult:
    pytesseract = _import_pytesseract()
    resolved_cmd = find_tesseract_cmd(tesseract_cmd)

    if resolved_cmd is None:
        raise RuntimeError(
            "Le moteur Tesseract n'est pas installe ou introuvable. Installe Tesseract puis renseigne son chemin dans l'application."
        )

    pytesseract.pytesseract.tesseract_cmd = resolved_cmd
    config = f"--oem {int(oem)} --psm {int(psm)}"

    try:
        text = pytesseract.image_to_string(image, lang=language, config=config).strip()
        raw_data = pytesseract.image_to_data(
            image,
            lang=language,
            config=config,
            output_type=pytesseract.Output.DICT,
        )
    except Exception as exc:
        raise RuntimeError(
            "L'extraction OCR a echoue. Verifie la langue Tesseract et le chemin du binaire."
        ) from exc

    words: list[OCRWord] = []
    confidences: list[float] = []

    for index, raw_text in enumerate(raw_data["text"]):
        clean_text = raw_text.strip()
        try:
            confidence = float(raw_data["conf"][index])
        except (TypeError, ValueError):
            continue

        if not clean_text or confidence < 0:
            continue

        words.append(
            OCRWord(
                text=clean_text,
                confidence=confidence,
                left=int(raw_data["left"][index]),
                top=int(raw_data["top"][index]),
                width=int(raw_data["width"][index]),
                height=int(raw_data["height"][index]),
            )
        )
        confidences.append(confidence)

    average_confidence = sum(confidences) / len(confidences) if confidences else 0.0
    return OCRResult(text=text, words=words, average_confidence=average_confidence)

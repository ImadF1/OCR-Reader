from __future__ import annotations

from io import BytesIO

import numpy as np
import streamlit as st
from PIL import Image

from ocr_engine import extract_text, preprocess_image


def load_image(uploaded_file) -> np.ndarray:
    return np.array(Image.open(uploaded_file).convert("RGB"))


def to_png_bytes(image: np.ndarray) -> bytes:
    buffer = BytesIO()
    Image.fromarray(image).save(buffer, format="PNG")
    return buffer.getvalue()


def main() -> None:
    st.set_page_config(
        page_title="OCR Reader",
        page_icon="🧾",
        layout="wide",
    )

    st.title("OCR Reader")
    st.caption(
        "Lecture de texte dans une image avec Tesseract OCR, pretraitement OpenCV et export texte."
    )

    uploaded_file = st.file_uploader(
        "Charge une image",
        type=["png", "jpg", "jpeg", "webp"],
    )

    with st.sidebar:
        st.header("Parametres OCR")
        tesseract_path = st.text_input("Chemin Tesseract", value="")
        language = st.text_input("Langue OCR", value="eng")
        psm = st.selectbox("PSM", [3, 4, 6, 11, 12, 13], index=2)
        oem = st.selectbox("OEM", [0, 1, 2, 3], index=3)

        st.subheader("Pretraitement")
        threshold_mode = st.selectbox("Binarisation", ["Aucune", "Otsu", "Adaptive"])
        denoise = st.checkbox("Lisser l'image")
        invert = st.checkbox("Inverser noir/blanc")
        scale = st.slider("Agrandissement", 1.0, 3.0, 1.5, 0.1)
        run_ocr = st.button("Extraire le texte", use_container_width=True)

    if uploaded_file is None:
        st.info(
            "Ajoute une image de facture, document, panneau ou scan pour lancer l'OCR."
        )
        return

    source_image = load_image(uploaded_file)
    processed_image = preprocess_image(
        source_image,
        threshold_mode=threshold_mode,
        denoise=denoise,
        invert=invert,
        scale=scale,
    )

    original_column, processed_column = st.columns(2)
    with original_column:
        st.subheader("Original")
        st.image(source_image, use_container_width=True)
    with processed_column:
        st.subheader("Pretraitee")
        st.image(processed_image, use_container_width=True, clamp=True)

    st.download_button(
        "Telecharger l'image pretraitee",
        data=to_png_bytes(processed_image),
        file_name="ocr-pretraitee.png",
        mime="image/png",
        use_container_width=True,
    )

    if not run_ocr:
        st.warning("Clique sur `Extraire le texte` pour lancer la lecture OCR.")
        return

    try:
        result = extract_text(
            processed_image,
            language=language,
            psm=psm,
            oem=oem,
            tesseract_cmd=tesseract_path or None,
        )
    except RuntimeError as exc:
        st.error(str(exc))
        return

    metrics = st.columns(3)
    metrics[0].metric("Mots detectes", len(result.words))
    metrics[1].metric("Confiance moyenne", f"{result.average_confidence:.1f}%")
    metrics[2].metric("Caracteres extraits", len(result.text))

    st.subheader("Texte extrait")
    st.text_area("Resultat OCR", value=result.text, height=260)

    st.download_button(
        "Exporter en fichier texte",
        data=result.text.encode("utf-8"),
        file_name="ocr-resultat.txt",
        mime="text/plain",
        use_container_width=True,
    )

    st.subheader("Detail des mots")
    if result.words:
        st.dataframe(
            [
                {
                    "mot": word.text,
                    "confiance": round(word.confidence, 2),
                    "boite": f"({word.left}, {word.top}) {word.width}x{word.height}",
                }
                for word in result.words
            ],
            use_container_width=True,
        )
    else:
        st.info("Aucun mot detaille n'a ete retourne par Tesseract.")


if __name__ == "__main__":
    main()

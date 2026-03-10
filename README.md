# OCR Reader

Application Python de lecture de texte dans une image avec OpenCV, Tesseract OCR et Streamlit.

Le projet permet de charger une image, appliquer un pretraitement adapte a l'OCR, extraire le texte detecte puis l'exporter dans un fichier texte.

## Fonctionnalites

- lecture OCR d'une image
- pretraitement OpenCV avant extraction
- prise en charge de documents, factures, panneaux et scans
- affichage du texte extrait
- affichage du detail des mots
- calcul d'une confiance moyenne
- export du resultat en `.txt`

## Stack technique

- Python
- Tesseract OCR
- pytesseract
- OpenCV
- NumPy
- Pillow
- Streamlit

## Structure du projet

```text
ocr-reader-app/
├── app.py
├── ocr_engine.py
├── requirements.txt
├── README.md
└── tests/
    └── test_ocr_engine.py
```

## Installation

```bash
pip install -r requirements.txt
```

## Lancer l'application

```bash
streamlit run app.py
```

## Prerequis Tesseract

Cette application a besoin du moteur Tesseract installe sur la machine.

Sous Windows, un chemin classique est :

```text
C:\Program Files\Tesseract-OCR\tesseract.exe
```

Si Tesseract n'est pas dans le `PATH`, il suffit de coller son chemin dans le champ prevu dans l'interface.

## Tests

```bash
python -m unittest discover -s tests -v
```

## Cas d'usage

- extraction de texte depuis des factures
- lecture de panneaux ou affiches
- OCR de documents scannes
- pretraitement de base pour projets de numerisation

## Limites connues

- la qualite de l'OCR depend fortement de la nettete de l'image
- certaines langues exigent l'installation de packs Tesseract supplementaires
- l'application traite une image a la fois

## Ameliorations possibles

- export PDF texte
- detection automatique de zones de texte
- support multi-pages
- surlignage graphique des mots detectes

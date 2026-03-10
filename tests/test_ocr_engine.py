import tempfile
import unittest
from pathlib import Path

import numpy as np

from ocr_engine import find_tesseract_cmd, preprocess_image


class OCREngineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.image = np.zeros((40, 90, 3), dtype=np.uint8)
        self.image[10:30, 20:70] = [255, 255, 255]

    def test_preprocess_returns_grayscale_uint8(self) -> None:
        processed = preprocess_image(
            self.image,
            threshold_mode="Adaptive",
            denoise=True,
            invert=False,
            scale=1.5,
        )
        self.assertEqual(processed.ndim, 2)
        self.assertEqual(processed.dtype, np.uint8)
        self.assertGreater(processed.shape[0], self.image.shape[0])

    def test_find_tesseract_cmd_accepts_explicit_existing_path(self) -> None:
        with tempfile.NamedTemporaryFile(suffix=".exe", delete=False) as handle:
            temp_path = Path(handle.name)

        try:
            self.assertEqual(find_tesseract_cmd(str(temp_path)), str(temp_path))
        finally:
            temp_path.unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main()

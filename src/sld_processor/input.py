import cv2
import numpy as np
from pathlib import Path
from typing import List, Union
from pdf2image import convert_from_path

class InputHandler:
    @staticmethod
    def load_image(path: Union[str, Path]) -> np.ndarray:
        """
        Load an image from a file path.
        """
        path = str(path)
        image = cv2.imread(path)
        if image is None:
            raise FileNotFoundError(f"Could not load image from {path}")
        return image

    @staticmethod
    def load_pdf(path: Union[str, Path]) -> List[np.ndarray]:
        """
        Convert a PDF file to a list of images (one per page).
        Requires poppler to be installed on the system.
        """
        try:
            images = convert_from_path(str(path))
            return [np.array(img) for img in images]
        except Exception as e:
            raise RuntimeError(f"Failed to convert PDF: {e}")

    @staticmethod
    def load(path: Union[str, Path]) -> List[np.ndarray]:
        """
        Load a file (image or PDF) and return a list of images.
        """
        path = Path(path)
        if path.suffix.lower() == ".pdf":
            return InputHandler.load_pdf(path)
        else:
            return [InputHandler.load_image(path)]

import easyocr
import numpy as np
from typing import List
from .models import Annotation, BoundingBox

class TextExtractor:
    def __init__(self, languages: List[str] = ['en']):
        self.reader = easyocr.Reader(languages)

    def extract_text(self, image: np.ndarray) -> List[Annotation]:
        """
        Extract text from an image using EasyOCR.
        Returns a list of Annotation objects.
        """
        results = self.reader.readtext(image)
        annotations = []
        for (bbox, text, prob) in results:
            # bbox is list of 4 points [[x,y], [x,y], [x,y], [x,y]]
            # We need to convert to x_min, y_min, x_max, y_max
            xs = [point[0] for point in bbox]
            ys = [point[1] for point in bbox]
            
            x_min = int(min(xs))
            x_max = int(max(xs))
            y_min = int(min(ys))
            y_max = int(max(ys))

            annotations.append(Annotation(
                text=text,
                bbox=BoundingBox(x_min=x_min, y_min=y_min, x_max=x_max, y_max=y_max),
                confidence=float(prob)
            ))
        return annotations

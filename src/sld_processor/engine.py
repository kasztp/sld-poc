import cv2
import numpy as np
from pathlib import Path
from typing import List, Optional
from .models import SLDDiagram, SLDElement, Connection, ElementType
from .input import InputHandler
from .preprocessing import Preprocessor
from .ocr import TextExtractor
from .detection import SymbolDetector, HeuristicDetector

class SLDProcessor:
    def __init__(self, detector: Optional[SymbolDetector] = None, text_extractor: Optional[TextExtractor] = None):
        self.detector = detector or HeuristicDetector()
        self.text_extractor = text_extractor or TextExtractor()
        self.preprocessor = Preprocessor()

    def process_file(self, file_path: Path) -> List[SLDDiagram]:
        images = InputHandler.load(file_path)
        diagrams = []
        for i, image in enumerate(images):
            diagram = self.process_image(image, filename=f"{file_path.name}_page_{i}", original_path=str(file_path.absolute()))
            diagrams.append(diagram)
        return diagrams

    def process_image(self, image: np.ndarray, filename: str, original_path: str = "") -> SLDDiagram:
        # 1. Preprocess
        # Denoise
        clean_image = self.preprocessor.denoise(image)
        
        # 2. Extract Text (First, to mask it out)
        annotations = self.text_extractor.extract_text(clean_image)
        
        # 3. Mask Text for Symbol Detection
        masked_image = clean_image.copy()
        # Ensure we can draw white rectangles (255)
        if len(masked_image.shape) == 3:
            color = (255, 255, 255)
        else:
            color = 255
            
        for ann in annotations:
            # Dilate bbox slightly to ensure full coverage
            pad = 2
            cv2.rectangle(masked_image, 
                          (int(ann.bbox.x_min)-pad, int(ann.bbox.y_min)-pad), 
                          (int(ann.bbox.x_max)+pad, int(ann.bbox.y_max)+pad), 
                          color, -1)
        
        # 4. Detect Symbols (on masked image)
        elements = self.detector.detect(masked_image)
        
        # 5. Associate Text with Elements
        # Improved logic: find nearest element for each text
        for ann in annotations:
            best_elem = None
            min_dist = float('inf')
            
            ann_bbox = ann.bbox
            ann_center = ann_bbox.center
            
            for elem in elements:
                if not elem.bbox:
                    continue
                
                # Check containment (text inside element)
                if (ann_bbox.x_min >= elem.bbox.x_min and ann_bbox.x_max <= elem.bbox.x_max and
                    ann_bbox.y_min >= elem.bbox.y_min and ann_bbox.y_max <= elem.bbox.y_max):
                    best_elem = elem
                    min_dist = 0
                    break
                
                # Calculate distance to bbox border
                dx = max(elem.bbox.x_min - ann_center[0], 0, ann_center[0] - elem.bbox.x_max)
                dy = max(elem.bbox.y_min - ann_center[1], 0, ann_center[1] - elem.bbox.y_max)
                dist = np.sqrt(dx*dx + dy*dy)
                
                if dist < min_dist:
                    min_dist = dist
                    best_elem = elem
            
            # Threshold for association (e.g., 50 pixels)
            if best_elem and min_dist < 50:
                best_elem.annotations.append(ann)
                # Try to parse label/metadata from text
                # If element doesn't have a label yet, or if this text is closer/better?
                # For now, just append. We might want to pick the "best" label later.
                if not best_elem.label or best_elem.label == best_elem.type.value:
                     # Use text as label if it's not just the generic type name
                    best_elem.label = ann.text
            else:
                # Treat as generic text element or diagram metadata
                pass
                
        # 6. Connection Tracing (on masked image to avoid tracing text)
        connections = self.trace_connections(masked_image, elements)
        
        # 6. Unidentified Symbol Detection
        unidentified = self._detect_unidentified_symbols(clean_image, elements)
        
        # Calculate metadata counts
        avg_confidence = sum(e.confidence for e in elements) / len(elements) if elements else 0.0
        
        metadata = {
            "symbol_count": len(elements),
            "connection_count": len(connections),
            "text_label_count": len(annotations),
            "average_confidence": float(f"{avg_confidence:.4f}"),
            "unidentified_symbols_count": len(unidentified),
            "unidentified_symbols": unidentified
        }
        
        return SLDDiagram(
            filename=filename,
            original_path=original_path,
            elements=elements,
            connections=connections,
            metadata=metadata
        )

    def _detect_unidentified_symbols(self, image: np.ndarray, elements: List[SLDElement]) -> List[dict]:
        # Binarize
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
            
        _, binary = cv2.threshold(gray, 128, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
        
        # Find contours
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        unidentified = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < 100: # Filter small noise
                continue
                
            x, y, w, h = cv2.boundingRect(cnt)
            
            # Check overlap with existing elements
            is_covered = False
            cnt_box = [x, y, x+w, y+h]
            
            for elem in elements:
                if not elem.bbox:
                    continue
                
                # Simple intersection check
                # If the contour bbox is mostly inside an element bbox, or vice versa
                # Let's use a simple intersection > 0 check for now, or IoU
                
                e_x1, e_y1, e_x2, e_y2 = elem.bbox.x_min, elem.bbox.y_min, elem.bbox.x_max, elem.bbox.y_max
                
                # Intersection
                ix1 = max(x, e_x1)
                iy1 = max(y, e_y1)
                ix2 = min(x+w, e_x2)
                iy2 = min(y+h, e_y2)
                
                iw = max(0, ix2 - ix1)
                ih = max(0, iy2 - iy1)
                
                intersection_area = iw * ih
                
                if intersection_area > 0:
                    # If intersection is significant relative to the contour area
                    if intersection_area > 0.3 * (w * h):
                        is_covered = True
                        break
            
            if not is_covered:
                unidentified.append({
                    "bbox": {"x_min": x, "y_min": y, "x_max": x+w, "y_max": y+h},
                    "area": area
                })
                
        return unidentified

    def trace_connections(self, image: np.ndarray, elements: List[SLDElement]) -> List[Connection]:
        # 1. Skeletonize
        # Ensure binary
        binary = self.preprocessor.binarize(image)
        # Invert if necessary (we want white lines on black bg)
        # Assuming binarize returns white foreground
        
        # Mask out detected elements to avoid tracing internal lines
        mask = np.zeros(binary.shape, dtype=np.uint8)
        for elem in elements:
            if elem.bbox:
                # Dilate bbox slightly to cut connections at the border
                pad = 5
                cv2.rectangle(mask, 
                             (int(elem.bbox.x_min)-pad, int(elem.bbox.y_min)-pad), 
                             (int(elem.bbox.x_max)+pad, int(elem.bbox.y_max)+pad), 
                             255, -1)
        
        # Remove elements from binary image
        lines_only = cv2.bitwise_and(binary, cv2.bitwise_not(mask))
        
        # Skeletonize
        skeleton = self.preprocessor.skeletonize(lines_only)
        
        # Detect lines using HoughLinesP
        lines = cv2.HoughLinesP(skeleton, 1, np.pi/180, threshold=20, minLineLength=20, maxLineGap=10)
        
        connections = []
        if lines is None:
            return connections
            
        for line in lines:
            x1, y1, x2, y2 = line[0]
            
            # Find start and end elements
            start_elem = self._find_closest_element((x1, y1), elements)
            end_elem = self._find_closest_element((x2, y2), elements)
            
            if start_elem and end_elem and start_elem != end_elem:
                # Check if connection already exists
                exists = False
                for conn in connections:
                    if (conn.source_id == start_elem.id and conn.target_id == end_elem.id) or \
                       (conn.source_id == end_elem.id and conn.target_id == start_elem.id):
                        exists = True
                        break
                
                if not exists:
                    connections.append(Connection(
                        source_id=start_elem.id,
                        target_id=end_elem.id,
                        type="electrical"
                    ))
                    
        return connections

    def _find_closest_element(self, point, elements, max_dist=50):
        px, py = point
        best_elem = None
        min_dist = float('inf')
        
        for elem in elements:
            if not elem.bbox:
                continue
                
            # Distance to rect
            dx = max(elem.bbox.x_min - px, 0, px - elem.bbox.x_max)
            dy = max(elem.bbox.y_min - py, 0, py - elem.bbox.y_max)
            dist = np.sqrt(dx*dx + dy*dy)
            
            if dist < min_dist:
                min_dist = dist
                best_elem = elem
                
        if min_dist < max_dist:
            return best_elem
        return None

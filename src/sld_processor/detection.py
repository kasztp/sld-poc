import cv2
import numpy as np
from pathlib import Path
from typing import List
from abc import ABC, abstractmethod
from .models import SLDElement, ElementType, BoundingBox, Bus, Switch, Transformer, Load

class SymbolDetector(ABC):
    @abstractmethod
    def detect(self, image: np.ndarray) -> List[SLDElement]:
        pass

class HeuristicDetector(SymbolDetector):
    def detect(self, image: np.ndarray) -> List[SLDElement]:
        """
        Detect symbols using basic contour analysis.
        """
        # Ensure binary
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            _, binary = cv2.threshold(gray, 128, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
        else:
            # Assume already grayscale, invert for contour finding (white on black)
            _, binary = cv2.threshold(image, 128, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)

        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        elements = []
        for i, cnt in enumerate(contours):
            area = cv2.contourArea(cnt)
            if area < 100: # Filter small noise
                continue
                
            x, y, w, h = cv2.boundingRect(cnt)
            bbox = BoundingBox(x_min=x, y_min=y, x_max=x+w, y_max=y+h)
            aspect_ratio = float(w) / h
            
            # Very basic classification heuristics
            # Square-ish -> Switch/Breaker
            # Circle-ish -> Transformer/Generator (hard to distinguish without more logic)
            # Long/Thin -> Bus
            
            # Solidity = area / convex_hull_area
            hull = cv2.convexHull(cnt)
            hull_area = cv2.contourArea(hull)
            solidity = float(area) / hull_area if hull_area > 0 else 0
            
            elem_type = ElementType.UNKNOWN
            confidence = 0.5
            
            if solidity > 0.9: # Solid shapes
                if 0.8 < aspect_ratio < 1.2:
                    elem_type = ElementType.SWITCH
                    elements.append(Switch(id=f"switch_{i}", bbox=bbox, confidence=0.6))
                elif aspect_ratio > 5 or aspect_ratio < 0.2:
                    elem_type = ElementType.BUS
                    elements.append(Bus(id=f"bus_{i}", bbox=bbox, confidence=0.7))
                else:
                    # Generic load?
                    elements.append(Load(id=f"load_{i}", bbox=bbox, confidence=0.4))
            else:
                # Complex shapes (transformers often have holes or are multiple circles)
                # For now, let's just call non-solid things transformers if they are roughly square
                if 0.5 < aspect_ratio < 2.0:
                     elements.append(Transformer(id=f"trafo_{i}", bbox=bbox, confidence=0.5))
        
        return elements

class ShapeMatchingDetector(SymbolDetector):
    def __init__(self, templates_dir: Path, threshold: float = 0.08):
        self.templates_dir = Path(templates_dir)
        self.threshold = threshold # Lower is better for matchShapes (0 is perfect match)
        self.templates = self._load_templates()
        print(f"Loaded {sum(len(v) for v in self.templates.values())} template contours for {len(self.templates)} labels")
        print(f"Shape matching threshold: {self.threshold}")

    def _load_templates(self):
        templates = {}
        if not self.templates_dir.exists():
            return templates
            
        for f in self.templates_dir.glob("*.png"):
            # Load with alpha channel
            img = cv2.imread(str(f), cv2.IMREAD_UNCHANGED)
            if img is not None:
                # Check if it has alpha channel (RGBA)
                if len(img.shape) == 3 and img.shape[2] == 4:
                    # Use alpha channel as the mask (symbol vs transparent background)
                    alpha = img[:, :, 3]
                    # The symbol is where alpha > threshold
                    _, binary = cv2.threshold(alpha, 30, 255, cv2.THRESH_BINARY)
                else:
                    # Grayscale image - assume white background, black symbol
                    if len(img.shape) == 3:
                        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                    else:
                        gray = img
                    # Invert if background is white
                    _, binary = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY_INV)
                
                # Find contours
                contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                
                if contours:
                    # Filter out the outer border (full image size)
                    img_area = binary.shape[0] * binary.shape[1]
                    valid_contours = [c for c in contours if cv2.contourArea(c) < img_area * 0.95]
                    
                    if valid_contours:
                        # Take the largest valid contour (the actual symbol)
                        c = max(valid_contours, key=cv2.contourArea)
                        if cv2.contourArea(c) > 50: # Filter noise
                            label = f.stem.split('_')[0]
                            if label not in templates:
                                templates[label] = []
                            templates[label].append(c)
        return templates

    def detect_with_debug(self, image: np.ndarray, debug_output_dir: Path, filename: str) -> List[SLDElement]:
        self.debug_output_dir = debug_output_dir
        self.debug_filename = filename
        return self.detect(image)

    def detect(self, image: np.ndarray) -> List[SLDElement]:
        # Ensure binary/grayscale
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
            
        # Use adaptive thresholding for better contour extraction
        # This handles varying lighting conditions better
        binary = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                       cv2.THRESH_BINARY_INV, 11, 2)
        
        # Apply morphological operations to clean up
        kernel = np.ones((3,3), np.uint8)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
        
        if hasattr(self, 'debug_output_dir') and self.debug_output_dir:
            debug_path = self.debug_output_dir / f"{Path(self.debug_filename).stem}_debug_binary.png"
            cv2.imwrite(str(debug_path), binary)
            print(f"Saved debug binary image to {debug_path}")

        # Find contours in the input image
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Calculate image-relative size constraints
        img_area = gray.shape[0] * gray.shape[1]
        min_area = max(100, img_area * 0.0001)  # At least 100px or 0.01% of image
        max_area = img_area * 0.2  # Maximum 20% of image (to filter backgrounds)
        
        detections = []
        unidentified_contours = []
        
        print(f"Starting SHAPE-BASED matching on {len(contours)} contours...")
        print(f"Size filters: min_area={int(min_area)}, max_area={int(max_area)}")
        
        for i, cnt in enumerate(contours):
            area = cv2.contourArea(cnt)
            
            # Size filtering
            if area < min_area or area > max_area:
                continue
            
            # Aspect ratio filtering (skip very elongated shapes - likely lines/wires)
            x, y, w, h = cv2.boundingRect(cnt)
            aspect_ratio = float(w) / h if h > 0 else 0
            if aspect_ratio > 10 or aspect_ratio < 0.1:  # Skip very thin/wide shapes
                continue
                
            # Store all distances for this contour
            match_distances = []
            
            # Compare with all templates
            for label, template_contours in self.templates.items():
                for temp_cnt in template_contours:
                    # Match shapes using Hu Moments
                    try:
                        dist = cv2.matchShapes(cnt, temp_cnt, cv2.CONTOURS_MATCH_I1, 0)
                        match_distances.append((label, dist))
                    except Exception:
                        continue
            
            # Sort by distance and get best match
            match_distances.sort(key=lambda x: x[1])
            
            if match_distances:
                best_match, min_dist = match_distances[0]
                
                # Check for ambiguous matches (multiple templates with very similar distances)
                similar_matches = [m for m in match_distances if abs(m[1] - min_dist) < 0.001]
                if len(similar_matches) > 1:
                    labels = [m[0] for m in similar_matches]
                    print(f"⚠️  Contour {i}: Ambiguous match - {len(similar_matches)} templates have identical shapes: {', '.join(labels[:5])}")
                
                # Debug: show top 3 matches
                if len(match_distances) >= 3:
                    top3 = match_distances[:3]
                    print(f"Contour {i} (area={int(area)}): Best matches: {top3[0][0]}({top3[0][1]:.4f}), {top3[1][0]}({top3[1][1]:.4f}), {top3[2][0]}({top3[2][1]:.4f})")
                
                # Check if the best match is good enough
                if min_dist < self.threshold:
                    # Convert match distance to confidence score
                    confidence = max(0.0, 1.0 - (min_dist / (self.threshold * 2)))
                    
                    detections.append({
                        'bbox': [x, y, x+w, y+h],
                        'score': confidence,
                        'label': best_match
                    })
                else:
                    print(f"Contour {i}: Best match '{best_match}' rejected (distance {min_dist:.4f} > threshold {self.threshold})")
                    # Track as unidentified
                    unidentified_contours.append(BoundingBox(x_min=x, y_min=y, x_max=x+w, y_max=y+h))
            else:
                # No templates to match against - track as unidentified
                unidentified_contours.append(BoundingBox(x_min=x, y_min=y, x_max=x+w, y_max=y+h))
                
        print(f"Shape matching found {len(detections)} potential symbols, {len(unidentified_contours)} unidentified contours")
        
        # Apply NMS (though less critical here as we iterate contours, but good for safety)
        final_detections = self._non_max_suppression(detections)
        
        elements = []
        for i, det in enumerate(final_detections):
            bbox = BoundingBox(
                x_min=det['bbox'][0],
                y_min=det['bbox'][1],
                x_max=det['bbox'][2],
                y_max=det['bbox'][3]
            )
            
            label_lower = det['label'].lower()
            elem_type = self._map_label_to_type(label_lower)
            
            if elem_type == ElementType.SWITCH:
                elements.append(Switch(id=f"switch_{i}", bbox=bbox, confidence=det['score'], label=det['label']))
            elif elem_type == ElementType.BUS:
                elements.append(Bus(id=f"bus_{i}", bbox=bbox, confidence=det['score'], label=det['label']))
            elif elem_type == ElementType.TRANSFORMER:
                elements.append(Transformer(id=f"trafo_{i}", bbox=bbox, confidence=det['score'], label=det['label']))
            elif elem_type == ElementType.GENERATOR:
                elements.append(Load(id=f"gen_{i}", type=ElementType.GENERATOR, bbox=bbox, confidence=det['score'], label=det['label']))
            elif elem_type == ElementType.LOAD:
                elements.append(Load(id=f"load_{i}", bbox=bbox, confidence=det['score'], label=det['label']))
            else:
                elements.append(SLDElement(id=f"elem_{i}", type=elem_type, bbox=bbox, confidence=det['score'], label=det['label']))
        
        # Store unidentified contours for visualization
        self.last_unidentified = unidentified_contours
                
        return elements

    def _map_label_to_type(self, label: str) -> ElementType:
        if "circuit breaker" in label or "breaker" in label:
            return ElementType.CIRCUIT_BREAKER
        if "fuse" in label:
            return ElementType.FUSE
        if "relay" in label:
            return ElementType.RELAY
        if "meter" in label or "voltmeter" in label or "ammeter" in label:
            return ElementType.METER
        if "motor" in label:
            return ElementType.MOTOR
        if "ground" in label or "earth" in label:
            return ElementType.GROUND
        if "connector" in label or "socket" in label or "plug" in label:
            return ElementType.CONNECTOR
        if "lighting" in label or "lamp" in label or "light" in label:
            return ElementType.LIGHTING
        if "capacitor" in label:
            return ElementType.CAPACITOR
        if "inductor" in label or "reactor" in label:
            return ElementType.INDUCTOR
        if "resistor" in label:
            return ElementType.RESISTOR
        if "diode" in label:
            return ElementType.DIODE
        if "switch" in label or "contact" in label:
            return ElementType.SWITCH
        if "bus" in label:
            return ElementType.BUS
        if "transformer" in label or "trafo" in label:
            return ElementType.TRANSFORMER
        if "generator" in label:
            return ElementType.GENERATOR
        
        return ElementType.LOAD # Fallback

    def _non_max_suppression(self, detections, overlap_thresh=0.3):
        if not detections:
            return []

        boxes = np.array([d['bbox'] for d in detections])
        scores = np.array([d['score'] for d in detections])
        
        x1 = boxes[:, 0]
        y1 = boxes[:, 1]
        x2 = boxes[:, 2]
        y2 = boxes[:, 3]
        
        area = (x2 - x1 + 1) * (y2 - y1 + 1)
        idxs = np.argsort(scores) # Sort by score ascending (we'll process from end)
        
        pick = []
        
        while len(idxs) > 0:
            last = len(idxs) - 1
            i = idxs[last]
            pick.append(i)
            
            xx1 = np.maximum(x1[i], x1[idxs[:last]])
            yy1 = np.maximum(y1[i], y1[idxs[:last]])
            xx2 = np.minimum(x2[i], x2[idxs[:last]])
            yy2 = np.minimum(y2[i], y2[idxs[:last]])
            
            w = np.maximum(0, xx2 - xx1 + 1)
            h = np.maximum(0, yy2 - yy1 + 1)
            
            overlap = (w * h) / area[idxs[:last]]
            
            idxs = np.delete(idxs, np.concatenate(([last], np.where(overlap > overlap_thresh)[0])))
            
        return [detections[i] for i in pick]

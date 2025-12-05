import cv2
import numpy as np
from .models import SLDDiagram

class Visualizer:
    @staticmethod
    def create_overlay(image: np.ndarray, diagram: SLDDiagram, unidentified_symbols=None) -> np.ndarray:
        """
        Create an overlay visualization showing detected elements and connections.
        """
        overlay = image.copy()
        
        # Draw identified elements (green boxes)
        for elem in diagram.elements:
            if elem.bbox:
                cv2.rectangle(overlay,
                             (int(elem.bbox.x_min), int(elem.bbox.y_min)),
                             (int(elem.bbox.x_max), int(elem.bbox.y_max)),
                             (0, 255, 0), 2)
                
                # Draw label and confidence
                label_text = f"{elem.label or elem.type.value} ({elem.confidence:.2f})"
                cv2.putText(overlay, label_text,
                           (int(elem.bbox.x_min), int(elem.bbox.y_min) - 5),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
        
        # Draw connections (blue lines)
        for conn in diagram.connections:
            # Find source and target elements
            source = next((e for e in diagram.elements if e.id == conn.source_id), None)
            target = next((e for e in diagram.elements if e.id == conn.target_id), None)
            
            if source and source.bbox and target and target.bbox:
                source_center = source.bbox.center
                target_center = target.bbox.center
                
                cv2.line(overlay,
                        (int(source_center[0]), int(source_center[1])),
                        (int(target_center[0]), int(target_center[1])),
                        (255, 0, 0), 2)
        
        # Draw unidentified symbols (red boxes)
        if unidentified_symbols:
            for unid in unidentified_symbols:
                cv2.rectangle(overlay,
                             (int(unid.x_min), int(unid.y_min)),
                             (int(unid.x_max), int(unid.y_max)),
                             (0, 0, 255), 2)
                cv2.putText(overlay, "?",
                           (int(unid.x_min), int(unid.y_min) - 5),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)
        
        return overlay

import cv2
import numpy as np
import pytest
from pathlib import Path
from sld_processor.engine import SLDProcessor
from sld_processor.detection import TemplateMatchingDetector
from sld_processor.models import BoundingBox, SLDElement, ElementType

@pytest.fixture
def synthetic_data(tmp_path):
    # Create a template (small square)
    template = np.zeros((20, 20), dtype=np.uint8)
    cv2.rectangle(template, (2, 2), (18, 18), 255, -1)
    template_path = tmp_path / "templates"
    template_path.mkdir()
    cv2.imwrite(str(template_path / "switch_1.png"), template)
    
    # Create an image with two symbols and a line
    img = np.zeros((100, 200, 3), dtype=np.uint8)
    
    # Draw symbols (matching template: black border, white center)
    # Symbol 1
    # Background (black is default, but let's be explicit if we were pasting)
    # Actually, we just need to draw the white inner part
    # Template is 20x20. Inner rect is (2,2) to (18,18).
    # Symbol 1 at (10, 40). Inner rect at (12, 42) to (28, 58).
    cv2.rectangle(img, (12, 42), (28, 58), (255, 255, 255), -1) 
    
    # Symbol 2 at (170, 40). Inner rect at (172, 42) to (188, 58).
    cv2.rectangle(img, (172, 42), (188, 58), (255, 255, 255), -1)
    
    # Draw connection line
    cv2.line(img, (30, 50), (170, 50), (255, 255, 255), 2)
    
    # Draw text (simulated as small blobs for OCR, but we inject text extractor mock usually)
    # Here we just test the association logic by mocking elements and text
    
    img_path = tmp_path / "test_diagram.png"
    cv2.imwrite(str(img_path), img)
    
    return img_path, template_path

def test_template_matching(synthetic_data):
    img_path, template_path = synthetic_data
    detector = TemplateMatchingDetector(template_path, threshold=0.8)
    
    img = cv2.imread(str(img_path))
    elements = detector.detect(img)
    
    assert len(elements) == 2
    assert elements[0].type == ElementType.SWITCH
    assert elements[1].type == ElementType.SWITCH

def test_connection_tracing(synthetic_data):
    img_path, _ = synthetic_data
    processor = SLDProcessor() # Uses default detector, which might fail on this synthetic image if heuristics don't match
    
    # Let's manually inject elements to test ONLY connection tracing
    img = cv2.imread(str(img_path))
    
    elements = [
        SLDElement(id="e1", type=ElementType.SWITCH, bbox=BoundingBox(x_min=10, y_min=40, x_max=30, y_max=60)),
        SLDElement(id="e2", type=ElementType.SWITCH, bbox=BoundingBox(x_min=170, y_min=40, x_max=190, y_max=60))
    ]
    
    connections = processor.trace_connections(img, elements)
    
    assert len(connections) >= 1
    # Check if it connects e1 and e2
    conn = connections[0]
    assert (conn.source_id == "e1" and conn.target_id == "e2") or (conn.source_id == "e2" and conn.target_id == "e1")

def test_text_association():
    # Test logic directly
    processor = SLDProcessor()
    
    elements = [
        SLDElement(id="e1", type=ElementType.SWITCH, bbox=BoundingBox(x_min=10, y_min=10, x_max=50, y_max=50))
    ]
    
    # Case 1: Text inside
    ann_inside = type('obj', (object,), {'bbox': BoundingBox(x_min=20, y_min=20, x_max=40, y_max=40), 'text': 'Inside'})
    
    # Case 2: Text near
    ann_near = type('obj', (object,), {'bbox': BoundingBox(x_min=55, y_min=10, x_max=75, y_max=30), 'text': 'Near'})
    
    # Case 3: Text far
    ann_far = type('obj', (object,), {'bbox': BoundingBox(x_min=200, y_min=200, x_max=220, y_max=220), 'text': 'Far'})
    
    # We need to mock the text extractor or just call the logic. 
    # Since the logic is inside process_image, it's hard to test in isolation without mocking everything.
    # But we can create a dummy image and mock the extractor.
    
    from unittest.mock import MagicMock
    processor.text_extractor = MagicMock()
    processor.text_extractor.extract_text.return_value = [ann_inside, ann_near, ann_far]
    processor.detector = MagicMock()
    processor.detector.detect.return_value = elements
    
    # Dummy image
    img = np.zeros((300, 300, 3), dtype=np.uint8)
    
    diagram = processor.process_image(img, "test")
    
    e1 = diagram.elements[0]
    assert len(e1.annotations) == 2 # Inside and Near should be associated
    texts = [a.text for a in e1.annotations]
    assert "Inside" in texts
    assert "Near" in texts
    assert "Far" not in texts

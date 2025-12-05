import pytest
import cv2
import numpy as np
import json
from pathlib import Path
from sld_processor.engine import SLDProcessor
from sld_processor.models import ElementType

@pytest.fixture
def synthetic_image(tmp_path):
    # Create a white image
    img = np.ones((500, 500, 3), dtype=np.uint8) * 255
    
    # Draw a "Bus" (thick line)
    cv2.line(img, (50, 50), (450, 50), (0, 0, 0), 5)
    
    # Draw a "Switch" (Square)
    cv2.rectangle(img, (200, 100), (300, 200), (0, 0, 0), -1) # Filled black square
    
    # Draw text
    cv2.putText(img, "BUS-1", (50, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
    
    path = tmp_path / "test_sld.png"
    cv2.imwrite(str(path), img)
    return path

def test_pipeline_end_to_end(synthetic_image, tmp_path):
    processor = SLDProcessor()
    diagrams = processor.process_file(synthetic_image)
    
    assert len(diagrams) == 1
    diagram = diagrams[0]
    
    # Check elements
    # We expect at least one switch (the square) and maybe a bus (the line)
    # The heuristic detector might identify the line as a bus or just a long shape
    
    types = [e.type for e in diagram.elements]
    print(f"Detected types: {types}")
    
    # Heuristic detector logic:
    # Square (filled) -> Solidity=1, AspectRatio=1 -> Switch
    assert ElementType.SWITCH in types
    
    # Text extraction (might fail if OCR is not installed/working in test env, but let's try)
    # Note: EasyOCR might download models on first run, which could be slow or fail in restricted envs.
    # For this test, we might want to mock TextExtractor if we want it to be fast/offline.
    # But for integration, let's see.
    
    # Check JSON serialization
    output_file = tmp_path / "output.json"
    with open(output_file, 'w') as f:
        f.write(diagram.model_dump_json())
    
    with open(output_file) as f:
        data = json.load(f)
        assert data['filename'] == "test_sld.png_page_0"
        assert len(data['elements']) > 0

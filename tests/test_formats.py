import cv2
import numpy as np
import pytest
from pathlib import Path
from sld_processor.engine import SLDProcessor
from sld_processor.output import OutputFormatter

@pytest.fixture
def temp_images(tmp_path):
    """Create temporary webp and ppm images."""
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    # Draw a rectangle
    cv2.rectangle(img, (10, 10), (90, 90), (255, 0, 0), -1)
    
    webp_path = tmp_path / "test.webp"
    ppm_path = tmp_path / "test.ppm"
    
    cv2.imwrite(str(webp_path), img)
    cv2.imwrite(str(ppm_path), img)
    
    return webp_path, ppm_path

def test_process_webp(temp_images):
    webp_path, _ = temp_images
    processor = SLDProcessor()
    diagrams = processor.process_file(webp_path)
    
    assert len(diagrams) == 1
    assert diagrams[0].filename == f"{webp_path.name}_page_0"
    # Basic check that processing happened (elements might be empty if heuristic fails on dummy image, but it shouldn't crash)
    assert diagrams[0].elements is not None

def test_process_ppm(temp_images):
    _, ppm_path = temp_images
    processor = SLDProcessor()
    diagrams = processor.process_file(ppm_path)
    
    assert len(diagrams) == 1
    assert diagrams[0].filename == f"{ppm_path.name}_page_0"
    assert diagrams[0].elements is not None

def test_batch_processing_support(tmp_path):
    """Verify that batch processing picks up the new extensions."""
    # Create dummy files
    (tmp_path / "test.webp").touch()
    (tmp_path / "test.ppm").touch()
    (tmp_path / "ignore.txt").touch()
    
    from sld_processor.cli import cli
    from click.testing import CliRunner
    
    # We need to mock SLDProcessor because we created empty files which cv2 can't read
    # Real execution would fail on empty files, but we just want to check if it TRIES to process them
    # However, checking cli logic directly is harder without mocking.
    # Let's instead check the supported_extensions set in the function if possible, 
    # or just run a real test with real images.

    # Better approach: Create real images and run the batch command using CliRunner
    img = np.zeros((10, 10, 3), dtype=np.uint8)
    cv2.imwrite(str(tmp_path / "real.webp"), img)
    cv2.imwrite(str(tmp_path / "real.ppm"), img)
    
    runner = CliRunner()
    result = runner.invoke(cli, ['batch', str(tmp_path), str(tmp_path / "output")])
    
    assert result.exit_code == 0
    assert "Found 4 files to process" in result.output
    assert "Processing real.webp..." in result.output
    assert "Processing real.ppm..." in result.output

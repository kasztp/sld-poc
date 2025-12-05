import pytest
from sld_processor.writer import SLDWriter
from sld_processor.models import SLDDiagram, SLDElement, ElementType, BoundingBox

@pytest.fixture
def sample_diagram_json(tmp_path):
    diagram = SLDDiagram(
        filename="test_diagram",
        elements=[
            SLDElement(id="bus_1", type=ElementType.BUS, label="Bus 1", bbox=BoundingBox(x_min=10, y_min=10, x_max=100, y_max=20)),
            SLDElement(id="switch_1", type=ElementType.SWITCH, label="CB 1", bbox=BoundingBox(x_min=40, y_min=30, x_max=60, y_max=50)),
        ],
        connections=[]
    )
    path = tmp_path / "test_diagram.json"
    with open(path, 'w') as f:
        f.write(diagram.model_dump_json())
    return path

def test_writer_mermaid(sample_diagram_json, tmp_path):
    output_path = tmp_path / "output.md"
    SLDWriter.convert(sample_diagram_json, output_path, format="mermaid")
    
    assert output_path.exists()
    content = output_path.read_text()
    assert "```mermaid" in content
    assert "graph TD" in content
    assert 'bus_1["Bus 1"]:::bus' in content
    assert 'switch_1["CB 1"]:::switch' in content
    assert "```" in content

def test_writer_svg(sample_diagram_json, tmp_path):
    output_path = tmp_path / "output.svg"
    SLDWriter.convert(sample_diagram_json, output_path, format="svg")
    
    assert output_path.exists()
    content = output_path.read_text()
    assert "<svg" in content
    assert 'rect x="10" y="10"' in content # Bus
    assert 'rect x="40" y="30"' in content # Switch

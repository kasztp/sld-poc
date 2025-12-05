import click
from pathlib import Path
from .engine import SLDProcessor
from .output import OutputFormatter

@click.group()
def cli():
    """SLD Processing Tool"""
    pass

from .detection import ShapeMatchingDetector
from .visualization import Visualizer
from .input import InputHandler
import cv2

@cli.command()
@click.argument('input_path', type=click.Path(exists=True))
@click.argument('output_dir', type=click.Path())
@click.option('--templates-dir', type=click.Path(exists=True), help='Directory containing symbol templates')
@click.option('--visualize', is_flag=True, help='Generate overlay image with detections')
@click.option('--threshold', type=float, default=0.08, help='Shape matching threshold (lower = stricter, default: 0.08)')
def process(input_path, output_dir, templates_dir, visualize, threshold):
    """Process a single file (Image or PDF)."""
    input_path = Path(input_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    detector = None
    if templates_dir:
        templates_path = Path(templates_dir)
        detector = ShapeMatchingDetector(templates_path, threshold=threshold)
        click.echo(f"Using ShapeMatchingDetector with templates from {templates_path}, threshold={threshold}")
    elif Path("templates").exists() and Path("templates").is_dir():
        templates_path = Path("templates")
        detector = ShapeMatchingDetector(templates_path, threshold=threshold)
        click.echo(f"Using ShapeMatchingDetector with default templates from {templates_path}, threshold={threshold}")

    processor = SLDProcessor(detector=detector)
    click.echo(f"Processing {input_path}...")
    
    try:
        diagrams = processor.process_file(input_path)
        
        # Load images again for visualization if needed (or we could return them from process_file)
        # For simplicity, reloading here.
        if visualize:
            images = InputHandler.load(input_path)
            
        for i, diagram in enumerate(diagrams):
            output_file = output_dir / f"{diagram.filename}.json"
            OutputFormatter.save_to_json(diagram, output_file)
            click.echo(f"Saved output to {output_file}")
            
            if visualize and i < len(images):
                # Get unidentified symbols from detector if available
                unidentified = getattr(processor.detector, 'last_unidentified', [])
                overlay = Visualizer.create_overlay(images[i], diagram, unidentified)
                overlay_path = output_dir / f"{diagram.filename}_overlay.png"
                cv2.imwrite(str(overlay_path), overlay)
                click.echo(f"Saved overlay to {overlay_path}")
                
    except Exception as e:
        click.echo(f"Error processing file: {e}", err=True)

@cli.command()
@click.argument('image_path', type=click.Path(exists=True))
@click.argument('json_path', type=click.Path(exists=True))
@click.argument('output_path', type=click.Path())
def annotate(image_path, json_path, output_path):
    """Create visualization overlay from existing JSON results.
    
    Load an image and its corresponding JSON file, then generate an annotated
    overlay image showing detected elements and connections.
    """
    import json
    from .models import SLDDiagram
    
    image_path = Path(image_path)
    json_path = Path(json_path)
    output_path = Path(output_path)
    
    try:
        # Load image
        images = InputHandler.load(image_path)
        if not images:
            click.echo(f"Error: Could not load image from {image_path}", err=True)
            return
        image = images[0]
        
        # Load JSON
        with open(json_path, 'r') as f:
            diagram_data = json.load(f)
        diagram = SLDDiagram(**diagram_data)
        
        # Create overlay
        overlay = Visualizer.create_overlay(image, diagram, unidentified_symbols=[])
        
        # Ensure output directory exists
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Save overlay
        cv2.imwrite(str(output_path), overlay)
        click.echo(f"Saved annotated overlay to {output_path}")
        
    except Exception as e:
        click.echo(f"Error creating annotation: {e}", err=True)
        import traceback
        traceback.print_exc()


@cli.command()
@click.argument('input_dir', type=click.Path(exists=True))
@click.argument('output_dir', type=click.Path())
@click.option('--templates-dir', type=click.Path(exists=True), help='Directory containing symbol templates')
@click.option('--visualize', is_flag=True, help='Generate overlay image with detections')
@click.option('--threshold', type=float, default=0.08, help='Shape matching threshold (lower = stricter, default: 0.08)')
def batch(input_dir, output_dir, templates_dir, visualize, threshold):
    """Batch process all supported files in a directory."""
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    detector = None
    if templates_dir:
        templates_path = Path(templates_dir)
        detector = ShapeMatchingDetector(templates_path, threshold=threshold)
        click.echo(f"Using ShapeMatchingDetector with templates from {templates_path}, threshold={threshold}")
    elif Path("templates").exists() and Path("templates").is_dir():
        templates_path = Path("templates")
        detector = ShapeMatchingDetector(templates_path, threshold=threshold)
        click.echo(f"Using ShapeMatchingDetector with default templates from {templates_path}, threshold={threshold}")

    processor = SLDProcessor(detector=detector)
    supported_extensions = {'.jpg', '.jpeg', '.png', '.heif', '.pdf', '.webp', '.ppm'}
    
    files = [f for f in input_dir.iterdir() if f.suffix.lower() in supported_extensions]
    click.echo(f"Found {len(files)} files to process.")

    for file_path in files:
        click.echo(f"Processing {file_path.name}...")
        try:
            diagrams = processor.process_file(file_path)
            
            if visualize:
                images = InputHandler.load(file_path)
                
            for i, diagram in enumerate(diagrams):
                output_file = output_dir / f"{diagram.filename}.json"
                OutputFormatter.save_to_json(diagram, output_file)
                
                if visualize and i < len(images):
                    # Get unidentified symbols from detector if available
                    unidentified = getattr(processor.detector, 'last_unidentified', [])
                    overlay = Visualizer.create_overlay(images[i], diagram, unidentified)
                    overlay_path = output_dir / f"{diagram.filename}_overlay.png"
                    cv2.imwrite(str(overlay_path), overlay)
                    click.echo(f"Saved overlay to {overlay_path}")
                    
        except Exception as e:
            click.echo(f"Error processing {file_path.name}: {e}", err=True)

if __name__ == '__main__':
    cli()

@click.group()
def cli_writer():
    """SLD Writer Tool"""
    pass

@cli_writer.command()
@click.argument('input_file', type=click.Path(exists=True))
@click.argument('output_file', type=click.Path())
@click.option('--format', type=click.Choice(['mermaid', 'svg']), default='mermaid', help='Output format')
def convert(input_file, output_file, format):
    """Convert SLD JSON to Mermaid or SVG."""
    from .writer import SLDWriter
    input_path = Path(input_file)
    output_path = Path(output_file)
    
    # If output is a directory, infer filename
    if output_path.is_dir():
        suffix = ".md" if format == "mermaid" else ".svg"
        output_path = output_path / (input_path.stem + suffix)
    
    # Ensure parent dir exists
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    try:
        SLDWriter.convert(input_path, output_path, format)
        click.echo(f"Successfully converted {input_path} to {output_path}")
    except Exception as e:
        click.echo(f"Error converting file: {e}", err=True)


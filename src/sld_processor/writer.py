import json
from pathlib import Path
from typing import List, Dict, Any
from .models import SLDDiagram, ElementType

class MermaidGenerator:
    @staticmethod
    def generate(diagram: SLDDiagram) -> str:
        """
        Generate a Mermaid flowchart from an SLDDiagram.
        """
        lines = ["graph TD"]
        
        # Define styles
        lines.append("    classDef bus fill:#000,stroke:#000,stroke-width:4px,height:4px;")
        lines.append("    classDef switch fill:#fff,stroke:#000,stroke-width:2px;")
        lines.append("    classDef transformer fill:#fff,stroke:#000,stroke-width:2px,shape:circle;")
        lines.append("    classDef load fill:#fff,stroke:#000,stroke-width:2px;")
        
        # Add nodes
        for elem in diagram.elements:
            label = elem.label or elem.id
            # Sanitize label for mermaid
            label = label.replace('"', '').replace('(', '').replace(')', '')
            
            if elem.type == ElementType.BUS:
                # Bus is often just a bar, represented as a node here
                lines.append(f'    {elem.id}["{label}"]:::bus')
            elif elem.type == ElementType.SWITCH:
                lines.append(f'    {elem.id}["{label}"]:::switch')
            elif elem.type in [ElementType.TRANSFORMER_2W, ElementType.TRANSFORMER_3W]:
                lines.append(f'    {elem.id}(("{label}")):::transformer')
            elif elem.type == ElementType.LOAD:
                lines.append(f'    {elem.id}["{label}"]:::load')
            else:
                lines.append(f'    {elem.id}["{label}"]')

        # Add connections
        # If we have explicit connections in the diagram, use them.
        # If not (which is the case for the current heuristic detector), 
        # we can't generate links unless we infer them.
        # For now, let's assume connections might be populated or we just list nodes.
        for conn in diagram.connections:
            lines.append(f"    {conn.source_id} --- {conn.target_id}")
            
        return "```mermaid\n" + "\n".join(lines) + "\n```"

class SVGGenerator:
    @staticmethod
    def generate(diagram: SLDDiagram) -> str:
        """
        Generate a simple SVG representation from an SLDDiagram.
        """
        # Determine canvas size
        max_x, max_y = 0, 0
        for elem in diagram.elements:
            if elem.bbox:
                max_x = max(max_x, elem.bbox.x_max)
                max_y = max(max_y, elem.bbox.y_max)
        
        width = max_x + 50
        height = max_y + 50
        
        svg_lines = [f'<svg width="{width}" height="{height}" xmlns="http://www.w3.org/2000/svg">']
        svg_lines.append('<style>.text { font-family: sans-serif; font-size: 12px; }</style>')
        
        for elem in diagram.elements:
            if not elem.bbox:
                continue
                
            x = elem.bbox.x_min
            y = elem.bbox.y_min
            w = elem.bbox.x_max - elem.bbox.x_min
            h = elem.bbox.y_max - elem.bbox.y_min
            cx = x + w / 2
            cy = y + h / 2
            
            label = elem.label or elem.id
            
            if elem.type == ElementType.BUS:
                svg_lines.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="black" />')
            elif elem.type == ElementType.SWITCH:
                svg_lines.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="none" stroke="black" stroke-width="2" />')
                # Draw X or diagonal for switch? Keep simple box for now
            elif elem.type in [ElementType.TRANSFORMER_2W, ElementType.TRANSFORMER_3W]:
                r = min(w, h) / 2
                svg_lines.append(f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="none" stroke="black" stroke-width="2" />')
                # Overlapping circles for transformer?
                svg_lines.append(f'<circle cx="{cx}" cy="{cy+r}" r="{r}" fill="none" stroke="black" stroke-width="2" />')
            else:
                svg_lines.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="none" stroke="gray" stroke-dasharray="4" />')
            
            # Text
            svg_lines.append(f'<text x="{x}" y="{y-5}" class="text">{label}</text>')

        # Connections would go here if we had coordinates for them
        
        svg_lines.append('</svg>')
        return "\n".join(svg_lines)

class SLDWriter:
    @staticmethod
    def convert(input_path: Path, output_path: Path, format: str = "mermaid"):
        with open(input_path, 'r') as f:
            data = json.load(f)
            # Reconstruct SLDDiagram from dict
            # We need to handle the fact that elements are polymorphic
            # Pydantic's model_validate might need a discriminator or we just parse as generic SLDElement first
            # Ideally, we should use the adapter or parse_obj_as if we had it, 
            # but let's try basic model_validate with the base class which might lose specific fields 
            # unless we use TypeAdapter.
            # For generation, we mostly need type, id, label, bbox.
            
            # Simple reconstruction:
            diagram = SLDDiagram(**data) 
            
        if format == "mermaid":
            content = MermaidGenerator.generate(diagram)
        elif format == "svg":
            content = SVGGenerator.generate(diagram)
        else:
            raise ValueError(f"Unknown format: {format}")
            
        with open(output_path, 'w') as f:
            f.write(content)

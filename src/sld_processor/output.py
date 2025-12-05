import json
from pathlib import Path
from .models import SLDDiagram

class OutputFormatter:
    @staticmethod
    def save_to_json(diagram: SLDDiagram, path: Path, indent: int = 2):
        """
        Save the SLDDiagram to a JSON file.
        """
        with open(path, 'w') as f:
            f.write(diagram.model_dump_json(indent=indent))

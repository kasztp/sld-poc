# SLD Processor

A Python-based tool for processing Single Line Diagrams (SLD) from images and PDFs. This tool extracts diagram elements (buses, switches, transformers, etc.), text annotations, and connections, exporting them to a standardized JSON format.

## Features

- **Multi-format Support**: Processes `.jpg`, `.png`, `.heif`, and `.pdf` files.
- **Symbol Detection**: Heuristic-based detection of common electrical symbols (Switches, Buses, Transformers).
- **Text Extraction**: Integrated OCR using `easyocr` to extract and associate text with symbols.
- **Standardized Output**: Exports data to a structured JSON format inspired by `pandapower` models.
- **Batch Processing**: Process individual files or entire directories.

## Installation

### Prerequisites

- Python 3.13+
- [uv](https://github.com/astral-sh/uv) (recommended for dependency management)
- **Poppler**: Required for PDF processing.
    - macOS: `brew install poppler`
    - Ubuntu: `sudo apt-get install poppler-utils`

### Setup

1.  Clone the repository:
    ```bash
    git clone <repository-url>
    cd sld-poc
    ```

2.  Install dependencies:
    ```bash
    uv sync
    ```

## Usage

The tool provides a Command Line Interface (CLI) for easy interaction.

### Process a Single File

To process a single image or PDF file:

```bash
uv run sld-reader process <path/to/input_file> <path/to/output_directory>
```

**Example:**
```bash
uv run sld-reader process data/sample_sld.png output/
```

### Batch Process a Directory

To process all supported files in a directory:

```bash
uv run sld-reader batch <path/to/input_directory> <path/to/output_directory>
```

**Example:**
```bash
uv run sld-reader batch data/raw_diagrams/ output/json_results/
```

### Convert to Visual Formats

To convert the generated JSON to Mermaid or SVG:

```bash
uv run sld-writer convert <path/to/input.json> <path/to/output_file_or_dir> --format [mermaid|svg]
```

**Example:**
```bash
# Generate Mermaid flowchart
uv run sld-writer convert output/sample.json output/sample.mmd --format mermaid

# Generate SVG
uv run sld-writer convert output/sample.json output/sample.svg --format svg
```

## Output Format

The output is a JSON file containing a list of elements and connections.

```json
{
  "filename": "sample_sld.png_page_0",
  "elements": [
    {
      "id": "switch_0",
      "type": "switch",
      "bbox": { "x_min": 100, "y_min": 100, "x_max": 150, "y_max": 150 },
      "confidence": 0.85,
      "annotations": [
        { "text": "CB-1", "confidence": 0.99 }
      ]
    }
  ],
  "connections": []
}
```

## Development

### Running Tests

To run the test suite:

```bash
PYTHONPATH=src uv run pytest
```

### Project Structure

- `src/sld_processor/`: Source code.
    - `models.py`: Pydantic data models.
    - `input.py`: Image and PDF loading logic.
    - `preprocessing.py`: Image cleanup utilities.
    - `detection.py`: Symbol detection logic.
    - `ocr.py`: Text extraction wrapper.
    - `engine.py`: Main processing pipeline.
    - `cli.py`: Command-line entry point.
- `tests/`: Automated tests.

## Attribution

The symbol templates used in this project are provided by [Radica Software](https://symbols.radicasoftware.com/).
https://symbols.radicasoftware.com/229/single-line-symbols - The terms used in the JSON output are based on this list.
They are used for symbol detection and are not part of the project.
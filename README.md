# PDF Alt Text Generator

**CSU Accessibility Tool** — Automatically generate detailed, WCAG 2.2 compliant alt text for every image in a PDF using AI vision models.

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![Flask](https://img.shields.io/badge/Flask-3.x-green)
![Ollama](https://img.shields.io/badge/Ollama-moondream-purple)

---

## What It Does

1. **Upload a PDF** → extracts every embedded image
2. **AI describes each image** → using Ollama's vision model (moondream) with a detailed accessibility prompt
3. **Embeds alt text into the PDF** → creates a structure tree with proper `Alt` attributes
4. **Download the accessible PDF** → ready for screen readers and WCAG compliance

---

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    Browser (Frontend)                   │
│  ┌──────────┐  ┌──────────────┐  ┌───────────────────┐  │
│  │  Upload  │  │  Processing  │  │     Results +     │  │
│  │ Drop Zone│  │  SSE Stream  │  │   History View    │  │
│  └────┬─────┘  └──────┬───────┘  └────────┬──────────┘  │
└───────┼───────────────┼───────────────────┼─────────────┘
        │               │                   │
        ▼               ▼                   ▼
┌─────────────────────────────────────────────────────────┐
│                   Flask Backend (app.py)                │
│                                                         │
│  POST /upload-stream ──► SSE event stream               │
│    │                                                    │
│    ├─ extract_images_from_pdf()                         │
│    │    └─ PyMuPDF: extract images, filter decorative   │
│    │                                                    │
│    ├─ generate_alt_text()  ◄──────────────────────┐     │
│    │    └─ HTTP POST to Ollama ──────────────────►│     │
│    │                                              │     │
│    ├─ create_accessible_pdf()                     │     │
│    │    └─ Embed alt text into PDF structure tree │     │
│    │                                              │     │
│    └─ save_job_metadata()                         │     │
│         └─ Persist results for 7-day history      │     │
│                                                   │     │
│  GET /history ──► List recent jobs                │     │
│  GET /job/<id> ──► Load past results              │     │
│  GET /download-pdf/<id> ──► Serve accessible PDF  │     │
└────────────────────────────────────────────┬─────────-──┘
                                             │
                                             ▼
                                   ┌─────────────────┐
                                   │     Ollama      │
                                   │   (localhost:   │
                                   │     11434)      │
                                   │                 │
                                   │  moondream model│
                                   │  (~1.7GB RAM)   │
                                   └─────────────────┘
```

### Request Flow

1. **Upload** → `POST /upload-stream` receives the PDF
2. **Extract** → `PyMuPDF` pulls every embedded image, sorts by page/position
3. **Filter** → Decorative images (solid colors, tiny images) are skipped
4. **Describe** → Each image is base64-encoded and sent to Ollama's `/api/generate` endpoint with an accessibility-focused prompt
5. **Stream** → Results are streamed back to the browser via **Server-Sent Events (SSE)** as each image completes
6. **Embed** → Alt text is written into the PDF's structure tree (`/StructTreeRoot`) as `Alt` attributes on `/Figure` elements
7. **Save** → Job metadata persisted to `uploads/<job_id>/metadata.json` for history

---

## Project Structure

```
alt-tool/
├── app.py                 # Flask backend — all routes, image processing, Ollama integration
├── requirements.txt       # Python dependencies (5 packages)
├── templates/
│   └── index.html         # Single-page frontend — CSS, HTML, and JS all-in-one
└── uploads/               # Runtime: job directories with images + metadata
    └── <job_id>/
        ├── metadata.json  # Job results (filename, images, alt texts, timestamps)
        ├── page3_img1.jpeg
        ├── page3_img2.png
        ├── original.pdf
        └── accessible.pdf # PDF with alt text embedded
```

---

## Setup

### Prerequisites

- **Python 3.10+**
- **Ollama** — local AI model runner

### 1. Install Ollama & Pull the Vision Model

```bash
# macOS
brew install ollama

# Start Ollama service
ollama serve &

# Pull the vision model (~1.7GB)
ollama pull moondream
```

### 2. Install Python Dependencies

```bash
python -m venv alt
source alt/bin/activate
pip install -r requirements.txt
```

### 3. Run

```bash
python app.py
```

Open **http://localhost:5001** in your browser.

---

## Configuration

| Environment Variable | Default                   | Description                          |
|---------------------|---------------------------|--------------------------------------|
| `OLLAMA_URL`        | `http://localhost:11434`  | Ollama API endpoint                  |
| `OLLAMA_MODEL`      | `moondream`               | Vision model to use for descriptions |

### Using a Different Model

You can swap the vision model without changing code:

```bash
# Use a larger, more detailed model (needs 8GB+ RAM)
ollama pull llava:7b
OLLAMA_MODEL=llava:7b python app.py

# Use the most capable model (needs 16GB+ RAM)
ollama pull llama3.2-vision
OLLAMA_MODEL=llama3.2-vision python app.py
```

---

## Key Components

### Alt Text Generation (`generate_alt_text`)

Sends each extracted image to Ollama with a carefully crafted prompt that asks for:
- All visible text and labels
- Diagram/chart structure and meaning
- Colors, people, objects
- Spatial layout and relationships

The response is post-processed for WCAG compliance (proper capitalization, period ending, removal of generic prefixes like "Image of").

### PDF Accessibility (`create_accessible_pdf`)

Embeds alt text directly into the PDF's internal structure using PyMuPDF's xref manipulation:
- Creates or updates the `/StructTreeRoot`
- Adds `/Figure` elements with `/Alt` strings for each image
- The resulting PDF is compatible with screen readers (JAWS, NVDA, VoiceOver)

### Job History

- Each completed job is saved with a `metadata.json` containing all results
- Jobs are retained for **7 days** (configurable via `JOB_RETENTION_DAYS`)
- The "Recent Documents" section lets users revisit past results and re-download PDFs
- Old jobs are automatically cleaned up on server startup

### SSE Streaming

Processing updates are streamed in real-time via Server-Sent Events:
- `extracting` → PDF image extraction started
- `processing` → Individual image processing with progress percentage
- `image` → Completed image with alt text (displayed immediately)
- `embedding` → Alt text being written into PDF
- `complete` → All done, download available

---

## Dependencies

| Package    | Purpose                                    |
|------------|--------------------------------------------|
| `flask`    | Web framework and HTTP routing             |
| `pymupdf`  | PDF parsing, image extraction, alt text embedding |
| `Pillow`   | Image format handling and decorative detection |
| `numpy`    | Image pixel analysis for decorative filtering |
| `requests` | HTTP communication with Ollama API         |

**External:** [Ollama](https://ollama.com) — runs the AI vision model locally.

---

## API Endpoints

| Method | Route                  | Description                          |
|--------|------------------------|--------------------------------------|
| GET    | `/`                    | Main page                            |
| POST   | `/upload-stream`       | Upload PDF, returns SSE stream       |
| GET    | `/images/<job>/<file>` | Serve extracted image                |
| GET    | `/download-pdf/<job>`  | Download accessible PDF              |
| POST   | `/regenerate-pdf`      | Re-embed alt text after manual edits |
| GET    | `/history`             | List recent jobs (JSON)              |
| GET    | `/job/<job_id>`        | Get full job details (JSON)          |

---

## License

Internal CSU tool. All rights reserved.

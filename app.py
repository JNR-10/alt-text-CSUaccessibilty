"""
PDF Alt Text Generator — CSU Accessibility Tool
v4: Ollama vision models, decorative filtering, PDF alt text embedding, job history
"""
import os, uuid, json, shutil, gc, time, base64
from datetime import datetime, timedelta
import numpy as np
import fitz  # PyMuPDF
from PIL import Image
from flask import Flask, request, jsonify, render_template, send_from_directory, Response
import requests as http_requests

app = Flask(__name__)
UPLOAD_FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["MAX_CONTENT_LENGTH"] = None

JOB_RETENTION_DAYS = 7

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "moondream")

_ALT_PROMPT = (
    "You are an accessibility expert generating alt text for a PDF document. "
    "Describe this image in thorough detail for someone who cannot see it. "
    "Include ALL visible text, labels, arrows, annotations, colors, people, "
    "objects, diagrams, charts, graphs, and spatial layout. "
    "If this is a diagram or figure, describe its structure and what it illustrates. "
    "If there is text in the image, transcribe it. Be specific and comprehensive. "
    "Output ONLY the description, no preamble."
)


def _ollama_available():
    """Check if Ollama is running."""
    try:
        r = http_requests.get(f"{OLLAMA_URL}/api/tags", timeout=2)
        return r.status_code == 200
    except Exception:
        return False


def _generate_with_ollama(image_path):
    """Generate alt text using Ollama vision model."""
    with open(image_path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("utf-8")

    resp = http_requests.post(
        f"{OLLAMA_URL}/api/generate",
        json={
            "model": OLLAMA_MODEL,
            "prompt": _ALT_PROMPT,
            "images": [b64],
            "stream": False,
            "options": {"num_predict": 1024},
        },
        timeout=120,
    )
    resp.raise_for_status()
    return resp.json().get("response", "").strip()

import hashlib

MIN_IMAGE_DIM = 50       # skip images smaller than 50px on either side
MIN_ASPECT_RATIO = 0.05  # skip extreme strips (1×500, etc.)
MAX_ASPECT_RATIO = 20.0


def _is_decorative(image_path):
    """Check if image is decorative using multiple heuristics."""
    try:
        img = Image.open(image_path).convert("RGB")
        small = img.resize((64, 64))
        arr = np.array(small, dtype=np.float32)

        # 1. Near-solid color (very low variation)
        if arr.std() < 8:
            return True

        # 2. Very low color entropy (gradients, simple fills)
        quantized = (arr // 8).astype(np.uint8)
        flat = quantized.reshape(-1, 3)
        unique = len(set(map(tuple, flat)))
        if unique < 10:
            return True

        return False
    except Exception:
        return False


def _content_hash(image_bytes):
    """SHA-256 hash of image bytes for deduplication."""
    return hashlib.sha256(image_bytes).hexdigest()


def extract_images_from_pdf(pdf_path, job_dir):
    """Extract meaningful images from PDF with robust filtering."""
    doc = fitz.open(pdf_path)
    results = []
    global_index = 0
    seen_xrefs = set()       # deduplicate by PDF object reference
    seen_hashes = set()      # deduplicate by pixel content

    # Pre-collect all SMask/Mask xrefs to skip transparency layers
    mask_xrefs = set()
    for page_num in range(len(doc)):
        for img_info in doc.load_page(page_num).get_images(full=True):
            smask = img_info[1]  # SMask xref (0 if none)
            if smask:
                mask_xrefs.add(smask)

    for page_num in range(len(doc)):
        page = doc.load_page(page_num)
        image_list = page.get_images(full=True)
        images_with_pos = []
        for img_info in image_list:
            xref = img_info[0]

            # Skip already-seen xrefs and mask/transparency layers
            if xref in seen_xrefs or xref in mask_xrefs:
                continue
            seen_xrefs.add(xref)

            try:
                rects = page.get_image_rects(xref)
                pos = (rects[0].y0, rects[0].x0) if rects else (0, 0)
            except Exception:
                pos = (0, 0)
            images_with_pos.append((img_info, pos))

        images_with_pos.sort(key=lambda x: x[1])
        kept_index = 0

        for img_info, pos in images_with_pos:
            xref = img_info[0]
            try:
                base_image = doc.extract_image(xref)
            except Exception:
                continue
            image_bytes = base_image["image"]
            image_ext = base_image.get("ext", "png")
            w = base_image.get("width", 0)
            h = base_image.get("height", 0)

            # --- Size filter ---
            if w < MIN_IMAGE_DIM or h < MIN_IMAGE_DIM:
                continue

            # --- Aspect ratio filter (skip extreme strips) ---
            ratio = w / h if h > 0 else 0
            if ratio < MIN_ASPECT_RATIO or ratio > MAX_ASPECT_RATIO:
                continue

            # --- Content deduplication ---
            img_hash = _content_hash(image_bytes)
            if img_hash in seen_hashes:
                continue
            seen_hashes.add(img_hash)

            global_index += 1
            kept_index += 1
            filename = f"page{page_num+1}_img{kept_index}.{image_ext}"
            filepath = os.path.join(job_dir, filename)
            with open(filepath, "wb") as f:
                f.write(image_bytes)

            # --- Decorative image filter ---
            if _is_decorative(filepath):
                os.remove(filepath)
                continue

            results.append({
                "id": f"page{page_num+1}_img{kept_index}",
                "page": page_num + 1, "index": kept_index,
                "global_index": global_index,
                "width": w, "height": h,
                "filename": filename, "ext": image_ext,
            })
    doc.close()
    return results


def save_job_metadata(job_id, job_dir, filename, total_pages, images):
    """Persist job results to metadata.json for history retrieval."""
    meta = {
        "job_id": job_id,
        "filename": filename,
        "total_pages": total_pages,
        "total_images": len(images),
        "created_at": datetime.now().isoformat(),
        "images": images,
    }
    with open(os.path.join(job_dir, "metadata.json"), "w") as f:
        json.dump(meta, f, indent=2)


def cleanup_old_jobs():
    """Remove job directories older than JOB_RETENTION_DAYS."""
    cutoff = datetime.now() - timedelta(days=JOB_RETENTION_DAYS)
    if not os.path.exists(UPLOAD_FOLDER):
        return
    for name in os.listdir(UPLOAD_FOLDER):
        job_dir = os.path.join(UPLOAD_FOLDER, name)
        if not os.path.isdir(job_dir):
            continue
        meta_path = os.path.join(job_dir, "metadata.json")
        try:
            if os.path.exists(meta_path):
                with open(meta_path) as f:
                    meta = json.load(f)
                created = datetime.fromisoformat(meta["created_at"])
                if created < cutoff:
                    shutil.rmtree(job_dir, ignore_errors=True)
                    print(f"[cleanup] Removed expired job {name}")
            else:
                mtime = datetime.fromtimestamp(os.path.getmtime(job_dir))
                if mtime < cutoff:
                    shutil.rmtree(job_dir, ignore_errors=True)
        except Exception:
            continue


def generate_alt_text(image_path):
    """Generate detailed alt text using Ollama vision model."""
    if not _ollama_available():
        print("[error] Ollama is not running. Start it with: ollama serve")
        return "Alt text unavailable — Ollama is not running."

    try:
        caption = _generate_with_ollama(image_path)
    except Exception as e:
        print(f"[alt-text] Error: {e}")
        return "Image description unavailable."

    # Post-process for WCAG compliance
    caption = caption.strip(' ".')
    if caption:
        caption = caption[0].upper() + caption[1:]
    if caption and not caption.endswith("."):
        caption += "."
    for pfx in ["Image of ", "Picture of ", "Photo of ", "An image of ",
                 "The image shows ", "The image depicts ", "This image shows "]:
        if caption.startswith(pfx):
            rest = caption[len(pfx):]
            caption = rest[0].upper() + rest[1:] if rest else caption
    return caption


# ---------------------------------------------------------------------------
# PDF alt-text embedding
# ---------------------------------------------------------------------------
def create_accessible_pdf(original_path, output_path, images_data):
    """Embed alt text into PDF structure tree using PyMuPDF xref manipulation."""
    try:
        doc = fitz.open(original_path)
        cat = doc.pdf_catalog()

        # Check for existing StructTreeRoot
        str_ref = doc.xref_get_key(cat, "StructTreeRoot")
        if str_ref[0] != "null":
            _update_existing_struct(doc, str_ref, images_data)
        else:
            _create_struct_tree(doc, cat, images_data)

        doc.save(output_path)
        doc.close()
        return True
    except Exception as e:
        print(f"[pdf] Alt text embedding failed: {e}")
        # Fallback: just copy original
        try:
            shutil.copy2(original_path, output_path)
        except Exception:
            pass
        return False


def _update_existing_struct(doc, str_ref, images_data):
    """Update existing /Figure elements with alt text."""
    # Parse xref number from reference like "12 0 R"
    ref_str = str_ref[1].strip()
    if ref_str.endswith("R"):
        root_xref = int(ref_str.split()[0])
    else:
        return

    # Group alts by page
    page_alts = {}
    for img in images_data:
        pg = img["page"]
        if pg not in page_alts:
            page_alts[pg] = []
        page_alts[pg].append(img["alt_text"])

    # Search all xrefs for Figure struct elements and set /Alt
    for xref in range(1, doc.xref_length()):
        try:
            s_val = doc.xref_get_key(xref, "S")
            if s_val[0] == "name" and s_val[1] == "/Figure":
                pg_val = doc.xref_get_key(xref, "Pg")
                if pg_val[0] != "null":
                    pg_xref = int(pg_val[1].split()[0])
                    for pg_num in range(len(doc)):
                        page = doc[pg_num]
                        if page.xref == pg_xref:
                            pg_key = pg_num + 1
                            if pg_key in page_alts and page_alts[pg_key]:
                                alt = page_alts[pg_key].pop(0)
                                doc.xref_set_key(xref, "Alt", fitz.get_pdf_str(alt))
                            break
        except Exception:
            continue

    # For any remaining unmatched images, create new Figure elements
    remaining = []
    for pg, alts in page_alts.items():
        for alt in alts:
            remaining.append({"page": pg, "alt_text": alt})
    if remaining:
        _add_figure_elements(doc, root_xref, remaining)


def _create_struct_tree(doc, cat, images_data):
    """Create a new structure tree with Figure elements for all images."""
    # Create StructTreeRoot
    root_xref = doc.get_new_xref()
    doc.update_object(root_xref, "<<\n/Type /StructTreeRoot\n/K []\n>>")
    doc.xref_set_key(cat, "StructTreeRoot", f"{root_xref} 0 R")

    # Mark as tagged
    mi_xref = doc.get_new_xref()
    doc.update_object(mi_xref, "<<\n/Marked true\n>>")
    doc.xref_set_key(cat, "MarkInfo", f"{mi_xref} 0 R")

    _add_figure_elements(doc, root_xref, images_data)


def _add_figure_elements(doc, root_xref, images_data):
    """Add /Figure structure elements with /Alt text."""
    k_refs = []
    for img in images_data:
        pg_num = img["page"] - 1
        if pg_num >= len(doc):
            continue
        page = doc[pg_num]
        alt_str = fitz.get_pdf_str(img["alt_text"])
        fig_xref = doc.get_new_xref()
        obj = (
            f"<<\n/Type /StructElem\n/S /Figure\n"
            f"/P {root_xref} 0 R\n"
            f"/Pg {page.xref} 0 R\n"
            f"/Alt {alt_str}\n>>"
        )
        doc.update_object(fig_xref, obj)
        k_refs.append(f"{fig_xref} 0 R")

    if k_refs:
        # Read existing K array and append
        k_val = doc.xref_get_key(root_xref, "K")
        if k_val[0] == "array":
            existing = k_val[1].strip("[]").strip()
            all_refs = (existing + " " + " ".join(k_refs)).strip()
        else:
            all_refs = " ".join(k_refs)
        doc.xref_set_key(root_xref, "K", f"[{all_refs}]")


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/upload", methods=["POST"])
def upload():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400
    file = request.files["file"]
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        return jsonify({"error": "Please upload a PDF file"}), 400

    job_id = uuid.uuid4().hex[:12]
    job_dir = os.path.join(UPLOAD_FOLDER, job_id)
    os.makedirs(job_dir, exist_ok=True)
    pdf_path = os.path.join(job_dir, "original.pdf")
    file.save(pdf_path)

    try:
        images = extract_images_from_pdf(pdf_path, job_dir)
    except Exception as e:
        shutil.rmtree(job_dir, ignore_errors=True)
        return jsonify({"error": f"Extraction failed: {e}"}), 500

    if not images:
        return jsonify({"filename": file.filename, "total_pages": 0, "total_images": 0, "images": []})

    for img in images:
        img["alt_text"] = generate_alt_text(os.path.join(job_dir, img["filename"]))
        img["image_url"] = f"/images/{job_id}/{img['filename']}"

    total_pages = max(i["page"] for i in images)

    # Create accessible PDF
    accessible_path = os.path.join(job_dir, "accessible.pdf")
    create_accessible_pdf(pdf_path, accessible_path, images)

    # Save metadata for history
    save_job_metadata(job_id, job_dir, file.filename, total_pages, images)

    gc.collect()
    return jsonify({
        "filename": file.filename, "job_id": job_id,
        "total_pages": total_pages, "total_images": len(images),
        "images": images,
    })


@app.route("/images/<job_id>/<filename>")
def serve_image(job_id, filename):
    return send_from_directory(os.path.join(UPLOAD_FOLDER, job_id), filename)


@app.route("/download-pdf/<job_id>")
def download_pdf(job_id):
    job_dir = os.path.join(UPLOAD_FOLDER, job_id)
    pdf_path = os.path.join(job_dir, "accessible.pdf")
    if not os.path.exists(pdf_path):
        return jsonify({"error": "PDF not found"}), 404
    return send_from_directory(job_dir, "accessible.pdf", as_attachment=True,
                               download_name="accessible_document.pdf")


@app.route("/regenerate-pdf", methods=["POST"])
def regenerate_pdf():
    """Regenerate accessible PDF with user-edited alt texts."""
    data = request.json
    job_id = data.get("job_id")
    images = data.get("images", [])
    job_dir = os.path.join(UPLOAD_FOLDER, job_id)
    original = os.path.join(job_dir, "original.pdf")
    output = os.path.join(job_dir, "accessible.pdf")
    if not os.path.exists(original):
        return jsonify({"error": "Original PDF not found"}), 404
    create_accessible_pdf(original, output, images)
    return jsonify({"success": True, "download_url": f"/download-pdf/{job_id}"})


# --- SSE streaming endpoint ---
@app.route("/upload-stream", methods=["POST"])
def upload_stream():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400
    file = request.files["file"]
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        return jsonify({"error": "Please upload a PDF file"}), 400

    job_id = uuid.uuid4().hex[:12]
    job_dir = os.path.join(UPLOAD_FOLDER, job_id)
    os.makedirs(job_dir, exist_ok=True)
    pdf_path = os.path.join(job_dir, "original.pdf")
    file.save(pdf_path)
    original_filename = file.filename

    def generate():
        try:
            images = extract_images_from_pdf(pdf_path, job_dir)
        except Exception as e:
            shutil.rmtree(job_dir, ignore_errors=True)
            yield f"data: {json.dumps({'type':'error','message':str(e)})}\n\n"
            return

        total = len(images)
        total_pages = max(i["page"] for i in images) if images else 0
        yield f"data: {json.dumps({'type':'extraction_done','total_images':total,'total_pages':total_pages})}\n\n"

        if total == 0:
            yield f"data: {json.dumps({'type':'complete','filename':original_filename,'job_id':job_id,'total_pages':0,'total_images':0,'images':[]})}\n\n"
            return

        for i, img in enumerate(images):
            img["alt_text"] = generate_alt_text(os.path.join(job_dir, img["filename"]))
            img["image_url"] = f"/images/{job_id}/{img['filename']}"
            yield f"data: {json.dumps({'type':'progress','current':i+1,'total':total,'image':img})}\n\n"

        # Create accessible PDF
        accessible_path = os.path.join(job_dir, "accessible.pdf")
        create_accessible_pdf(pdf_path, accessible_path, images)

        # Save metadata for history
        save_job_metadata(job_id, job_dir, original_filename, total_pages, images)

        gc.collect()

        yield f"data: {json.dumps({'type':'complete','filename':original_filename,'job_id':job_id,'total_pages':total_pages,'total_images':total,'images':images})}\n\n"

    return Response(generate(), mimetype="text/event-stream")


@app.route("/history")
def history():
    """Return list of past jobs (most recent first)."""
    jobs = []
    if not os.path.exists(UPLOAD_FOLDER):
        return jsonify([])
    for name in os.listdir(UPLOAD_FOLDER):
        meta_path = os.path.join(UPLOAD_FOLDER, name, "metadata.json")
        if os.path.exists(meta_path):
            try:
                with open(meta_path) as f:
                    meta = json.load(f)
                jobs.append({
                    "job_id": meta["job_id"],
                    "filename": meta["filename"],
                    "total_pages": meta["total_pages"],
                    "total_images": meta["total_images"],
                    "created_at": meta["created_at"],
                })
            except Exception:
                continue
    jobs.sort(key=lambda j: j["created_at"], reverse=True)
    return jsonify(jobs)


@app.route("/job/<job_id>")
def get_job(job_id):
    """Retrieve full results for a past job."""
    meta_path = os.path.join(UPLOAD_FOLDER, job_id, "metadata.json")
    if not os.path.exists(meta_path):
        return jsonify({"error": "Job not found or expired"}), 404
    with open(meta_path) as f:
        meta = json.load(f)
    # Re-populate image URLs
    for img in meta.get("images", []):
        img["image_url"] = f"/images/{job_id}/{img['filename']}"
    return jsonify(meta)


@app.route("/job/<job_id>", methods=["DELETE"])
def delete_job(job_id):
    """Delete a job and its files."""
    job_dir = os.path.join(UPLOAD_FOLDER, job_id)
    if not os.path.isdir(job_dir):
        return jsonify({"error": "Job not found"}), 404
    shutil.rmtree(job_dir, ignore_errors=True)
    return jsonify({"ok": True})


if __name__ == "__main__":
    cleanup_old_jobs()
    app.run(debug=False, host="0.0.0.0", port=5001)

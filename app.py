import os
import io
import base64
import itertools
from flask import Flask, request, render_template, jsonify
from PIL import Image
import imagehash
import torch
import clip
import numpy as np

app = Flask(__name__)

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Loading CLIP model... (first run downloads ~350MB)")
model, preprocess = clip.load("ViT-B/32", device=device)
print("CLIP model loaded.")

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".gif", ".bmp", ".webp", ".tiff"}


def get_phash(img):
    return imagehash.phash(img)


def get_embedding(img):
    img_t = preprocess(img.convert("RGB")).unsqueeze(0).to(device)
    with torch.no_grad():
        emb = model.encode_image(img_t)
        emb = emb / emb.norm(dim=-1, keepdim=True)
    return emb.cpu().numpy()[0]


def img_to_thumb_b64(img, size=160):
    img2 = img.copy()
    img2.thumbnail((size, size))
    buf = io.BytesIO()
    img2.convert("RGB").save(buf, format="JPEG", quality=80)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


@app.route('/', methods=['GET'])
def index():
    return render_template('index.html')


@app.route('/scan', methods=['POST'])
def scan():
    data = request.get_json(force=True)
    folder = data.get('folder', '').strip().strip('"')

    if not folder or not os.path.isdir(folder):
        return jsonify({"error": f"Folder not found: {folder}"}), 400

    try:
        threshold = float(data.get('threshold', 0.92))
    except (ValueError, TypeError):
        threshold = 0.92

    # Find image files (top-level only, not recursive)
    paths = []
    for name in sorted(os.listdir(folder)):
        ext = os.path.splitext(name)[1].lower()
        if ext in IMAGE_EXTS:
            paths.append(os.path.join(folder, name))

    items = []
    for path in paths:
        try:
            img = Image.open(path)
            img.load()
        except Exception:
            continue

        phash = get_phash(img)
        emb = get_embedding(img)
        thumb = img_to_thumb_b64(img)

        items.append({
            "name": os.path.basename(path),
            "path": path,
            "phash": phash,
            "embedding": emb,
            "thumb": thumb,
        })

    n = len(items)
    pairs = []

    for i, j in itertools.combinations(range(n), 2):
        a, b = items[i], items[j]

        sim = float(np.dot(a["embedding"], b["embedding"]))
        hash_dist = a["phash"] - b["phash"]

        if sim >= threshold:
            pairs.append({
                "a": a["name"],
                "b": b["name"],
                "path_a": a["path"],
                "path_b": b["path"],
                "similarity": round(sim, 4),
                "hash_distance": int(hash_dist),
                "thumb_a": a["thumb"],
                "thumb_b": b["thumb"],
            })

    pairs.sort(key=lambda p: -p["similarity"])

    return jsonify({
        "total_images": n,
        "pairs": pairs,
    })


@app.route('/delete', methods=['POST'])
def delete():
    data = request.get_json(force=True)
    paths = data.get('paths', [])

    deleted = []
    errors = []
    for path in paths:
        try:
            if os.path.isfile(path):
                os.remove(path)
                deleted.append(path)
            else:
                errors.append({"path": path, "error": "File not found"})
        except Exception as e:
            errors.append({"path": path, "error": str(e)})

    return jsonify({"deleted": deleted, "errors": errors})


if __name__ == '__main__':
    app.run(host='127.0.0.1', port=5001, debug=True)

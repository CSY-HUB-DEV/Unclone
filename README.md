# Visual Duplicate Finder

Finds visually similar/duplicate images (resized, cropped, filtered, watermarked, etc.)
using CLIP embeddings for semantic/visual similarity + perceptual hashing.

## Setup

```bash
pip install -r requirements.txt
```

Notes:
- Installing `torch` can be large (~1-2GB). On Windows, if the CLIP git install fails,
  try: `pip install git+https://github.com/openai/CLIP.git --no-deps` then
  `pip install ftfy regex tqdm`.
- First run downloads the CLIP ViT-B/32 model (~350MB) to a local cache.
- CPU-only is fine for moderate batches (tens to low hundreds of images). Very large
  batches will be slow without a GPU.

### Python version compatibility

This works best on **Python 3.11 or 3.12**. Very new Python versions (e.g. 3.14) may
not yet have prebuilt `torch` wheels available, causing an error like:

```
ERROR: Could not find a version that satisfies the requirement torch==2.3.1
```

If you hit this, install Python 3.11 alongside your current version and use a virtual
environment:

```bash
py -3.11 -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

(On macOS/Linux, use `python3.11 -m venv venv` and `source venv/bin/activate`.)

## Run

```bash
python3 app.py
```

Open http://127.0.0.1:5001

## Usage

1. Click "Select Files" to pick multiple images, or "Select Folder" to pick an entire
   folder of photos at once (e.g. 100 photos). You can also drag & drop files/folders
   onto the dropzone.
2. Adjust the sensitivity slider:
   - Higher (0.95-0.99): only near-identical images (resizes, recompressions).
   - Lower (0.85-0.92): catches edited duplicates (crops, filters, watermarks, color shifts).
3. Click "Scan for Duplicates" to see matched pairs with thumbnails and similarity %.
   Images that are similar to multiple others are grouped together in the summary count.

## How it works

- Each image is encoded into a CLIP embedding (a vector representing visual/semantic content).
- Pairwise cosine similarity is computed between all images.
- Pairs above your chosen threshold are flagged as likely duplicates.
- A perceptual hash (pHash) distance is also computed as supplementary info.

## Limitations

- Comparing N images is O(N²) — works well up to a few hundred images per scan.
  E.g. 100 images = ~4,950 pairwise comparisons, which is near-instant once embeddings
  are computed. The actual bottleneck is computing the ~100 CLIP embeddings, which
  takes a few seconds on CPU.
- All images are uploaded to the local server's memory for processing; nothing leaves
  your machine (the app binds to 127.0.0.1 only).

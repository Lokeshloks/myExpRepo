#!/usr/bin/env python3
"""
Production-hardened OCR + Table Recovery pipeline for multi-page scanned TIFFs.

Goal:
- Preserve layout and recover "invisible border" tables using PP-StructureV2 (SLANet).
- Output Markdown suitable for embeddings + vector search.
- Supports local testing on ONE specific page from a multi-page TIFF.

Test example:
  python ocr_pipeline.py --input sample.tiff --output out.md --page 0 --device cpu --long_edge 2000

Notes:
- Page index is 0-based.
- On Apple M1: keep --device cpu (Paddle GPU on M1 is often unstable).
- For OCP4: mount model dirs and pass --det_model_dir/--rec_model_dir/--table_model_dir
"""

import os
import sys
import argparse
import logging
from typing import List, Tuple, Optional

import cv2
import numpy as np
import tifffile
from bs4 import BeautifulSoup

from paddleocr import PPStructure, PaddleOCR
from paddleocr.ppstructure.recovery.recovery_to_doc import sorted_layout_boxes

# -----------------------------
# Configuration
# -----------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S"
)
logger = logging.getLogger("OCR_Pipeline")

# Strict delimiters for downstream parsing (embeddings/chunking)
EMBED_CTX_START = "<!-- EMBEDDING_CONTEXT_START -->"
EMBED_CTX_END   = "<!-- EMBEDDING_CONTEXT_END -->"

TABLE_FB_START  = "<!-- TABLE_FALLBACK_START method=row_cluster -->"
TABLE_FB_END    = "<!-- TABLE_FALLBACK_END -->"


# -----------------------------
# Helper: Grid Parsing (Safe Header Replication + Trimming)
# -----------------------------
def parse_html_to_grid(html: str) -> List[List[str]]:
    """
    Parses HTML to Grid.
    - Handles rowspan/colspan.
    - Replicates headers horizontally (safe).
    - Does NOT replicate headers vertically (prevents data leakage).
    - Trims empty tail columns.
    """
    soup = BeautifulSoup(html, "html.parser")
    rows = soup.find_all("tr")
    if not rows:
        return []

    grid: List[List[Optional[str]]] = []

    for r_idx, tr in enumerate(rows):
        cells = tr.find_all(["td", "th"])
        while len(grid) <= r_idx:
            grid.append([])

        c_idx = 0
        for cell in cells:
            text = cell.get_text(strip=True)
            is_header = (cell.name == "th")
            rowspan = int(cell.get("rowspan", 1))
            colspan = int(cell.get("colspan", 1))

            # Find next empty slot in this row
            while True:
                if c_idx >= len(grid[r_idx]):
                    grid[r_idx].append(None)
                    break
                if grid[r_idx][c_idx] is None:
                    break
                c_idx += 1

            # Fill matrix (safe header replication rules)
            for r in range(rowspan):
                for c in range(colspan):
                    target_r = r_idx + r
                    target_c = c_idx + c

                    while len(grid) <= target_r:
                        grid.append([])
                    while len(grid[target_r]) <= target_c:
                        grid[target_r].append(None)

                    if r == 0:
                        if c == 0:
                            grid[target_r][target_c] = text
                        elif is_header:
                            grid[target_r][target_c] = text
                        else:
                            grid[target_r][target_c] = ""
                    else:
                        grid[target_r][target_c] = ""

            c_idx += colspan

    # Clean & normalize width
    max_cols = 0
    clean_grid: List[List[str]] = []
    for r in grid:
        clean_row = [(c if c is not None else "") for c in r]
        clean_grid.append(clean_row)
        max_cols = max(max_cols, len(clean_row))

    normalized_grid = [r + [""] * (max_cols - len(r)) for r in clean_grid]

    # Trim empty tail columns
    if normalized_grid:
        cols_to_keep = []
        num_cols = len(normalized_grid[0])
        for c in range(num_cols):
            col_values = [row[c] for row in normalized_grid]
            if any(v.strip() for v in col_values):
                cols_to_keep.append(c)
        return [[row[c] for c in cols_to_keep] for row in normalized_grid]

    return normalized_grid


def html_table_to_markdown_contextual(html: str) -> Tuple[Optional[str], List[str]]:
    """
    Convert SLANet HTML -> Markdown table, and produce embedding-friendly Key=Value rows.
    Returns (md_table, context_rows).
    """
    if not html:
        return None, []
    try:
        grid = parse_html_to_grid(html)
        if not grid:
            return None, []

        header = grid[0]
        max_cols = len(header)

        md_lines = [
            "| " + " | ".join(header) + " |",
            "| " + " | ".join(["---"] * max_cols) + " |"
        ]
        for r in grid[1:]:
            md_lines.append("| " + " | ".join(r) + " |")

        md_table = "\n".join(md_lines)

        # Context rows: Header=Value, ...
        context_strings: List[str] = []
        headers = [h if h else f"Col{i}" for i, h in enumerate(header)]
        for r in grid[1:]:
            row_parts = []
            for h, val in zip(headers, r):
                if val:
                    row_parts.append(f"{h}={val}")
            if row_parts:
                context_strings.append(", ".join(row_parts))

        return md_table, context_strings

    except Exception as e:
        logger.warning(f"HTML Parsing failed: {e}")
        return None, []


# -----------------------------
# Helpers: Image Processing
# -----------------------------
def normalize_scale(img: np.ndarray, target_long_edge: int = 2000) -> np.ndarray:
    """
    Normalize scale to reduce DPI variance: resize so long edge ~ target_long_edge.
    """
    h, w = img.shape[:2]
    long_edge = max(h, w)
    if abs(long_edge - target_long_edge) <= 200:
        return img

    scale = target_long_edge / float(long_edge)
    new_w = int(round(w * scale))
    new_h = int(round(h * scale))
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    return cv2.resize(img, (new_w, new_h), interpolation=interp)


def safe_rotate_image(image: np.ndarray, angle: float) -> np.ndarray:
    """
    Rotate image and expand canvas to prevent clipping.
    """
    if abs(angle) < 0.5:
        return image

    (h, w) = image.shape[:2]
    (cX, cY) = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D((cX, cY), angle, 1.0)
    cos = float(np.abs(M[0, 0]))
    sin = float(np.abs(M[0, 1]))

    nW = int((h * sin) + (w * cos))
    nH = int((h * cos) + (w * sin))

    M[0, 2] += (nW / 2) - cX
    M[1, 2] += (nH / 2) - cY

    return cv2.warpAffine(
        image, M, (nW, nH),
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(255, 255, 255)
    )


def robust_deskew(img: np.ndarray) -> np.ndarray:
    """
    Deskew using Hough lines with bank-safe gating:
    - require enough lines
    - require low variance of angles
    - only rotate small angles (< 5 deg)
    """
    try:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
        edges = cv2.Canny(gray, 50, 150, apertureSize=3)
        lines = cv2.HoughLines(edges, 1, np.pi / 180, 200)

        if lines is None or len(lines) < 10:
            return img

        angles = []
        for rho_theta in lines[:50]:
            angle = (rho_theta[0][1] * 180 / np.pi) - 90
            if abs(angle) < 10:
                angles.append(angle)

        if not angles:
            return img

        angle_std = float(np.std(angles))
        median_angle = float(np.median(angles))

        # Gating
        if angle_std < 1.0 and 0.5 < abs(median_angle) < 5.0:
            logger.info(f"Deskewing by {median_angle:.2f} deg")
            return safe_rotate_image(img, median_angle)

    except Exception:
        pass

    return img


def extract_text_from_res(res) -> List[str]:
    """
    Normalize text extraction across Paddle versions/region formats.
    """
    text_lines: List[str] = []
    if not res:
        return text_lines

    lines_to_check = res if isinstance(res, list) else [res]
    for line in lines_to_check:
        if isinstance(line, dict):
            text_lines.append(line.get("text", ""))
        elif isinstance(line, (list, tuple)) and len(line) >= 2:
            content = line[1]
            if isinstance(content, (list, tuple)):
                text_lines.append(str(content[0]))
            else:
                text_lines.append(str(content))
        elif isinstance(line, str):
            text_lines.append(line)

    return [t for t in text_lines if t]


# -----------------------------
# Tier 2 fallback: heuristic table row clustering
# -----------------------------
def reconstruct_table_rows_heuristic(ocr_res, y_tol: int = 10) -> str:
    """
    Cluster boxes by Y-center, sort by X within each cluster.
    Produces a lossy but readable pipe-separated row output.
    """
    if not ocr_res:
        return ""

    lines = ocr_res[0] if (isinstance(ocr_res, list) and len(ocr_res) > 0 and isinstance(ocr_res[0], list)) else ocr_res
    if not lines:
        return ""

    elems = []
    for line in lines:
        box = np.array(line[0])
        y_center = float(np.mean(box[:, 1]))
        x_min = float(np.min(box[:, 0]))
        text = str(line[1][0])
        elems.append((y_center, x_min, text))

    elems.sort(key=lambda x: x[0])

    rows = []
    current_row = []
    current_y = -1e9

    for y, x, text in elems:
        if abs(y - current_y) > y_tol:
            if current_row:
                current_row.sort(key=lambda t: t[0])
                rows.append(" | ".join([t[1] for t in current_row]))
            current_row = [(x, text)]
            current_y = y
        else:
            current_row.append((x, text))

    if current_row:
        current_row.sort(key=lambda t: t[0])
        rows.append(" | ".join([t[1] for t in current_row]))

    return "\n".join([f"| {r} |" for r in rows])


# -----------------------------
# Tier 3 fallback: ordered text
# -----------------------------
def simple_ordered_text(ocr_res) -> str:
    """
    Reading-order fallback (top-down then left-right).
    """
    if not ocr_res:
        return ""
    lines = ocr_res[0] if (isinstance(ocr_res, list) and len(ocr_res) > 0 and isinstance(ocr_res[0], list)) else ocr_res
    if not lines:
        return ""

    sorted_lines = sorted(
        lines,
        key=lambda r: (float(np.mean(np.array(r[0])[:, 1])), float(np.min(np.array(r[0])[:, 0])))
    )
    return "\n".join([str(line[1][0]) for line in sorted_lines])


# -----------------------------
# Core Engine
# -----------------------------
class DocumentEngine:
    def __init__(
        self,
        use_gpu: bool = False,
        target_long_edge: int = 2000,
        det_model_dir: Optional[str] = None,
        rec_model_dir: Optional[str] = None,
        table_model_dir: Optional[str] = None,
    ):
        self.target_long_edge = target_long_edge

        # PPStructure: layout + table recovery
        self.structure_engine = PPStructure(
            show_log=False,
            image_orientation=True,
            table=True,
            layout=True,
            use_gpu=use_gpu,
            enable_mkldnn=False,  # M1 stability: keep False
            structure_version="PP-StructureV2",
            lang="en",
            det_model_dir=det_model_dir,
            rec_model_dir=rec_model_dir,
            table_model_dir=table_model_dir,
        )

        # PaddleOCR for fallbacks
        self.ocr_engine = PaddleOCR(
            use_angle_cls=False,
            lang="en",
            use_gpu=use_gpu,
            show_log=False,
            det_model_dir=det_model_dir,
            rec_model_dir=rec_model_dir,
        )

    def process_page(self, img_arr: np.ndarray, page_num: int) -> str:
        page_md: List[str] = [f"## Page {page_num}\n"]
        img_proc = normalize_scale(img_arr, target_long_edge=self.target_long_edge)

        try:
            result = self.structure_engine(img_proc)
            h, w = img_proc.shape[:2]
            sorted_res = sorted_layout_boxes(result, w)

            for region in sorted_res:
                if region.get("type") == "table":
                    res_content = region.get("res")
                    html = res_content.get("html", "") if isinstance(res_content, dict) else ""
                    md_table, context_rows = html_table_to_markdown_contextual(html)

                    if md_table:
                        logger.info(f"  [P{page_num}] Table recovered (SLANet).")
                        page_md.append(md_table)

                        if context_rows:
                            page_md.append(f"\n{EMBED_CTX_START}\n")
                            page_md.extend([f"- {row}" for row in context_rows])
                            page_md.append(f"\n{EMBED_CTX_END}\n")

                    else:
                        logger.warning(f"  [P{page_num}] SLANet empty. Lossy Fallback.")
                        bbox = region.get("bbox")
                        if not bbox:
                            continue

                        # Polygon bbox -> [x1,y1,x2,y2]
                        if isinstance(bbox[0], list):
                            xs, ys = [pt[0] for pt in bbox], [pt[1] for pt in bbox]
                            bbox = [min(xs), min(ys), max(xs), max(ys)]

                        # Bound + int-safe
                        x1 = int(max(0, round(bbox[0])))
                        y1 = int(max(0, round(bbox[1])))
                        x2 = int(min(w, round(bbox[2])))
                        y2 = int(min(h, round(bbox[3])))

                        if x2 <= x1 or y2 <= y1:
                            continue

                        crop_img = img_proc[y1:y2, x1:x2]
                        if crop_img.size > 0:
                            ocr_res = self.ocr_engine.ocr(crop_img, cls=False)
                            page_md.append(f"\n{TABLE_FB_START}\n")
                            page_md.append(reconstruct_table_rows_heuristic(ocr_res))
                            page_md.append(f"\n{TABLE_FB_END}\n")

                else:
                    lines = extract_text_from_res(region.get("res"))
                    page_md.append(" ".join(lines))

                page_md.append("\n")

        except Exception as e:
            logger.error(f"  [P{page_num}] Crash: {e}. Tier 3 Fallback.")
            try:
                ocr_res = self.ocr_engine.ocr(img_proc, cls=False)
                page_md.append("### [Fallback Extraction]\n")
                page_md.append(simple_ordered_text(ocr_res))
            except Exception as e2:
                page_md.append(f"> Fatal Error: {e2}")

        return "\n".join(page_md)


# -----------------------------
# Main
# -----------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Path to input multi-page TIFF")
    parser.add_argument("--output", required=True, help="Output .md file")
    parser.add_argument("--device", default="cpu", choices=["cpu", "gpu"], help="cpu recommended for M1")
    parser.add_argument("--page", type=int, default=0, help="0-based page index to process (local testing)")
    parser.add_argument("--long_edge", type=int, default=2000, help="Target long edge for scale normalization")

    # Optional model paths for air-gapped / production
    parser.add_argument("--det_model_dir", default=None, help="Local detection model directory")
    parser.add_argument("--rec_model_dir", default=None, help="Local recognition model directory")
    parser.add_argument("--table_model_dir", default=None, help="Local table model directory")

    # Optional debug: save the processed page image you actually ran inference on
    parser.add_argument("--save_debug_image", default=None, help="If set, saves deskew+normalized image to this path (png/jpg)")

    args = parser.parse_args()

    use_gpu = (args.device == "gpu")

    engine = DocumentEngine(
        use_gpu=use_gpu,
        target_long_edge=args.long_edge,
        det_model_dir=args.det_model_dir,
        rec_model_dir=args.rec_model_dir,
        table_model_dir=args.table_model_dir,
    )

    try:
        if not os.path.exists(args.input):
            raise FileNotFoundError(f"Input {args.input} missing")

        with tifffile.TiffFile(args.input) as tif:
            total_pages = len(tif.pages)
            if args.page < 0 or args.page >= total_pages:
                raise ValueError(f"--page must be in [0, {total_pages-1}], got {args.page}")

            logger.info(f"Processing Page {args.page+1}/{total_pages}...")

            page_data = tif.pages[args.page].asarray()

            # Ensure BGR uint8 image
            if page_data.ndim == 2:
                img_np = cv2.cvtColor(page_data, cv2.COLOR_GRAY2BGR)
            elif page_data.ndim == 3 and page_data.shape[2] == 4:
                img_np = cv2.cvtColor(page_data, cv2.COLOR_RGBA2BGR)
            elif page_data.ndim == 3 and page_data.shape[2] == 3:
                # tifffile may give RGB; convert to BGR for OpenCV/Paddle usage consistency
                img_np = cv2.cvtColor(page_data, cv2.COLOR_RGB2BGR)
            else:
                # Fallback: attempt to coerce
                img_np = np.asarray(page_data)
                if img_np.ndim == 2:
                    img_np = cv2.cvtColor(img_np, cv2.COLOR_GRAY2BGR)

            # Some TIFFs can be uint16; normalize to uint8 safely
            if img_np.dtype != np.uint8:
                # Contrast-safe normalization (min-max)
                imin = float(np.min(img_np))
                imax = float(np.max(img_np))
                if imax > imin:
                    img_np = ((img_np.astype(np.float32) - imin) * (255.0 / (imax - imin))).astype(np.uint8)
                else:
                    img_np = np.zeros_like(img_np, dtype=np.uint8)

            # Preprocess: deskew
            img_clean = robust_deskew(img_np)

            # Debug image: save what you ran (deskew + then we also show normalized version)
            if args.save_debug_image:
                # Save deskewed
                cv2.imwrite(args.save_debug_image, img_clean)

            # Run extraction on ONE page
            page_content = engine.process_page(img_clean, args.page + 1)

        with open(args.output, "w", encoding="utf-8") as f:
            f.write(page_content)

        logger.info(f"Done. Saved to {args.output}")

    except Exception as e:
        logger.error(f"Pipeline Failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()

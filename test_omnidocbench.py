# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import argparse
import base64
import io
import os
import re
import time
from pathlib import Path
from typing import List

from openai import OpenAI
from PIL import Image, ImageOps
from tqdm import tqdm

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
PDF_EXTS = {".pdf"}
DEFAULT_PROMPT = "<|grounding|>Convert the document to markdown."
WHITELIST_TOKEN_IDS = [128821, 128822]  # <td>, </td>
REF_DET_PATTERN = re.compile(r"<\|ref\|>.*?<\|/ref\|><\|det\|>.*?<\|/det\|>", re.DOTALL)
FORMULA_PATTERN = re.compile(r"\\\[(.*?)\\\]", re.DOTALL)
QUAD_TAG_PATTERN = re.compile(r"\\quad\s*\([^)]*\)")
MULTI_NEWLINE_PATTERN = re.compile(r"\n{3,}")
PDF_DPI = 144
PDF_MAX_SIDE = 4096


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data_dir",
        type=str,
        default="OmniDocBenchV1.6/pdfs",
        help="Input path: a directory, a pdf file, or an image file",
    )
    parser.add_argument("--output_path", type=str, default="OmniDocBenchV1.6_out_pdf/end2end")
    parser.add_argument("--vllm_ip", type=str, default="http://127.0.0.1:1055/v1")
    parser.add_argument("--model_name", type=str, default="deepseekocr2")
    return parser.parse_args()


def is_supported_input_file(p: Path) -> bool:
    if not p.is_file():
        return False
    return p.suffix.lower() in (IMG_EXTS | PDF_EXTS)


def list_input_files(input_path: str) -> List[Path]:
    """
    Accepts either:
      - a single pdf/image file path, or
      - a directory containing pdf/image files (non-recursive)

    Returns a sorted list of file paths.
    """
    input_path_obj = Path(input_path)
    if not input_path_obj.exists():
        raise FileNotFoundError(f"Input path not found: {input_path}")

    if input_path_obj.is_file():
        if not is_supported_input_file(input_path_obj):
            raise ValueError(f"Unsupported file type: {input_path_obj}")
        return [input_path_obj]

    candidate_files = [p for p in input_path_obj.iterdir() if is_supported_input_file(p)]
    candidate_files.sort(key=lambda p: p.name)
    return candidate_files


def clean_formula(text: str) -> str:
    def process_formula(match: re.Match) -> str:
        formula = QUAD_TAG_PATTERN.sub("", match.group(1)).strip()
        return r"\[" + formula + r"\]"

    return FORMULA_PATTERN.sub(process_formula, text)


def postprocess_markdown(text: str) -> str:
    text = text.replace("<｜end▁of▁sentence｜>", "")
    text = clean_formula(text)
    text = REF_DET_PATTERN.sub("", text)
    text = text.replace("\\coloneqq", ":=").replace("\\eqqcolon", "=:")
    return MULTI_NEWLINE_PATTERN.sub("\n\n", text).strip()


def load_data_urls(file_path: Path) -> List[str]:
    suffix = file_path.suffix.lower()
    if suffix in IMG_EXTS:
        raw = file_path.read_bytes()
        with Image.open(io.BytesIO(raw)) as img:
            orientation = img.getexif().get(274, 1)
            if orientation == 1 and suffix in {".png", ".jpg", ".jpeg", ".webp"}:
                mime = "image/jpeg" if suffix in {".jpg", ".jpeg"} else f"image/{suffix.lstrip('.')}"
                return [f"data:{mime};base64,{base64.b64encode(raw).decode('utf-8')}"]
            rgb = ImageOps.exif_transpose(img).convert("RGB")
            buf = io.BytesIO()
            rgb.save(buf, format="PNG")
            return [f"data:image/png;base64,{base64.b64encode(buf.getvalue()).decode('utf-8')}"]

    if suffix in PDF_EXTS:
        import pypdfium2 as pdfium

        pdf = pdfium.PdfDocument(str(file_path))
        urls: List[str] = []
        base_scale = PDF_DPI / 72.0
        try:
            for idx in range(len(pdf)):
                page = pdf[idx]
                try:
                    w_pt, h_pt = page.get_size()
                    scale = min(base_scale, PDF_MAX_SIDE / max(w_pt, h_pt)) if max(w_pt, h_pt) > 0 else base_scale
                    pil_img = page.render(scale=scale).to_pil().convert("RGB")
                finally:
                    page.close()
                buf = io.BytesIO()
                pil_img.save(buf, format="PNG")
                urls.append(f"data:image/png;base64,{base64.b64encode(buf.getvalue()).decode('utf-8')}")
        finally:
            pdf.close()
        return urls

    raise ValueError(f"Unsupported file type: {file_path}")


def ocr_data_url(client: OpenAI, data_url: str, model_name: str) -> str:
    response = client.chat.completions.create(
        model=model_name,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": data_url}},
                    {"type": "text", "text": DEFAULT_PROMPT},
                ],
            }
        ],
        temperature=0.0,
        extra_body={
            "skip_special_tokens": False,
            "vllm_xargs": {
                "ngram_size": 30,
                "window_size": 90,
                "whitelist_token_ids": WHITELIST_TOKEN_IDS,
            },
        },
    )
    return postprocess_markdown(response.choices[0].message.content or "")


if __name__ == "__main__":
    args = parse_args()
    os.makedirs(args.output_path, exist_ok=True)

    client = OpenAI(api_key="EMPTY", base_url=args.vllm_ip, timeout=3600)
    inputs = list_input_files(args.data_dir)
    print(f"Found {len(inputs)} file(s) from: {args.data_dir}")

    start_time = time.time()
    for file_path in tqdm(inputs):
        data_urls = load_data_urls(file_path)
        md_pages = [ocr_data_url(client, url, args.model_name) for url in data_urls]
        out_md = Path(args.output_path) / f"{file_path.stem}.md"
        out_md.write_text("\n\n".join(md_pages), encoding="utf-8")
    end_time = time.time()

    total_time = end_time - start_time
    total_files = len(inputs)
    print("\n========== Summary ==========")
    print(f"Total files processed: {total_files}")
    print(f"Total time (s): {total_time:.2f}")
    if total_files > 0:
        print(f"Avg time per file (s): {total_time / total_files:.3f}")

import argparse
import base64
import io
import json
import os
import re
from pathlib import Path
from typing import List, Tuple

from openai import OpenAI
from PIL import Image, ImageOps

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
PDF_EXTS = {".pdf"}
DEFAULT_PROMPT = "<|grounding|>Convert the document to markdown."
WHITELIST_TOKEN_IDS = [128821, 128822]  # <td>, </td>
REF_DET_PATTERN = re.compile(r"<\|ref\|>.*?<\|/ref\|><\|det\|>.*?<\|/det\|>", re.DOTALL)
FORMULA_PATTERN = re.compile(r"\\\[(.*?)\\\]", re.DOTALL)
QUAD_TAG_PATTERN = re.compile(r"\\quad\s*\([^)]*\)")
MULTI_NEWLINE_PATTERN = re.compile(r"\n{3,}")
PDF_MAX_SIDE = 4096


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


def load_data_urls(file_path: Path, dpi: int = 144, max_side: int = PDF_MAX_SIDE) -> List[str]:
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
        base_scale = dpi / 72.0
        try:
            for idx in range(len(pdf)):
                page = pdf[idx]
                try:
                    w_pt, h_pt = page.get_size()
                    scale = base_scale
                    if max_side > 0 and max(w_pt, h_pt) > 0:
                        scale = min(base_scale, max_side / max(w_pt, h_pt))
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


def ocr_data_url(
    client: OpenAI,
    data_url: str,
    model_name: str = "deepseekocr2",
    prompt: str = DEFAULT_PROMPT,
    ngram_size: int = 30,
    window_size: int = 90,
) -> Tuple[str, str]:
    response = client.chat.completions.create(
        model=model_name,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": data_url}},
                    {"type": "text", "text": prompt},
                ],
            }
        ],
        temperature=0.0,
        extra_body={
            "skip_special_tokens": False,
            "vllm_xargs": {
                "ngram_size": ngram_size,
                "window_size": window_size,
                "whitelist_token_ids": WHITELIST_TOKEN_IDS,
            },
        },
    )
    raw = response.choices[0].message.content or ""
    return raw, postprocess_markdown(raw)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_path", type=str, default="paddleocr_vl_demo.png")
    parser.add_argument("--output_path", type=str, default="output")
    parser.add_argument("--vllm_ip", type=str, default="http://127.0.0.1:1055/v1")
    parser.add_argument("--model_name", type=str, default="deepseekocr2")
    parser.add_argument("--prompt", type=str, default=DEFAULT_PROMPT)
    parser.add_argument("--dpi", type=int, default=144)
    parser.add_argument("--ngram_size", type=int, default=30)
    parser.add_argument("--window_size", type=int, default=90)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    input_file = Path(args.input_path)
    if not input_file.is_file():
        raise FileNotFoundError(f"Input file not found: {input_file}")

    os.makedirs(args.output_path, exist_ok=True)
    client = OpenAI(api_key="EMPTY", base_url=args.vllm_ip, timeout=3600)
    data_urls = load_data_urls(input_file, dpi=args.dpi)

    md_pages, json_pages = [], []
    for idx, url in enumerate(data_urls):
        raw, md_text = ocr_data_url(
            client,
            url,
            model_name=args.model_name,
            prompt=args.prompt,
            ngram_size=args.ngram_size,
            window_size=args.window_size,
        )
        print(md_text)
        md_pages.append(md_text)
        json_pages.append({"page": idx, "markdown": md_text, "raw_text": raw})

    (Path(args.output_path) / f"{input_file.stem}.md").write_text("\n\n".join(md_pages), encoding="utf-8")
    (Path(args.output_path) / f"{input_file.stem}.json").write_text(
        json.dumps(json_pages, ensure_ascii=False, indent=2), encoding="utf-8"
    )

"""Unduh dokumen dan ekstrak teks dari PDF (termasuk OCR bila perlu)."""

from __future__ import annotations

import re
from pathlib import Path
from urllib.parse import urlsplit

import gdown
import pandas as pd
import pymupdf
import requests

import config

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/128.0 Safari/537.36"
)


def read_metadata() -> list[dict]:
    """Baca CSV metadata dengan toleransi BOM dan spasi pada nama kolom."""
    frame = pd.read_csv(config.CSV, encoding="utf-8-sig")
    frame.columns = [str(c).strip() for c in frame.columns]
    records = frame.fillna("").to_dict("records")
    # Samakan nama kolom yang umum dipakai.
    for row in records:
        row["No"] = int(row.get("No", 0))
        row["Nama Dokumen"] = str(row.get("Nama Dokumen", "")).strip()
        row["Kategori"] = str(row.get("Kategori", "")).strip()
        row["URL Dokumen"] = str(row.get("URL Dokumen", "")).strip()
        row["URL Cadangan"] = str(row.get("URL Cadangan", "")).strip()
    return records


def pdf_path(no) -> Path:
    return config.DOCS / f"{int(no):02d}.pdf"


def manual_path(no) -> Path | None:
    """Dokumen yang disimpan manual boleh berupa PDF atau teks."""
    base = config.DOCS / f"{int(no):02d}"
    for suffix in (".pdf", ".txt", ".md"):
        candidate = base.with_suffix(suffix)
        if not candidate.exists() or candidate.stat().st_size == 0:
            continue
        if suffix == ".pdf" and not is_pdf(candidate):
            continue
        return candidate
    return None


def is_pdf(path: Path) -> bool:
    if not path.exists() or path.stat().st_size < 100:
        return False
    try:
        with path.open("rb") as handle:
            head = handle.read(1024)
        return b"%PDF" in head
    except OSError:
        return False


def _drive_id(url: str) -> str | None:
    match = re.search(r"drive\.google\.com/.*?(?:/d/|id=)([\w-]+)", url)
    return match.group(1) if match else None


def _translate_url(url: str) -> str:
    """URL proxy Google Translate; berguna saat origin .unm.ac.id menolak bot."""
    parts = urlsplit(url)
    host = parts.netloc.replace("-", "--").replace(".", "-")
    query = parts.query
    extra = "_x_tr_sl=id&_x_tr_tl=en&_x_tr_hl=en"
    query = f"{query}&{extra}" if query else extra
    return f"https://{host}.translate.goog{parts.path}?{query}"


def _download_direct(url: str, destination: Path) -> None:
    headers = {
        "User-Agent": USER_AGENT,
        "Accept": "application/pdf,application/octet-stream,*/*",
    }
    with requests.get(
        url,
        stream=True,
        allow_redirects=True,
        timeout=(20, config.DOWNLOAD_TIMEOUT),
        headers=headers,
    ) as response:
        response.raise_for_status()
        content_type = response.headers.get("Content-Type", "").lower()
        if "html" in content_type:
            raise RuntimeError("server mengembalikan halaman HTML, bukan PDF")
        with destination.open("wb") as handle:
            for block in response.iter_content(chunk_size=64 * 1024):
                if block:
                    handle.write(block)


def _candidate_urls(doc: dict) -> list[str]:
    candidates: list[str] = []
    for key in ("URL Dokumen", "URL Cadangan"):
        value = str(doc.get(key, "") or "").strip()
        for part in re.split(r"[|\n;]+", value):
            part = part.strip()
            if part and part not in candidates:
                candidates.append(part)
    return candidates


def _try_download(url: str, destination: Path) -> None:
    """Unduh satu URL; pilih metode sesuai jenis tautan."""
    drive_id = _drive_id(url)
    if drive_id:
        destination.unlink(missing_ok=True)
        try:
            result = gdown.download(id=drive_id, output=str(destination), quiet=True)
        except Exception:
            result = None
        if result and is_pdf(destination):
            return
        # Fallback langsung (kadang gdown gagal karena konfirmasi kuota).
        direct = f"https://drive.google.com/uc?export=download&id={drive_id}"
        _download_direct(direct, destination)
        return

    try:
        _download_direct(url, destination)
        return
    except Exception as first_error:
        host = urlsplit(url).netloc.lower()
        # Beberapa subdomain UNM memblokir permintaan non-browser (403/520).
        if host.endswith("unm.ac.id"):
            try:
                _download_direct(_translate_url(url), destination)
                return
            except Exception:
                pass
        raise first_error


def download(doc: dict) -> Path:
    """Kembalikan path PDF lokal, mengunduh bila belum ada."""
    path = pdf_path(doc["No"])
    cached = manual_path(doc["No"])
    if cached:
        return cached

    urls = _candidate_urls(doc)
    if not urls:
        raise RuntimeError("URL dokumen kosong")

    destination = path.with_suffix(".part")
    errors: list[str] = []
    for url in urls:
        try:
            _try_download(url, destination)
            if is_pdf(destination):
                destination.replace(path)
                return path
            destination.unlink(missing_ok=True)
            errors.append(f"{url}: hasil unduhan bukan PDF")
        except Exception as exc:
            destination.unlink(missing_ok=True)
            message = str(exc).strip() or type(exc).__name__
            if len(message) > 160:
                message = message[:160] + "..."
            errors.append(f"{url}: {message}")

    detail = "\n".join(f"- {item}" for item in errors)
    raise RuntimeError("Gagal mengunduh dokumen:\n" + detail)


def clean(text: str) -> str:
    text = (text or "").replace("\x00", "").replace("\f", "\n")
    text = re.sub(r"-\n(?=[a-z])", "", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n\n", text)
    return text.strip()


def extract(path: Path) -> tuple[list[tuple[int, str]], list[int]]:
    """Kembalikan (daftar (nomor halaman, teks), nomor halaman yang kosong)."""
    path = Path(path)
    if path.suffix.lower() in {".txt", ".md"}:
        text = clean(path.read_text(encoding="utf-8", errors="ignore"))
        return ([(1, text)] if text else []), ([] if text else [1])

    pages: list[tuple[int, str]] = []
    empty: list[int] = []
    try:
        document = pymupdf.open(path)
    except Exception as exc:
        raise RuntimeError(f"PDF tidak dapat dibuka: {exc}") from exc

    with document:
        if document.needs_pass:
            raise RuntimeError("PDF terkunci dengan kata sandi")
        for number, page in enumerate(document, 1):
            try:
                text = clean(page.get_text("text", sort=True))
            except Exception:
                text = ""

            # Halaman hasil pindaian biasanya tidak punya layer teks.
            if len(text) < 50 and config.OCR_ENABLED:
                try:
                    textpage = page.get_textpage_ocr(
                        language=config.OCR_LANG, dpi=200, full=True
                    )
                    text = clean(page.get_text("text", textpage=textpage, sort=True))
                except Exception:
                    pass

            if len(text) < 50:
                empty.append(number)
            else:
                pages.append((number, text))
    return pages, empty

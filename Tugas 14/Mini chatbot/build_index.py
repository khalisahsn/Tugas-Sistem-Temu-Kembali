"""Bangun indeks dokumen UNM.

Contoh:
    python build_index.py --check   # hanya uji unduhan/URL
    python build_index.py           # unduh, ekstrak, dan buat indeks
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime

import faiss
import numpy as np
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer

import config
from src.loader import download, extract, read_metadata


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Bangun indeks Nusa Akademika (UNM)")
    parser.add_argument(
        "--check",
        action="store_true",
        help="hanya cek/unduh dokumen, tidak membuat indeks",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="batasi jumlah dokumen (untuk uji cepat)",
    )
    return parser.parse_args()


def write_json(path, data) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(data, ensure_ascii=False, indent=None),
        encoding="utf-8",
    )
    temporary.replace(path)


def main() -> int:
    try:  # konsol Windows lama bisa memakai cp1252
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    args = parse_args()
    documents = read_metadata()
    if args.limit > 0:
        documents = documents[: args.limit]

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.OVERLAP,
        separators=["\nBAB ", "\nPasal ", "\n\n", "\n", ". ", " ", ""],
    )

    chunks: list[dict] = []
    report: list[dict] = []
    total = len(documents)

    for position, document in enumerate(documents, 1):
        number = document.get("No")
        name = document.get("Nama Dokumen", "")
        item = {
            "no": number,
            "nama": name,
            "status": "gagal",
            "catatan": "",
        }
        try:
            path = download(document)
            if args.check:
                item["status"] = "terunduh"
                item["catatan"] = path.name
            else:
                pages, empty = extract(path)
                if not pages:
                    raise RuntimeError(
                        "Tidak ada teks yang terbaca (PDF kosong/scan; "
                        "pasang Tesseract bahasa 'ind' atau set OCR_ENABLED=1)"
                    )
                document_chunks = 0
                for page, text in pages:
                    for part in splitter.split_text(text):
                        part = part.strip()
                        if len(part) < 30:
                            continue
                        chunks.append(
                            {
                                "text": part,
                                "nama": name,
                                "halaman": page,
                                "kategori": document.get("Kategori", ""),
                                "url": document.get("URL Dokumen", ""),
                                "no": number,
                            }
                        )
                        document_chunks += 1
                item["status"] = "sebagian" if empty else "terindeks"
                notes = [f"{document_chunks} potongan dari {len(pages)} halaman"]
                if empty:
                    notes.append(f"halaman tak terbaca: {empty}")
                item["catatan"] = "; ".join(notes)
        except Exception as exc:
            message = str(exc).strip() or type(exc).__name__
            item["catatan"] = message[:500]
        print(
            f'[{position:>2}/{total}] [{item["status"]:>9}] {name}'
            + (f' — {item["catatan"]}' if item["catatan"] else ""),
            flush=True,
        )
        report.append(item)

    successful = sum(1 for item in report if item["status"] != "gagal")
    print(f"\nDokumen berhasil diproses: {successful}/{len(report)}")

    if args.check:
        failed = [item for item in report if item["status"] == "gagal"]
        if failed:
            print("\nDokumen yang gagal diunduh:")
            for item in failed:
                print(f'  - {item["no"]}. {item["nama"]}: {item["catatan"]}')
        return 0 if not failed else 1

    if not chunks:
        print(
            "\nTidak ada potongan teks. Indeks tidak dibuat.\n"
            "Periksa koneksi internet atau simpan PDF secara manual di "
            f"{config.DOCS} dengan nama NN.pdf (contoh 04.pdf).",
            file=sys.stderr,
        )
        return 1

    print(f"\nMembuat embedding untuk {len(chunks)} potongan...")
    model = SentenceTransformer(config.EMBED_MODEL)
    texts = [f'passage: {chunk["nama"]}\n{chunk["text"]}' for chunk in chunks]
    vectors = model.encode(
        texts,
        normalize_embeddings=True,
        show_progress_bar=True,
        batch_size=32,
        convert_to_numpy=True,
    )
    vectors = np.asarray(vectors, dtype="float32")
    if vectors.ndim != 2 or vectors.shape[0] != len(chunks):
        print("Embedding tidak valid; indeks tidak dibuat.", file=sys.stderr)
        return 1

    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)

    index_tmp = config.INDEX / "dense.faiss.tmp"
    faiss.write_index(index, str(index_tmp))
    index_tmp.replace(config.INDEX / "dense.faiss")
    write_json(config.INDEX / "chunks.json", chunks)
    write_json(config.INDEX / "report.json", report)
    write_json(
        config.INDEX / "meta.json",
        {
            "embed_model": config.EMBED_MODEL,
            "rerank_model": config.RERANK_MODEL,
            "chunk_size": config.CHUNK_SIZE,
            "chunk_overlap": config.OVERLAP,
            "chunks": len(chunks),
            "documents_ok": successful,
            "documents_total": len(report),
            "created": datetime.now().astimezone().isoformat(timespec="seconds"),
        },
    )

    print(f"\nOK: {len(chunks)} potongan tersimpan di {config.INDEX}")
    failed = [item for item in report if item["status"] == "gagal"]
    if failed:
        print("\nPERINGATAN: Sebagian dokumen gagal dan tidak ikut terindeks:")
        for item in failed:
            print(f'  - {item["no"]}. {item["nama"]}: {item["catatan"]}')
        print(
            "\nChatbot tetap berjalan dengan dokumen yang berhasil. "
            "Untuk melengkapi, simpan PDF manual sebagai data/documents/NN.pdf."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

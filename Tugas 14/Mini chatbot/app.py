"""Nusa Akademika — antarmuka Streamlit asisten informasi akademik UNM.

Struktur halaman:
1. Percakapan   : chat hybrid (E5 + BM25 + reranker) dengan jawaban streaming.
2. Uji Generasi : lihat konteks hasil retrieval, prompt, dan jawaban LLM.
3. Evaluasi     : jalankan pertanyaan uji dan isi penilaian manual 1-5.

Seluruh logika retrieval, reranking, RRF, streaming, dan fallback ekstraktif
tetap berada di src/rag.py dan tidak diubah oleh lapisan antarmuka ini.
"""

from __future__ import annotations

import html
import json
import re
import textwrap
import time
from collections.abc import Iterator
from datetime import datetime

import pandas as pd
import streamlit as st

import config
from src.rag import (
    RAG,
    LLMSettings,
    format_llm_error,
    resolve_llm_settings,
    small_talk_reply,
)

st.set_page_config(
    page_title="Nusa Akademika | UNM",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="auto",
)

INDEX_FILES = ["chunks.json", "report.json", "dense.faiss"]
EVAL_COLUMNS = [
    "Nomor",
    "Pertanyaan",
    "Jawaban chatbot",
    "Jawaban acuan",
    "Ketepatan",
    "Relevansi sumber",
    "Kesesuaian konteks",
    "Catatan",
]
SCORE_COLUMNS = ["Ketepatan", "Relevansi sumber", "Kesesuaian konteks"]
CHAT_PLACEHOLDER = "Tanyakan sesuatu tentang informasi akademik UNM..."
ASSISTANT_LABEL = '<div class="na-assistant-label">Nusa Akademika</div>'
APP_VERSION = "2.0"

APP_ICON = """<svg viewBox="0 0 48 48" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
<rect width="48" height="48" rx="12" fill="#17365D"/>
<path d="M24 13 8 20l16 7 16-7-16-7Z" fill="#FFFFFF"/>
<path d="M14 24.2v6.9c0 3.1 4.5 5.4 10 5.4s10-2.3 10-5.4v-6.9l-10 4.4-10-4.4Z" fill="#EAF2F9"/>
<path d="M40 20.5v9.3" stroke="#FFFFFF" stroke-width="2" stroke-linecap="round"/>
<circle cx="40" cy="31.6" r="2.1" fill="#FFFFFF"/>
</svg>"""

DOC_ICON = """<svg viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
<path d="M14 2.5H6.5A2.5 2.5 0 0 0 4 5v14a2.5 2.5 0 0 0 2.5 2.5h11A2.5 2.5 0 0 0 20 19V8.5L14 2.5Z" stroke="currentColor" stroke-width="1.6" stroke-linejoin="round"/>
<path d="M14 2.5V9h5.5" stroke="currentColor" stroke-width="1.6" stroke-linejoin="round"/>
<path d="M8 13h8M8 16.5h5.5" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"/>
</svg>"""

SUGGESTED_PROMPTS = [
    {
        "category": "Profil dan Tata Kelola Universitas",
        "questions": [
            "Apa visi, misi, dan tujuan Universitas Negeri Makassar berdasarkan Statuta UNM?",
            "Apa saja organ organisasi UNM dan bagaimana pembagian tugas serta wewenangnya?",
            "Apa tugas dan fungsi Wakil Rektor bidang akademik dalam penyelenggaraan pendidikan di UNM?",
        ],
    },
    {
        "category": "Layanan dan Program Akademik",
        "questions": [
            "Apa saja jenis layanan akademik dan nonakademik yang disediakan UNM bagi mahasiswa?",
            "Apa persyaratan, tahapan pendaftaran, dan ketentuan pelaksanaan program Fast Track di UNM?",
            "Apa saja hak dan kewajiban mahasiswa UNM berdasarkan Kode Etik Mahasiswa?",
            "Berapa batas maksimum SKS yang dapat diprogramkan mahasiswa pada Semester Antara dan apa ketentuannya?",
        ],
    },
    {
        "category": "Administrasi dan Prosedur Akademik",
        "questions": [
            "Bagaimana jadwal dan prosedur pengisian Kartu Rencana Studi (KRS) semester ganjil tahun akademik 2026?",
            "Apa persyaratan akademik yang harus dipenuhi mahasiswa untuk menyelesaikan studi program sarjana di UNM?",
            "Bagaimana prosedur pengajuan cuti akademik, pengaktifan kembali status mahasiswa, dan ketentuan yang harus dipenuhi?",
        ],
    },
]

# Saran pertanyaan lanjutan ditentukan dari topik pertanyaan terbaru. Semua
# saran berupa pertanyaan (bukan jawaban) sehingga tidak mengarang informasi.
FOLLOWUP_RULES = [
    {
        "keywords": ["semester antara", "semester pendek", "batas sks", "sks semester"],
        "suggestions": [
            "Berapa batas maksimum SKS pada Semester Antara?",
            "Apa syarat mengikuti Semester Antara?",
            "Bagaimana ketentuan penilaian Semester Antara?",
            "Apakah Semester Antara diperhitungkan dalam masa studi?",
            "Bagaimana prosedur pendaftaran Semester Antara?",
            "Apakah semua mahasiswa dapat mengikuti Semester Antara?",
        ],
    },
    {
        "keywords": ["krs", "kartu rencana studi", "rencana studi", "pengisian krs"],
        "suggestions": [
            "Apa saja persyaratan pengisian KRS?",
            "Bagaimana cara memperbaiki KRS yang sudah disimpan?",
            "Kapan batas waktu pengisian KRS?",
            "Apa sanksi jika tidak mengisi KRS?",
            "Bagaimana prosedur pembatalan mata kuliah dalam KRS?",
            "Apakah KRS dapat diubah setelah disetujui dosen pembimbing?",
        ],
    },
    {
        "keywords": ["cuti", "pengaktifan kembali", "aktif kembali", "nonaktif"],
        "suggestions": [
            "Apa saja persyaratan pengajuan cuti akademik?",
            "Bagaimana prosedur pengaktifan kembali setelah cuti?",
            "Apakah masa cuti diperhitungkan dalam masa studi?",
            "Berapa lama cuti akademik dapat diambil?",
            "Apa dampak cuti terhadap status kemahasiswaan?",
            "Siapa yang menyetujui pengajuan cuti akademik?",
        ],
    },
    {
        "keywords": ["fast track", "jalur cepat", "program percepatan"],
        "suggestions": [
            "Apa persyaratan untuk mengikuti program Fast Track?",
            "Bagaimana tahapan pendaftaran program Fast Track?",
            "Apa ketentuan akademik yang harus dipenuhi peserta Fast Track?",
            "Berapa lama masa studi program Fast Track?",
            "Bagaimana proses seleksi program Fast Track?",
            "Apa saja dokumen yang diperlukan untuk mendaftar Fast Track?",
        ],
    },
    {
        "keywords": ["masa studi", "batas studi", "batas waktu studi"],
        "suggestions": [
            "Berapa batas masa studi program sarjana?",
            "Apakah masa studi dapat diperpanjang?",
            "Apa konsekuensi melewati batas masa studi?",
            "Apakah cuti diperhitungkan dalam masa studi?",
            "Bagaimana cara memantau sisa masa studi?",
            "Apa ketentuan masa studi program magister?",
        ],
    },
    {
        "keywords": [
            "kelulusan",
            "menyelesaikan studi",
            "lulus",
            "sarjana",
            "yudisium",
            "skripsi",
            "tugas akhir",
            "wisuda",
            "ijazah",
        ],
        "suggestions": [
            "Apa saja syarat akademik untuk kelulusan sarjana?",
            "Bagaimana prosedur pendaftaran yudisium?",
            "Apa ketentuan tugas akhir atau skripsi?",
            "Berapa batas masa studi program sarjana?",
            "Apa syarat mengikuti wisuda?",
            "Bagaimana prosedur pengambilan ijazah dan transkrip?",
        ],
    },
    {
        "keywords": ["wakil rektor", "warek"],
        "suggestions": [
            "Apa tugas Wakil Rektor bidang akademik?",
            "Apa wewenang Wakil Rektor dalam penyelenggaraan pendidikan?",
            "Bagaimana pembagian tugas antar Wakil Rektor?",
            "Siapa yang membantu Rektor dalam bidang akademik?",
            "Bagaimana koordinasi Wakil Rektor dengan fakultas?",
            "Apa tanggung jawab Wakil Rektor bidang umum dan keuangan?",
        ],
    },
    {
        "keywords": [
            "organ organisasi",
            "organ",
            "organisasi",
            "struktur organisasi",
            "senat",
            "dewan",
            "rektor",
            "tata kelola",
        ],
        "suggestions": [
            "Apa saja organ organisasi UNM?",
            "Apa tugas dan wewenang Senat Universitas?",
            "Apa peran Dewan Pengawas di UNM?",
            "Bagaimana pembagian tugas pimpinan universitas?",
            "Apa wewenang Rektor dalam menyelenggarakan pendidikan?",
            "Bagaimana hubungan universitas dengan fakultas?",
        ],
    },
    {
        "keywords": ["visi", "misi", "tujuan universitas", "tujuan unm", "statuta"],
        "suggestions": [
            "Apa saja tujuan Universitas Negeri Makassar?",
            "Bagaimana struktur organisasi UNM menurut Statuta?",
            "Apa tugas dan wewenang Rektor menurut Statuta?",
            "Apa nilai dasar yang dianut Universitas Negeri Makassar?",
            "Bagaimana Statuta mengatur penyelenggaraan tridharma?",
            "Apa peran Senat Universitas dalam tata kelola UNM?",
        ],
    },
    {
        "keywords": [
            "layanan akademik",
            "layanan nonakademik",
            "nonakademik",
            "standar pelayanan",
            "spm",
            "layanan",
        ],
        "suggestions": [
            "Apa saja layanan akademik yang tersedia bagi mahasiswa?",
            "Apa saja layanan nonakademik yang disediakan UNM?",
            "Bagaimana standar pelayanan minimum UNM?",
            "Bagaimana prosedur pengajuan layanan akademik?",
            "Ke mana mahasiswa dapat menyampaikan keluhan layanan?",
            "Apa saja kanal informasi resmi layanan UNM?",
        ],
    },
    {
        "keywords": [
            "kode etik",
            "hak mahasiswa",
            "kewajiban mahasiswa",
            "hak dan kewajiban",
            "sanksi",
            "pelanggaran",
            "etika",
        ],
        "suggestions": [
            "Apa saja hak mahasiswa UNM berdasarkan Kode Etik?",
            "Apa saja kewajiban mahasiswa UNM?",
            "Apa sanksi bagi mahasiswa yang melanggar Kode Etik?",
            "Bagaimana prosedur penanganan pelanggaran Kode Etik?",
            "Apa saja larangan bagi mahasiswa dalam Kode Etik?",
            "Siapa yang berwenang menegakkan Kode Etik Mahasiswa?",
        ],
    },
    {
        "keywords": ["ukt", "biaya kuliah", "biaya pendidikan", "pembayaran", "keuangan"],
        "suggestions": [
            "Bagaimana prosedur pembayaran UKT?",
            "Apa saja golongan UKT di UNM?",
            "Bagaimana cara mengajukan keringanan UKT?",
            "Kapan batas waktu pembayaran UKT?",
            "Apa konsekuensi jika UKT belum dibayar?",
            "Bagaimana prosedur penyesuaian golongan UKT?",
        ],
    },
    {
        "keywords": ["beasiswa", "kip", "bantuan biaya"],
        "suggestions": [
            "Apa saja jenis beasiswa yang tersedia di UNM?",
            "Apa persyaratan mengajukan beasiswa?",
            "Bagaimana prosedur pendaftaran beasiswa KIP Kuliah?",
            "Kapan jadwal pendaftaran beasiswa?",
            "Apa saja dokumen yang diperlukan untuk beasiswa?",
            "Bagaimana status akademik penerima beasiswa?",
        ],
    },
    {
        "keywords": ["sia", "sso", "akun", "password", "login", "sistem informasi akademik"],
        "suggestions": [
            "Bagaimana cara mengakses Sistem Informasi Akademik UNM?",
            "Apa yang harus dilakukan jika lupa password akun SIA?",
            "Bagaimana prosedur aktivasi akun mahasiswa?",
            "Ke mana harus melaporkan masalah akun SIA?",
            "Apakah SIA dapat diakses melalui ponsel?",
            "Apa saja layanan yang tersedia di SIA?",
        ],
    },
    {
        "keywords": ["kkl", "ppl", "magang", "praktik kerja", "praktek kerja"],
        "suggestions": [
            "Apa persyaratan mengikuti KKL atau PPL?",
            "Bagaimana prosedur pendaftaran KKL atau PPL?",
            "Apa saja dokumen yang diperlukan untuk KKL atau PPL?",
            "Bagaimana penilaian kegiatan KKL atau PPL?",
            "Kapan jadwal pelaksanaan KKL atau PPL?",
            "Apakah KKL atau PPL wajib bagi mahasiswa?",
        ],
    },
]


# ---------------------------------------------------------------------------
# Pemuatan data
# ---------------------------------------------------------------------------
def index_ready() -> bool:
    return all((config.INDEX / name).exists() for name in INDEX_FILES)


@st.cache_resource(show_spinner="Memuat indeks dan model...")
def load_rag() -> RAG:
    return RAG()


def load_meta() -> dict:
    path = config.INDEX / "meta.json"
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def load_questions() -> list[dict]:
    path = config.EVAL / "evaluation_questions.json"
    if not path.exists():
        return []
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return []


def load_eval_table() -> pd.DataFrame:
    eval_path = config.EVAL / "manual_evaluation.csv"
    if eval_path.exists():
        table = pd.read_csv(eval_path, dtype=str).fillna("")
        for column in EVAL_COLUMNS:
            if column not in table.columns:
                table[column] = ""
        return table[EVAL_COLUMNS]

    questions = load_questions()
    if questions:
        return pd.DataFrame(
            [
                {
                    "Nomor": str(item.get("no", n)),
                    "Pertanyaan": item.get("pertanyaan", ""),
                    "Jawaban chatbot": "",
                    "Jawaban acuan": item.get("jawaban_acuan", ""),
                    "Ketepatan": "",
                    "Relevansi sumber": "",
                    "Kesesuaian konteks": "",
                    "Catatan": "",
                }
                for n, item in enumerate(questions, 1)
            ]
        )
    return pd.DataFrame(columns=EVAL_COLUMNS)


def default_llm_model() -> str:
    """Model awal dari konfigurasi, termasuk default Gemini."""
    model = config.LLM_MODEL
    if (
        not model
        and config.LLM_BASE_URL.rstrip("/")
        == config.GEMINI_BASE_URL.rstrip("/")
    ):
        model = config.DEFAULT_GEMINI_MODEL
    return model


def current_llm_settings() -> LLMSettings:
    """Gabungkan pengaturan LLM tersimpan dengan nilai .env.

    Nilai dari halaman Pengaturan disimpan pada kunci non-widget agar tetap
    tersedia ketika pengguna berpindah halaman.
    """
    return resolve_llm_settings(
        st.session_state.get("llm_api_key_value", ""),
        st.session_state.get("llm_model_value", default_llm_model()),
        st.session_state.get("llm_base_value", config.LLM_BASE_URL),
    )


# ---------------------------------------------------------------------------
# Gaya dan komponen visual
# ---------------------------------------------------------------------------
def inject_styles() -> None:
    path = config.ROOT / "assets" / "style.css"
    if not path.exists():
        return
    css = path.read_text(encoding="utf-8")
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def system_status(rag: RAG) -> tuple[str, str]:
    limited = (
        rag.index is None
        or rag.embedder is None
        or rag.bm25 is None
        or rag.dense_error
        or rag.embed_error
        or rag.rerank_error
    )
    if limited:
        return "Sebagian fitur terbatas", "warn"
    return "Sistem siap", ""


def status_row(label: str, active: bool, note: str) -> str:
    dot = "" if active else " off"
    return (
        '<div class="na-status-row">'
        f'<span class="na-dot{dot}"></span>'
        f"<span>{html.escape(label)}</span>"
        f'<span class="na-status-note">{html.escape(note)}</span>'
        "</div>"
    )


def stat_card(value: object, label: str) -> str:
    return (
        '<div class="na-stat">'
        f'<div class="na-stat-value">{html.escape(str(value))}</div>'
        f'<div class="na-stat-label">{html.escape(label)}</div>'
        "</div>"
    )


def render_prompt_grid(key_prefix: str) -> None:
    """Tampilkan 10 pertanyaan contoh sebagai kartu dua kolom."""
    number = 0
    with st.container(key=f"{key_prefix}_grid"):
        for group in SUGGESTED_PROMPTS:
            category = html.escape(group["category"])
            st.markdown(
                f'<div class="na-category">{category}</div>',
                unsafe_allow_html=True,
            )
            columns = st.columns(2, gap="medium")
            for column_index, question in enumerate(group["questions"]):
                number += 1
                label = f"{number:02d}   {question}"
                with columns[column_index % 2]:
                    if st.button(
                        label,
                        key=f"{key_prefix}_{number}",
                        width="stretch",
                        help="Klik untuk menanyakan ini ke Nusa Akademika",
                    ):
                        st.session_state["pending_prompt"] = question
                        st.rerun()


def render_welcome() -> None:
    st.markdown(
        textwrap.dedent(
            f"""
            <div class="na-welcome">
              <div class="na-welcome-icon">{APP_ICON}</div>
              <div class="na-eyebrow">Universitas Negeri Makassar</div>
              <h1 class="na-welcome-title">Halo! Selamat datang di Nusa Akademika.</h1>
              <p class="na-welcome-sub">Asisten Informasi Akademik Universitas Negeri Makassar.</p>
              <p class="na-welcome-desc">Anda dapat bertanya mengenai peraturan, layanan, administrasi, dan informasi akademik UNM. Jawaban disusun dari dokumen resmi dan disertai sumber yang dapat diperiksa.</p>
              <p class="na-welcome-guide">Mulai dengan salah satu pertanyaan berikut, atau tulis pertanyaan Anda sendiri di kolom chat.</p>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )
    render_prompt_grid("prompt")


# ---------------------------------------------------------------------------
# Saran pertanyaan kontekstual
# ---------------------------------------------------------------------------
def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (text or "").lower()).strip()


def _match_rule(text: str) -> dict | None:
    normalized = _norm(text)
    if not normalized:
        return None
    for rule in FOLLOWUP_RULES:
        if any(_norm(keyword) in normalized for keyword in rule["keywords"]):
            return rule
    return None


def _is_generic_followup(text: str) -> bool:
    normalized = _norm(text)
    if not normalized:
        return False
    generic_terms = (
        "jelaskan",
        "lanjut",
        "detail",
        "contoh",
        "mengapa",
        "kenapa",
        "terima kasih",
        "makasih",
        "apa lagi",
        "lalu",
        "oke",
        "baik",
    )
    return len(normalized.split()) <= 6 and any(
        term in normalized for term in generic_terms
    )


def suggest_followups(history: list[dict]) -> list[str]:
    """Saran deterministik dari topik pertanyaan terbaru dan riwayat.

    Tidak ada panggilan LLM tambahan. Saran di-cache per jumlah jawaban agar
    rerun biasa (mis. mengubah pengaturan) tidak mengacak chip. Bila topik
    tidak dapat dikenali, daftar kosong dikembalikan agar saran disembunyikan.
    """
    user_turns = [
        str(turn.get("content", "")).strip()
        for turn in history
        if turn.get("role") == "user" and str(turn.get("content", "")).strip()
    ]
    assistant_turns = sum(
        1 for turn in history if turn.get("role") == "assistant"
    )

    if (
        st.session_state.get("followup_turn") == assistant_turns
        and "last_followups" in st.session_state
    ):
        return st.session_state.get("last_followups", [])

    def finish(suggestions: list[str]) -> list[str]:
        st.session_state["followup_turn"] = assistant_turns
        st.session_state["last_followups"] = suggestions
        return suggestions

    if not user_turns:
        return finish([])

    latest = user_turns[-1]
    rule = _match_rule(latest)
    if rule is None:
        if not _is_generic_followup(latest):
            return finish([])
        # Pertanyaan lanjutan yang umum tetap memakai topik sebelumnya.
        for previous in reversed(user_turns[:-1]):
            rule = _match_rule(previous)
            if rule:
                break
    if rule is None:
        return finish([])

    asked = {_norm(question) for question in user_turns}
    pool = [
        question
        for question in rule["suggestions"]
        if _norm(question) not in asked
    ]
    if not pool:
        st.session_state["shown_followups"] = []
        return finish([])

    shown = {
        question
        for question in st.session_state.get("shown_followups", [])
        if question in pool
    }
    fresh = [question for question in pool if question not in shown]
    if len(fresh) < 2:
        # Siklus saran untuk topik ini sudah habis; mulai lagi tanpa
        # mengulang pertanyaan yang sudah pernah ditanyakan.
        shown = set()
        fresh = pool

    selected = fresh[:3]
    st.session_state["shown_followups"] = list(shown | set(selected))
    return finish(selected)


def render_followup_chips(history: list[dict]) -> None:
    suggestions = suggest_followups(history)
    if not suggestions:
        return

    with st.container(key="followup_chips"):
        st.markdown(
            '<div class="na-chip-label">Pertanyaan lanjutan</div>',
            unsafe_allow_html=True,
        )
        columns = st.columns(len(suggestions), gap="small")
        for index, (column, question) in enumerate(zip(columns, suggestions)):
            with column:
                if st.button(
                    question,
                    key=f"followup_chip_{index}_{abs(hash(question))}",
                    width="stretch",
                    help="Klik untuk mengirim pertanyaan ini",
                ):
                    st.session_state["pending_prompt"] = question
                    st.rerun()


# ---------------------------------------------------------------------------
# Referensi dan sumber informasi
# ---------------------------------------------------------------------------
def _clean_text(text: object) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip()


def _group_sources(sources: list[dict]) -> list[dict]:
    """Kelompokkan sumber per dokumen, lalu per halaman.

    Urutan dokumen mengikuti kemunculan pertama pada hasil retrieval dan
    urutan halaman di dalam dokumen juga dipertahankan.
    """
    documents: list[dict] = []
    document_index: dict[str, dict] = {}

    for source in sources:
        name = str(source.get("nama") or "Dokumen")
        page_value = source.get("halaman")
        page = "" if page_value in (None, "", "?") else str(page_value)
        text = _clean_text(source.get("text"))
        url = str(source.get("url") or "").strip()
        category = _clean_text(source.get("kategori"))

        document = document_index.get(name)
        if document is None:
            document = {
                "nama": name,
                "url": url,
                "kategori": category,
                "locations": [],
            }
            document_index[name] = document
            documents.append(document)
        else:
            if not document["url"] and url:
                document["url"] = url
            if not document["kategori"] and category:
                document["kategori"] = category

        location = next(
            (item for item in document["locations"] if item["halaman"] == page),
            None,
        )
        if location is None:
            location = {"halaman": page, "texts": []}
            document["locations"].append(location)
        if text and text not in location["texts"]:
            location["texts"].append(text)

    return documents


def _source_count(documents: list[dict]) -> int:
    return sum(len(document["locations"]) for document in documents)


def _render_source_card(documents: list[dict]) -> None:
    for document in documents:
        name = html.escape(document["nama"])
        category = html.escape(document["kategori"])
        url = document["url"]
        if not url.startswith(("http://", "https://")):
            url = ""

        link_html = (
            f'<a class="na-ref-link" href="{html.escape(url, quote=True)}" '
            'target="_blank" rel="noopener noreferrer">Buka Dokumen</a>'
            if url
            else ""
        )
        category_html = (
            f'<div class="na-ref-meta">{category}</div>' if category else ""
        )

        locations = []
        for location in document["locations"]:
            page = html.escape(location["halaman"])
            page_html = (
                f'<span class="na-ref-page">Halaman {page}</span>' if page else ""
            )
            full_text = " … ".join(location["texts"]).strip()
            if not full_text:
                snippet_html = (
                    '<p class="na-ref-snippet na-ref-empty">'
                    "Cuplikan teks tidak tersedia untuk sumber ini."
                    "</p>"
                )
            else:
                short_text = full_text
                details_html = ""
                if len(full_text) > 320:
                    short_text = full_text[:320].rsplit(" ", 1)[0] + "…"
                    details_html = (
                        '<details class="na-ref-more">'
                        "<summary>Baca cuplikan lengkap</summary>"
                        f'<p class="na-ref-full">{html.escape(full_text)}</p>'
                        "</details>"
                    )
                snippet_html = (
                    f'<p class="na-ref-snippet">{html.escape(short_text)}</p>'
                    + details_html
                )
            locations.append(
                '<div class="na-ref-loc">'
                f'<div class="na-ref-loc-head">{page_html}</div>'
                f"{snippet_html}"
                "</div>"
            )

        st.markdown(
            (
                '<div class="na-ref-card">'
                '<div class="na-ref-head">'
                f'<span class="na-ref-icon">{DOC_ICON}</span>'
                '<div class="na-ref-id">'
                f'<div class="na-ref-name">{name}</div>'
                f"{category_html}"
                "</div>"
                f"{link_html}"
                "</div>"
                '<div class="na-ref-locations">'
                + "".join(locations)
                + "</div></div>"
            ),
            unsafe_allow_html=True,
        )


def show_sources(sources: list[dict]) -> None:
    if not sources:
        return

    documents = _group_sources(sources)
    count = _source_count(documents)
    if count == 0:
        return

    with st.expander(
        f"Referensi dan Sumber Informasi ({count} sumber)", expanded=False
    ):
        _render_source_card(documents)


def render_history(history: list[dict]) -> None:
    for turn in history:
        role = turn.get("role", "assistant")
        if role == "assistant":
            with st.chat_message("assistant", avatar=":material/school:"):
                st.markdown(ASSISTANT_LABEL, unsafe_allow_html=True)
                st.markdown(turn.get("content", ""))
                show_sources(turn.get("sources", []))
        else:
            with st.chat_message("user"):
                st.markdown(turn.get("content", ""))


# ---------------------------------------------------------------------------
# Sidebar: identitas, navigasi, riwayat, status, dan pengaturan
# ---------------------------------------------------------------------------
def reset_conversation() -> None:
    st.session_state["history"] = []
    st.session_state.pop("pending_prompt", None)
    st.session_state.pop("last_followups", None)
    st.session_state.pop("shown_followups", None)
    st.session_state.pop("followup_turn", None)
    st.session_state.pop("chat_input", None)


def render_sidebar_history(history: list[dict]) -> None:
    st.markdown(
        '<div class="na-side-title">Riwayat Percakapan</div>',
        unsafe_allow_html=True,
    )
    questions = [
        _clean_text(turn.get("content"))
        for turn in history
        if turn.get("role") == "user" and _clean_text(turn.get("content"))
    ]
    if not questions:
        st.markdown(
            '<p class="na-side-empty">Belum ada percakapan pada sesi ini.</p>',
            unsafe_allow_html=True,
        )
        return

    page = st.session_state.get("nav_page", "chat")
    recent = questions[-20:]
    with st.container(key="side_history_list"):
        for index, question in enumerate(recent):
            label = question if len(question) <= 78 else question[:77] + "…"
            active = page == "chat" and index == len(recent) - 1
            wrapper = f"history_row_{index}" + ("_active" if active else "")
            with st.container(key=wrapper):
                if st.button(
                    label,
                    key=f"history_btn_{index}_{abs(hash(question))}",
                    width="stretch",
                    help=question,
                ):
                    st.session_state["nav_page"] = "chat"
                    st.rerun()


def render_navigation() -> None:
    page = st.session_state.setdefault("nav_page", "chat")

    # Aksi utama ala sidebar chat modern: mulai percakapan baru.
    with st.container(key="nav_new"):
        if st.button(
            "Percakapan Baru",
            key="nav_btn_new",
            icon=":material/edit_square:",
            width="stretch",
            help="Mulai percakapan baru",
        ):
            reset_conversation()
            st.session_state["nav_page"] = "chat"
            st.rerun()

    items = [
        (
            "generation",
            "Uji Generasi",
            ":material/science:",
            "Uji retrieval, prompt, dan jawaban",
        ),
        (
            "evaluation",
            "Evaluasi Manual",
            ":material/bar_chart:",
            "Nilai jawaban pada skala 1–5",
        ),
        (
            "settings",
            "Pengaturan",
            ":material/settings:",
            "Status sistem, pengaturan pencarian, dan konfigurasi LLM",
        ),
    ]
    for key, label, icon, help_text in items:
        active = page == key
        wrapper = f"nav_{key}" + ("_active" if active else "")
        with st.container(key=wrapper):
            if st.button(
                label,
                key=f"nav_btn_{key}",
                icon=icon,
                width="stretch",
                help=help_text,
            ):
                st.session_state["nav_page"] = key
                st.rerun()


def render_sidebar() -> None:
    history = st.session_state.setdefault("history", [])

    with st.sidebar:
        with st.container(key="side_brand"):
            if st.button(
                "Nusa Akademika",
                key="nav_btn_home",
                icon=":material/school:",
                width="stretch",
                help="Buka Percakapan",
            ):
                st.session_state["nav_page"] = "chat"
                st.rerun()
            st.markdown(
                '<div class="na-side-tagline">'
                "Asisten Informasi Akademik UNM"
                "</div>",
                unsafe_allow_html=True,
            )

        render_navigation()
        render_sidebar_history(history)

        with st.container(key="side_delete"):
            if st.button(
                "Hapus percakapan",
                key="nav_btn_delete",
                icon=":material/delete:",
                width="stretch",
                help="Hapus riwayat percakapan pada sesi ini",
            ):
                reset_conversation()
                st.session_state["nav_page"] = "chat"
                st.rerun()

        with st.container(key="side_bottom"):
            st.markdown(
                (
                    '<div class="na-side-app">'
                    f'<div class="na-side-app-icon">{APP_ICON}</div>'
                    '<div class="na-side-app-text">'
                    "<strong>Nusa Akademika</strong>"
                    "<span>Asisten Informasi Akademik UNM</span>"
                    f"<span>Versi {APP_VERSION}</span>"
                    "</div></div>"
                ),
                unsafe_allow_html=True,
            )


# ---------------------------------------------------------------------------
# Header halaman alat
# ---------------------------------------------------------------------------
def render_page_head(eyebrow: str, title: str, description: str) -> None:
    st.markdown(
        textwrap.dedent(
            f"""
            <div class="na-page-head">
              <div class="na-eyebrow">{html.escape(eyebrow)}</div>
              <h1 class="na-page-title">{html.escape(title)}</h1>
              <p class="na-page-desc">{html.escape(description)}</p>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Percakapan
# ---------------------------------------------------------------------------
def stop_with_instructions(message: str) -> None:
    st.error(message)
    st.markdown(
        """
### Siapkan indeks terlebih dahulu

Jalankan perintah berikut di terminal dari folder proyek:

```powershell
.venv\\Scripts\\python.exe build_index.py --check   # cek unduhan
.venv\\Scripts\\python.exe build_index.py           # bangun indeks
```

Setelah selesai, muat ulang halaman ini (**R** atau refresh browser).
"""
    )
    st.stop()


def stream_with_fallback(
    rag: RAG,
    query: str,
    sources: list[dict],
    settings,
    history: list[dict] | None = None,
) -> tuple[Iterator[str], dict]:
    """Streaming LLM; otomatis jatuh ke jawaban ekstraktif bila gagal."""
    state: dict = {"error": "", "produced": False}

    def generate() -> Iterator[str]:
        try:
            for token in rag.stream_answer(
                query, sources, history=history, settings=settings
            ):
                state["produced"] = True
                yield token
        except Exception as exc:
            state["error"] = format_llm_error(exc)
            if not state["produced"]:
                yield rag.extractive_answer(query, sources)
            else:
                yield (
                    "\n\n> ⚠️ **Koneksi LLM terputus.** "
                    "Jawaban di atas mungkin belum lengkap."
                )

    return generate(), state


def process_prompt(
    rag: RAG,
    settings,
    top_k: int,
    history: list[dict],
    prompt: str,
) -> None:
    prompt = (prompt or "").strip()
    if not prompt:
        return

    with st.chat_message("user"):
        st.markdown(prompt)

    # Sapaan/ucapan singkat tidak perlu retrieval.
    reply = small_talk_reply(prompt)
    if reply:
        with st.chat_message("assistant", avatar=":material/school:"):
            st.markdown(ASSISTANT_LABEL, unsafe_allow_html=True)
            st.markdown(reply)
        history.append({"role": "user", "content": prompt, "sources": []})
        history.append({"role": "assistant", "content": reply, "sources": []})
        return

    sources: list[dict] = []
    answer = ""

    with st.chat_message("assistant", avatar=":material/school:"):
        st.markdown(ASSISTANT_LABEL, unsafe_allow_html=True)

        try:
            with st.spinner("Mencari referensi yang relevan..."):
                sources = rag.retrieve(prompt, history=history, top_k=top_k)
        except Exception as exc:
            answer = (
                "Maaf, terjadi kesalahan saat mencari dokumen. "
                f"Detail: {exc}"
            )
            st.error(answer)
        else:
            if not sources:
                answer = (
                    "Informasi tersebut tidak ditemukan dalam dokumen yang "
                    "tersedia. Coba gunakan kata kunci lain atau ajukan "
                    "pertanyaan yang lebih spesifik."
                )
                st.markdown(answer)
            elif settings.configured:
                generator, state = stream_with_fallback(
                    rag, prompt, sources, settings, history=history
                )
                with st.spinner("Menyusun jawaban..."):
                    streamed = st.write_stream(generator)
                answer = str(streamed) if streamed else ""
                if not answer:
                    answer = rag.extractive_answer(prompt, sources)
                    st.markdown(answer)
                if state["error"]:
                    st.caption(f"Mode ekstraktif/gangguan LLM: {state['error']}")
            else:
                answer = rag.extractive_answer(prompt, sources)
                st.markdown(answer)
                st.caption(
                    "Mode ekstraktif aktif karena LLM belum dikonfigurasi. "
                    "Isi API key dan model di sidebar untuk jawaban yang lebih "
                    "natural."
                )

            show_sources(sources)

    history.append({"role": "user", "content": prompt, "sources": []})
    history.append(
        {
            "role": "assistant",
            "content": str(answer),
            "sources": sources,
        }
    )
    # Batasi riwayat agar prompt tetap ringan.
    limit = config.MAX_HISTORY_TURNS * 2
    if len(history) > limit:
        del history[: len(history) - limit]


def render_chat(rag: RAG, settings, top_k: int) -> None:
    history = st.session_state.setdefault("history", [])
    pending = st.session_state.pop("pending_prompt", None)

    with st.container(key="chat_shell"):
        if not history and not pending:
            render_welcome()
        else:
            render_history(history)

        if history:
            render_followup_chips(history)

    # Input percakapan harus berada di area utama (bukan di dalam container)
    # agar Streamlit menempelkannya ke dasar viewport, termasuk setelah
    # pertanyaan atau saran diklik.
    prompt = st.chat_input(CHAT_PLACEHOLDER, key="chat_input")

    submitted = pending or prompt
    if submitted:
        process_prompt(rag, settings, top_k, history, str(submitted))
        st.rerun()


# ---------------------------------------------------------------------------
# Uji generasi
# ---------------------------------------------------------------------------
def render_generation(rag: RAG, settings, top_k: int) -> None:
    render_page_head(
        "Alat Pengujian",
        "Uji Generasi",
        "Periksa proses retrieval hybrid + reranker, konteks dan prompt yang "
        "dikirim ke LLM, serta jawaban yang dihasilkan. Gunakan halaman ini "
        "untuk memisahkan masalah pencarian dari masalah generasi.",
    )

    with st.container(key="gen_form_panel"):
        st.markdown(
            '<div class="na-section-label">Pertanyaan</div>',
            unsafe_allow_html=True,
        )
        question = st.text_area(
            "Pertanyaan",
            key="gen_question",
            height=140,
            placeholder=(
                "Contoh: Apa persyaratan akademik untuk menyelesaikan studi "
                "sarjana?"
            ),
            label_visibility="collapsed",
        )

        st.markdown(
            '<div class="na-section-label">Opsi pengujian</div>',
            unsafe_allow_html=True,
        )
        col_a, col_b = st.columns(2, gap="medium")
        with col_a:
            show_context = st.checkbox(
                "Tampilkan konteks hasil retrieval",
                value=True,
                key="gen_context",
            )
            show_prompt = st.checkbox(
                "Tampilkan prompt lengkap",
                value=False,
                key="gen_prompt",
            )
        with col_b:
            use_llm = st.checkbox(
                "Gunakan LLM (streaming)",
                value=settings.configured,
                disabled=not settings.configured,
                key="gen_llm",
            )
            show_extractive = st.checkbox(
                "Tampilkan jawaban ekstraktif pembanding",
                value=False,
                key="gen_extractive",
            )

        if not settings.configured:
            st.info(
                "LLM belum dikonfigurasi. Uji generasi akan memakai mode "
                "ekstraktif dari kutipan dokumen."
            )

        run_test = st.button(
            "Jalankan Uji Generasi",
            type="primary",
            icon=":material/play_arrow:",
            width="stretch",
        )

    if run_test:
        query = (question or "").strip()
        if not query:
            st.warning("Isi pertanyaan terlebih dahulu.")
        else:
            started = time.perf_counter()
            with st.spinner("Mencari potongan dokumen (hybrid + reranker)..."):
                sources = rag.retrieve(query, top_k=top_k)
            retrieval_time = time.perf_counter() - started

            if not sources:
                st.session_state.pop("gen_result", None)
                st.warning(
                    "Tidak ada potongan dokumen yang cocok. Coba kata kunci "
                    "lain."
                )
            else:
                used_llm = bool(use_llm and settings.configured)
                result = {
                    "query": query,
                    "sources": sources,
                    "retrieval_time": retrieval_time,
                    "used_llm": used_llm,
                    "answer": None,
                    "generation_time": None,
                    "error": "",
                }
                if not used_llm:
                    result["answer"] = rag.extractive_answer(query, sources)
                st.session_state["gen_result"] = result

    result = st.session_state.get("gen_result")
    if not result:
        return

    sources = result.get("sources", [])
    query = result.get("query", "")
    pages = {
        (source.get("nama"), source.get("halaman")) for source in sources
    }
    generation_time = result.get("generation_time")

    with st.container(key="gen_result_panel"):
        st.markdown(
            '<div class="na-section-label">Hasil pengujian</div>',
            unsafe_allow_html=True,
        )
        stats = [
            stat_card(len(sources), "Potongan terambil"),
            stat_card(len(pages), "Dokumen / halaman"),
            stat_card(
                f"{result.get('retrieval_time', 0):.2f} s", "Waktu retrieval"
            ),
        ]
        if generation_time is not None:
            stats.append(stat_card(f"{generation_time:.2f} s", "Waktu generasi"))
        stat_class = " four" if len(stats) == 4 else ""
        st.markdown(
            f'<div class="na-stat-row{stat_class}">'
            + "".join(stats)
            + "</div>",
            unsafe_allow_html=True,
        )

        with st.expander(
            "Konteks yang dikirim ke LLM", expanded=show_context
        ):
            st.text(rag.build_context(sources))

        if show_prompt:
            with st.expander("Prompt LLM", expanded=False):
                for message in rag.build_messages(query, sources):
                    st.markdown(f"**{message['role']}**")
                    st.text(message["content"][:8000])

        if result.get("used_llm") and result.get("answer") is None:
            st.markdown(
                '<div class="na-result-title">Jawaban LLM</div>',
                unsafe_allow_html=True,
            )
            started = time.perf_counter()
            generator, state = stream_with_fallback(
                rag, query, sources, settings
            )
            with st.spinner("Menyusun jawaban..."):
                streamed = st.write_stream(generator)
            answer = str(streamed) if streamed else ""
            if not answer:
                answer = rag.extractive_answer(query, sources)
                st.markdown(answer)
            result["answer"] = answer
            result["generation_time"] = time.perf_counter() - started
            result["error"] = state["error"]
            st.session_state["gen_result"] = result
            if state["error"]:
                st.warning(state["error"])
        else:
            title = (
                "Jawaban LLM"
                if result.get("used_llm")
                else "Jawaban ekstraktif"
            )
            st.markdown(
                f'<div class="na-result-title">{title}</div>',
                unsafe_allow_html=True,
            )
            st.markdown(result.get("answer") or "")

        if show_extractive and result.get("used_llm"):
            with st.expander("Jawaban ekstraktif pembanding", expanded=False):
                st.markdown(rag.extractive_answer(query, sources))

        show_sources(sources)


# ---------------------------------------------------------------------------
# Evaluasi manual
# ---------------------------------------------------------------------------
def render_evaluation(rag: RAG, settings, top_k: int) -> None:
    render_page_head(
        "Penilaian Kualitas",
        "Evaluasi Manual",
        "Jalankan pertanyaan uji, lalu nilai jawaban pada skala 1–5 untuk "
        "ketepatan, relevansi sumber, dan kesesuaian konteks. Hasil tersimpan "
        "di evaluation/manual_evaluation.csv.",
    )

    done_message = st.session_state.pop("eval_done", "")
    if done_message:
        st.success(done_message)

    eval_path = config.EVAL / "manual_evaluation.csv"
    if "eval_table" not in st.session_state:
        st.session_state["eval_table"] = load_eval_table()

    table = st.session_state["eval_table"]
    for column in EVAL_COLUMNS:
        if column not in table.columns:
            table[column] = ""
    table = table[EVAL_COLUMNS]
    st.session_state["eval_table"] = table

    answered = sum(
        1 for value in table["Jawaban chatbot"] if str(value).strip()
    )

    # 1. Dataset dan konfigurasi evaluasi
    with st.container(key="eval_setup_panel"):
        st.markdown(
            '<div class="na-section-label">1. Dataset dan konfigurasi evaluasi</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            '<div class="na-stat-row three">'
            + stat_card(len(table), "Total pertanyaan")
            + stat_card(answered, "Sudah dijawab")
            + stat_card(max(0, len(table) - answered), "Belum dijawab")
            + "</div>",
            unsafe_allow_html=True,
        )
        st.caption(
            f"Dataset: {eval_path.relative_to(config.ROOT)} · "
            f"{len(table)} pertanyaan"
        )

        overwrite = st.checkbox(
            "Timpa jawaban yang sudah ada (jalankan ulang semua)",
            value=False,
            key="eval_overwrite",
        )
        run_answers = st.button(
            "Jalankan Jawaban",
            type="primary",
            icon=":material/play_arrow:",
            width="stretch",
        )

    # 2. Pelaksanaan evaluasi
    st.markdown(
        '<div class="na-section-label">2. Pelaksanaan evaluasi</div>',
        unsafe_allow_html=True,
    )
    if run_answers:
        pending = (
            list(table.index)
            if overwrite
            else [
                index
                for index in table.index
                if not str(table.at[index, "Jawaban chatbot"]).strip()
            ]
        )
        if not pending:
            st.info("Semua pertanyaan sudah memiliki jawaban chatbot.")
        else:
            with st.container(key="eval_progress_panel"):
                progress = st.progress(0.0)
                status = st.empty()
                failures = 0
                for n, index in enumerate(pending, 1):
                    question = str(table.at[index, "Pertanyaan"])
                    status.write(
                        f"Menjawab nomor {table.at[index, 'Nomor']} "
                        f"({n}/{len(pending)})…"
                    )
                    try:
                        answer, sources = rag.answer(
                            question, settings=settings, top_k=top_k
                        )
                    except Exception as exc:
                        failures += 1
                        answer = f"Gagal menjawab: {format_llm_error(exc)}"
                        sources = []
                    source_text = "; ".join(
                        f'{source.get("nama", "Dokumen")} hlm. '
                        f'{source.get("halaman", "?")}'
                        for source in sources
                    )
                    table.at[index, "Jawaban chatbot"] = (
                        f"{answer}\n\nDiambil: {source_text}"
                        if source_text
                        else answer
                    )
                    table.to_csv(eval_path, index=False)
                    progress.progress(n / len(pending))

                st.session_state["eval_table"] = table
                st.session_state["eval_editor_version"] = (
                    st.session_state.get("eval_editor_version", 0) + 1
                )
                if failures:
                    st.session_state["eval_done"] = (
                        f"Selesai dengan {failures} kegagalan dari "
                        f"{len(pending)} pertanyaan. Periksa pengaturan LLM."
                    )
                else:
                    st.session_state["eval_done"] = (
                        f"Selesai menjalankan {len(pending)} pertanyaan."
                    )
                st.rerun()
    else:
        st.markdown(
            '<div class="na-hint">Klik <strong>Jalankan Jawaban</strong> untuk '
            "membuat jawaban bagi pertanyaan yang belum terisi. Progres akan "
            "ditampilkan di bagian ini.</div>",
            unsafe_allow_html=True,
        )

    # 3. Hasil dan metrik evaluasi
    st.markdown(
        '<div class="na-section-label">3. Hasil dan metrik evaluasi</div>',
        unsafe_allow_html=True,
    )
    with st.container(key="eval_results_panel"):
        version = st.session_state.setdefault("eval_editor_version", 0)
        edited = st.data_editor(
            table,
            hide_index=True,
            width="stretch",
            num_rows="fixed",
            key=f"eval_editor_{version}",
            column_config={
                "Nomor": st.column_config.TextColumn("No", width="small"),
                "Pertanyaan": st.column_config.TextColumn(
                    "Pertanyaan", width="large"
                ),
                "Jawaban chatbot": st.column_config.TextColumn(
                    "Jawaban chatbot", width="large"
                ),
                "Jawaban acuan": st.column_config.TextColumn(
                    "Jawaban acuan", width="medium"
                ),
                "Ketepatan": st.column_config.NumberColumn(
                    "Ketepatan",
                    min_value=1,
                    max_value=5,
                    step=1,
                    width="small",
                    help="Skala 1–5",
                ),
                "Relevansi sumber": st.column_config.NumberColumn(
                    "Relevansi sumber",
                    min_value=1,
                    max_value=5,
                    step=1,
                    width="small",
                    help="Skala 1–5",
                ),
                "Kesesuaian konteks": st.column_config.NumberColumn(
                    "Kesesuaian konteks",
                    min_value=1,
                    max_value=5,
                    step=1,
                    width="small",
                    help="Skala 1–5",
                ),
                "Catatan": st.column_config.TextColumn(
                    "Catatan", width="medium"
                ),
            },
        )
        st.session_state["eval_table"] = edited

        if not edited.empty:
            st.markdown(
                '<div class="na-metric-label">Rata-rata penilaian (skala 1–5)</div>',
                unsafe_allow_html=True,
            )
            score_columns = st.columns(len(SCORE_COLUMNS))
            for column, container in zip(SCORE_COLUMNS, score_columns):
                values = pd.to_numeric(edited[column], errors="coerce").dropna()
                container.metric(
                    column,
                    f"{values.mean():.2f}" if len(values) else "—",
                    help=f"{len(values)} penilaian terisi",
                )

        save_col, download_col = st.columns(2, gap="medium")
        if save_col.button("Simpan Evaluasi", width="stretch"):
            edited.to_csv(eval_path, index=False)
            st.session_state["eval_table"] = edited
            st.success("Evaluasi tersimpan.")
        download_col.download_button(
            "Unduh CSV",
            data=edited.to_csv(index=False).encode("utf-8"),
            file_name="manual_evaluation.csv",
            mime="text/csv",
            width="stretch",
        )


# ---------------------------------------------------------------------------
# Pengaturan
# ---------------------------------------------------------------------------
def render_settings(rag: RAG) -> None:
    render_page_head(
        "Konfigurasi",
        "Pengaturan",
        "Status sistem, pengaturan pencarian, koneksi LLM, dan detail teknis "
        "aplikasi. Pengaturan ini tidak mengubah dokumen maupun indeks yang "
        "sudah dibangun.",
    )

    meta = load_meta()
    status_label, status_tone = system_status(rag)
    env_key_available = bool(config.LLM_API_KEY)

    with st.expander("Status sistem", expanded=True):
        st.markdown(
            f'<div class="na-inline-status{(" " + status_tone) if status_tone else ""}">'
            f'<span class="na-status-dot {status_tone}"></span>'
            f"{html.escape(status_label)}"
            "</div>",
            unsafe_allow_html=True,
        )

        indexed = sum(1 for item in rag.report if item.get("status") != "gagal")
        st.markdown(
            '<div class="na-stat-row">'
            + stat_card(f"{indexed}/{len(rag.report)}", "Dokumen terindeks")
            + stat_card(len(rag.chunks), "Potongan dokumen")
            + "</div>",
            unsafe_allow_html=True,
        )

        dense_ok = rag.index is not None and rag.embedder is not None
        bm25_ok = rag.bm25 is not None
        rerank_ok = rag.reranker is not None and not rag.rerank_error
        rrf_ok = dense_ok or bm25_ok
        st.markdown(
            '<div class="na-status-list">'
            + status_row("Dense E5", dense_ok, "Aktif" if dense_ok else "Nonaktif")
            + status_row("BM25", bm25_ok, "Aktif" if bm25_ok else "Nonaktif")
            + status_row(
                "Reranker", rerank_ok, "Aktif" if rerank_ok else "Nonaktif"
            )
            + status_row("RRF", rrf_ok, "Aktif" if rrf_ok else "Nonaktif")
            + "</div>",
            unsafe_allow_html=True,
        )

        created = meta.get("created")
        if created:
            try:
                stamp = datetime.fromisoformat(str(created)).strftime(
                    "%d %b %Y %H:%M"
                )
            except ValueError:
                stamp = str(created)
            st.caption(f"Indeks dibangun: {stamp}")

    with st.expander("Konfigurasi LLM", expanded=not env_key_available):
        st.session_state.setdefault("llm_api_key_value", "")
        st.session_state.setdefault("llm_model_value", default_llm_model())
        st.session_state.setdefault("llm_base_value", config.LLM_BASE_URL)

        api_key_input = st.text_input(
            "API key",
            value=st.session_state["llm_api_key_value"],
            type="password",
            placeholder=(
                "Sudah diisi dari .env (kosongkan untuk memakai nilai itu)"
                if env_key_available
                else "Masukkan API key"
            ),
            key="settings_api_key",
            help="Nilai dari .env dipakai bila kolom ini kosong.",
        )
        st.session_state["llm_api_key_value"] = api_key_input.strip()

        model_input = st.text_input(
            "Model",
            value=st.session_state["llm_model_value"],
            key="settings_model",
            help=(
                "Contoh Gemini: gemini-3.5-flash-lite. "
                "Contoh OpenAI: gpt-4o-mini."
            ),
        )
        st.session_state["llm_model_value"] = (
            model_input.strip() or default_llm_model()
        )

        base_input = st.text_input(
            "Base URL (opsional)",
            value=st.session_state["llm_base_value"],
            key="settings_base",
            help=(
                "Untuk Gemini gunakan "
                "https://generativelanguage.googleapis.com/v1beta/openai/"
            ),
        )
        st.session_state["llm_base_value"] = base_input.strip()

        settings = resolve_llm_settings(
            api_key_input, model_input, base_input
        )
        if settings.configured:
            st.markdown(
                '<div class="na-inline-status">'
                '<span class="na-status-dot"></span>'
                f"LLM aktif · <code>{html.escape(settings.model)}</code>"
                "</div>",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<div class="na-inline-status warn">'
                '<span class="na-status-dot warn"></span>'
                "Mode ekstraktif · LLM belum dikonfigurasi"
                "</div>",
                unsafe_allow_html=True,
            )

        col_test, col_clear = st.columns([1, 1], gap="small")
        with col_test:
            if st.button(
                "Tes Koneksi LLM", icon=":material/wifi_tethering:", width="stretch"
            ):
                if not settings.configured:
                    st.error("Isi API key dan model terlebih dahulu.")
                else:
                    try:
                        with st.spinner("Menghubungi penyedia LLM..."):
                            result = rag.test_llm(settings)
                        st.success(f"Koneksi berhasil. Respons uji: {result}")
                    except Exception as exc:
                        st.error(format_llm_error(exc))
        with col_clear:
            if st.button(
                "Kosongkan isian", icon=":material/restart_alt:", width="stretch"
            ):
                st.session_state["llm_api_key_value"] = ""
                st.session_state["llm_model_value"] = default_llm_model()
                st.session_state["llm_base_value"] = config.LLM_BASE_URL
                st.session_state.pop("settings_api_key", None)
                st.session_state.pop("settings_model", None)
                st.session_state.pop("settings_base", None)
                st.rerun()

    st.session_state.setdefault("top_k_value", config.TOP_CONTEXT)
    with st.expander("Pengaturan pencarian", expanded=False):
        top_k = st.slider(
            "Jumlah potongan konteks (Top-K)",
            min_value=3,
            max_value=8,
            value=st.session_state["top_k_value"],
            key="settings_top_k",
            help=(
                "Potongan utama yang diambil dari indeks. Potongan "
                "bersebelahan otomatis ditambahkan agar pasal tidak "
                "terpotong."
            ),
        )
        st.session_state["top_k_value"] = top_k
        st.caption(
            "Nilai lebih tinggi memberi konteks lebih banyak, tetapi "
            "jawaban bisa lebih lambat."
        )

    with st.expander("Detail teknis dan aplikasi", expanded=False):
        modes = []
        if rag.index is not None and rag.embedder is not None:
            modes.append("Dense E5")
        if rag.bm25 is not None:
            modes.append("BM25")
        if rag.reranker is not None and not rag.rerank_error:
            modes.append("Reranker")
        st.caption(
            "Retrieval: "
            + (" + ".join(modes) if modes else "tidak tersedia")
            + " · penggabungan RRF"
        )
        if rag.embed_error:
            st.caption(f"Embedding: {rag.embed_error[:200]}")
        if rag.dense_error:
            st.caption(f"FAISS: {rag.dense_error[:200]}")
        if rag.rerank_error:
            st.caption(f"Reranker: {rag.rerank_error[:200]}")

        if st.button(
            "Muat Ulang Indeks & Model",
            icon=":material/refresh:",
            width="stretch",
        ):
            load_rag.clear()
            st.rerun()

        report = pd.DataFrame(rag.report)
        if not report.empty:
            st.markdown(
                '<div class="na-side-label">Dokumen terindeks</div>',
                unsafe_allow_html=True,
            )
            st.dataframe(
                report,
                hide_index=True,
                width="stretch",
                height=260,
                column_config={
                    "no": st.column_config.NumberColumn("No", width="small"),
                    "nama": st.column_config.TextColumn(
                        "Dokumen", width="large"
                    ),
                    "status": st.column_config.TextColumn(
                        "Status", width="small"
                    ),
                    "catatan": st.column_config.TextColumn(
                        "Catatan", width="medium"
                    ),
                },
            )

        st.markdown(
            """
Nusa Akademika adalah asisten informasi akademik Universitas Negeri
Makassar. Jawaban diambil dari dokumen resmi UNM dan disertai nama dokumen
serta nomor halaman.

**Percakapan** — pencarian hybrid (E5 + BM25), penggabungan RRF bersama
reranker, lalu jawaban streaming dari LLM.

**Uji Generasi** — memperlihatkan potongan dokumen, konteks, prompt, dan
jawaban yang dihasilkan untuk memeriksa kualitas retrieval dan generasi.

**Evaluasi Manual** — menjalankan pertanyaan uji, menyimpan jawaban, dan
menyediakan kolom penilaian 1–5.

**Tanpa LLM** — chatbot memakai mode ekstraktif, yaitu menyusun jawaban dari
kalimat dokumen yang paling relevan.
"""
        )


# ---------------------------------------------------------------------------
# Halaman utama
# ---------------------------------------------------------------------------
inject_styles()

if not index_ready():
    st.error(
        "Indeks belum tersedia. Chatbot belum bisa mencari jawaban di dokumen."
    )
    stop_with_instructions(
        "Indeks belum tersedia. Chatbot belum bisa mencari jawaban di dokumen."
    )

try:
    rag = load_rag()
except Exception as exc:
    st.error("Sistem gagal dimuat.")
    st.exception(exc)
    stop_with_instructions(str(exc))

render_sidebar()
settings = current_llm_settings()
top_k = st.session_state.get("top_k_value", config.TOP_CONTEXT)

page = st.session_state.get("nav_page", "chat")
if page == "settings":
    render_settings(rag)
elif page == "generation":
    render_generation(rag, settings, top_k)
elif page == "evaluation":
    render_evaluation(rag, settings, top_k)
else:
    render_chat(rag, settings, top_k)

# app_minutes.py
# Streamlit + Gemini: Meeting Minutes Generator
# - Dark theme (hitam)
# - Report Types (Ringkasan, Key Point, Analisis Sentimen, Notulensi Rapat)
# - Analisis Peserta (robust JSON parsing + fallback heuristik)
# - Transcribe: faster-whisper (CTranslate2) / openai-whisper
# - Opsi Engine & Preset + Advanced (CPU threads, workers, VAD, normalisasi FFmpeg)
# - Hidden Cache transkrip + Sidebar History (hindari re-transcribe)
# - Diagnostik waktu proses + RTF
# - Export DOCX/PDF (+ optional Google Docs)
# - Chat Rapat (QA berbasis transkrip panjang, 2-langkah: per-chunk -> gabung)

import os
import io
import json
import re
import time
import shlex
import uuid
import hashlib
import tempfile
import subprocess
import contextlib
from datetime import datetime
from pathlib import Path
from typing import Optional, Tuple, Dict, List

import streamlit as st
st.set_page_config(page_title="Meeting Minutes Generator (Gemini)", page_icon="📝", layout="wide")
from dotenv import load_dotenv
import google.generativeai as genai
import PyPDF2

# ================== Report type templates (Indonesian) ==================
REPORT_TEMPLATES: Dict[str, str] = {
    "Ringkasan": """Buat ringkasan singkat hasil rapat dalam bahasa Indonesia.
- Soroti topik utama, keputusan kunci, metrik/angka penting, dan langkah lanjut.
- Maksimal 8 bullet untuk Executive Summary.""",

    "Key Point": """Ubah hasil rapat menjadi poin-poin penting yang padat.
- Pecah menjadi bullet points tematik (Topik/Agenda).
- Cantumkan keputusan, PIC (jika ada), dan tenggat secara ringkas.""",

    "Analisis Sentimen": """Lakukan analisis sentimen terkait pembahasan rapat.
- Identifikasi nada/emosi umum (positif/negatif/netral) dan tingkat keyakinan.
- Kelompokkan area kesepakatan/ketidaksepakatan.
- Sebutkan kekhawatiran/isu utama dan rekomendasi komunikasi/tindak lanjut.""",

    "Notulensi Rapat": """Buat notulensi rapat formal dalam bahasa Indonesia dengan struktur:
1) Agenda & Ringkasan Diskusi (per agenda)
2) Keputusan
3) Action Items (Task, PIC, Due Date, Status awal 'Open')
4) Risiko/Blocker
5) Next Steps & Jadwal Rapat Berikutnya
Gunakan format yang rapi dan konsisten."""
}

# ================== Optional exporters ==================
try:
    import docx  # python-docx
except Exception:
    docx = None

HAS_PDF = True
try:
    from reportlab.pdfgen import canvas
    from reportlab.lib.pagesizes import letter
except Exception:
    HAS_PDF = False

def export_pdf(text: str) -> bytes:
    if not HAS_PDF:
        return text.encode("utf-8")
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=letter)
    width, height = letter
    x, y = 50, height - 50
    c.setFont("Helvetica-Bold", 14); c.drawString(x, y, "Meeting Minutes")
    y -= 24; c.setFont("Helvetica", 11)
    for line in text.splitlines():
        if y < 50:
            c.showPage(); y = height - 50; c.setFont("Helvetica", 11)
        max_chars = 95
        while len(line) > max_chars:
            c.drawString(x, y, line[:max_chars]); y -= 14
            if y < 50: c.showPage(); y = height - 50; c.setFont("Helvetica", 11)
            line = line[max_chars:]
        c.drawString(x, y, line); y -= 14
    c.save(); buf.seek(0)
    return buf.getvalue()

# ================== Transcribe Engines ==================
try:
    from faster_whisper import WhisperModel
    HAS_FAST = True
except Exception:
    HAS_FAST = False

try:
    import whisper as whisper_std
except Exception:
    whisper_std = None

def _has_cuda() -> bool:
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:
        return False

def _ffmpeg_exists() -> bool:
    try:
        subprocess.run(["ffmpeg", "-version"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        return True
    except Exception:
        return False

def _ffmpeg_normalize_to_wav16k(src_bytes: bytes, suffix=".tmp"):
    if not _ffmpeg_exists():
        return src_bytes
    in_path = Path(tempfile.mktemp(suffix=suffix))
    out_path = Path(tempfile.mktemp(suffix=".wav"))
    in_path.write_bytes(src_bytes)
    cmd = [
        "ffmpeg", "-y", "-i", str(in_path),
        "-ac", "1", "-ar", "16000",
        "-af", "silenceremove=start_periods=1:start_silence=0.25:start_threshold=-40dB:"
               "end_periods=1:end_silence=0.5:end_threshold=-40dB",
        str(out_path)
    ]
    try:
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        data = out_path.read_bytes()
    except Exception:
        data = src_bytes
    finally:
        with contextlib.suppress(Exception):
            in_path.unlink(missing_ok=True)
        with contextlib.suppress(Exception):
            out_path.unlink(missing_ok=True)
    return data

@st.cache_resource(show_spinner=False)
def _load_faster_whisper_model(model_size: str = "base", device: str = "auto"):
    compute_type = "float16" if device == "cuda" else "int8_float16"
    return WhisperModel(model_size, device=device, compute_type=compute_type)

@st.cache_resource(show_spinner=False)
def _load_std_whisper_model(model_size: str = "base"):
    return whisper_std.load_model(model_size)

def _preset_params(engine: str, preset: str):
    if engine == "faster":
        if preset == "Cepat":
            return dict(beam_size=1, temperature=0.0)
        if preset == "Seimbang":
            return dict(beam_size=3, temperature=0.0)
        return dict(beam_size=5, temperature=0.0)
    else:
        if preset == "Cepat":
            return dict(beam_size=None, best_of=1, temperature=0.0)
        if preset == "Seimbang":
            return dict(beam_size=3, best_of=3, temperature=0.0)
        return dict(beam_size=5, best_of=5, temperature=0.0)

def transcribe_audio(
    file,
    engine_choice: str = "auto",
    model_size: str = "base",
    preset: str = "Seimbang",
    force_lang: str | None = None,
    cpu_threads: int = 8,
    num_workers: int = 2,
    enable_vad: bool = True,
    normalize_ffmpeg: bool = True,
) -> tuple[str, str]:
    os.environ["CT2_USE_CPU_THREADS"] = str(cpu_threads)
    raw_bytes = file.getvalue()
    norm_bytes = _ffmpeg_normalize_to_wav16k(raw_bytes, suffix=Path(file.name).suffix or ".tmp") if normalize_ffmpeg else raw_bytes
    wav_path = Path(tempfile.mktemp(suffix=".wav"))
    wav_path.write_bytes(norm_bytes)
    try_faster = (engine_choice in ("auto", "faster")) and HAS_FAST
    try_openai = (engine_choice in ("auto", "openai")) and (whisper_std is not None)
    if try_faster:
        dev = "cuda" if _has_cuda() else "cpu"
        params = _preset_params("faster", preset)
        try:
            model = _load_faster_whisper_model(model_size, dev)
            segments, info = model.transcribe(
                str(wav_path),
                beam_size=params["beam_size"],
                vad_filter=enable_vad,
                temperature=params["temperature"],
                language=force_lang,
                task="transcribe",
                num_workers=num_workers,
            )
            text = " ".join(s.text.strip() for s in segments if s.text)
            wav_path.unlink(missing_ok=True)
            return text.strip(), f"faster-whisper({model_size},{dev},{info.language or force_lang},{preset},threads={cpu_threads},workers={num_workers},vad={enable_vad},norm={normalize_ffmpeg})"
        except Exception as e:
            st.warning(f"faster-whisper gagal: {e}. Fallback ke openai-whisper...")
    if try_openai:
        params = _preset_params("openai", preset)
        try:
            model = _load_std_whisper_model(model_size)
            kw = dict(language=force_lang, task="transcribe", fp16=False, temperature=params["temperature"])
            if params["beam_size"] is not None:
                kw.update(beam_size=params["beam_size"], best_of=params["best_of"])
            result = model.transcribe(str(wav_path), **kw)
            wav_path.unlink(missing_ok=True)
            return (result.get("text", "").strip(),
                    f"openai-whisper({model_size},cpu,{preset},vad={enable_vad},norm={normalize_ffmpeg})")
        except Exception as e:
            st.error(f"openai-whisper gagal: {e}")
    wav_path.unlink(missing_ok=True)
    st.error("Tidak ada engine transcribe yang tersedia. Install:\n- pip install faster-whisper\n- atau pip install openai-whisper")
    return "", ""

# ================== Google Docs export (opsional) ==================
try:
    from google.oauth2.service_account import Credentials
    from googleapiclient.discovery import build
except Exception:
    Credentials = None
    build = None

def export_to_gdocs(sa_json_bytes: bytes, title: str, text: str) -> Optional[str]:
    if Credentials is None or build is None:
        st.warning("google-api-python-client belum terpasang.")
        return None
    try:
        creds = Credentials.from_service_account_info(
            json.loads(sa_json_bytes.decode("utf-8")),
            scopes=["https://www.googleapis.com/auth/documents","https://www.googleapis.com/auth/drive"]
        )
        docs = build("docs", "v1", credentials=creds)
        drive = build("drive", "v3", credentials=creds)
        doc = docs.documents().create(body={"title": title}).execute()
        doc_id = doc.get("documentId")
        docs.documents().batchUpdate(documentId=doc_id,
            body={"requests":[{"insertText":{"location":{"index":1},"text":text}}]}).execute()
        file = drive.files().get(fileId=doc_id, fields="webViewLink").execute()
        return file.get("webViewLink")
    except Exception as e:
        st.error(f"Gagal ekspor ke Google Docs: {e}")
        return None

# ================== Setup dasar & UI ==================
load_dotenv()

st.markdown("""
<style>
html, body, .stApp, [data-testid="stAppViewContainer"] { background-color: #000; color: #fff; }
.app-header { background:#000; color:#fff; padding:14px 18px; border-radius:6px; font-size:22px; font-weight:bold; margin-bottom:20px; }
[data-testid="stSidebar"] { background:#111 !important; color:#fff !important; }
.stTextInput, .stTextArea, .stSelectbox, .stFileUploader { background:#1a1a1a !important; color:#fff !important; }
.stTextInput input, .stTextArea textarea { background:#1a1a1a !important; color:#fff !important; }
.stButton>button { background:#333 !important; color:#fff !important; border-radius:6px; border:1px solid #555 !important; }
.stButton>button:hover { background:#444 !important; border-color:#777 !important; }
</style>
""", unsafe_allow_html=True)
st.markdown('<div class="app-header">📝 Meeting Minutes Generator — Gemini</div>', unsafe_allow_html=True)

# Gemini
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    st.warning("Environment variable GEMINI_API_KEY belum diset.")
genai.configure(api_key=GEMINI_API_KEY)
MODEL_NAME = "gemini-1.5-flash"

# ================== I/O util ==================
def read_pdf(file) -> str:
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(file.getvalue()); p = tmp.name
        text = []
        with open(p, "rb") as f:
            reader = PyPDF2.PdfReader(f)
            for page in reader.pages:
                text.append(page.extract_text() or "")
        os.unlink(p)
        return "\n".join(text).strip()
    except Exception as e:
        st.error(f"Gagal baca PDF: {e}")
        return ""

def read_docx(file) -> str:
    if docx is None:
        st.warning("python-docx belum terpasang. `pip install python-docx`.")
        return ""
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".docx") as tmp:
            tmp.write(file.getvalue()); p = tmp.name
        import docx as _docx
        d = _docx.Document(p); os.unlink(p)
        return "\n".join(par.text for par in d.paragraphs).strip()
    except Exception as e:
        st.error(f"Gagal baca DOCX: {e}")
        return ""

# ================== LLM helpers ==================
def chunk_text(text: str, max_chars: int = 24000):
    text = text.strip()
    if len(text) <= max_chars: return [text]
    chunks, cur, cur_len = [], [], 0
    for line in text.splitlines():
        if cur_len + len(line) + 1 > max_chars:
            chunks.append("\n".join(cur)); cur, cur_len = [], 0
        cur.append(line); cur_len += len(line) + 1
    if cur: chunks.append("\n".join(cur))
    return chunks

def run_gemini(transcript: str, report_instruction: str) -> str:
    if not transcript.strip(): return "Tidak ada transkrip/teks untuk diproses."
    system_prompt = f"""
Anda adalah asisten AI yang menghasilkan laporan rapat profesional dalam bahasa Indonesia.

Instruksi Laporan (ikuti dengan ketat):
{report_instruction}

Aturan umum:
- Gunakan heading dan bullet points yang rapi.
- Jaga konsistensi nama/PIC/tenggat; tandai tidak pasti dengan (TBD).
- Pertahankan angka/metric yang ada.
Berikut transkrip/catatan rapat:
"""
    model = genai.GenerativeModel(MODEL_NAME)
    parts = []
    for i, ch in enumerate(chunk_text(transcript), 1):
        prompt = system_prompt + f"\n---\n[Bagian {i}]\n{ch}"
        resp = model.generate_content(prompt)
        parts.append(resp.text)
    if len(parts) == 1:
        return parts[0]
    combine_prompt = "Gabungkan bagian-bagian berikut menjadi satu laporan final yang konsisten dan rapi."
    return model.generate_content(combine_prompt + "\n\n" + "\n\n".join(parts)).text

# ====== Analisis Peserta: parsing JSON robust + fallback ======
def _strip_code_fences(s: str) -> str:
    s = s.strip()
    s = re.sub(r"^```[a-zA-Z0-9]*\s*", "", s)
    s = re.sub(r"\s*```$", "", s)
    return s.strip()

def _extract_json_block(text: str) -> str:
    s = _strip_code_fences(text)
    start = s.find("{"); end = s.rfind("}")
    if start != -1 and end != -1 and end > start:
        return s[start:end+1]
    return s

def _parse_json_or_none(raw_text: str):
    try: return json.loads(raw_text)
    except Exception: return None

def _heuristic_participants(transcript: str) -> dict:
    honorific_names = re.findall(
        r"\b(?:Pak|Bu|Mas|Mbak|Mr|Mrs|Dr|Bapak|Ibu)\s+([A-Z][A-Za-zÀ-ÿ'.-]+(?:\s[A-Z][A-Za-zÀ-ÿ'.-]+)*)",
        transcript
    )
    two_caps = re.findall(
        r"\b([A-Z][a-zA-ZÀ-ÿ'.-]+(?:\s[A-Z][a-zA-ZÀ-ÿ'.-]+)+)\b",
        transcript
    )
    candidates = list({*honorific_names, *two_caps})
    rows = []
    for name in candidates[:30]:
        count = len(re.findall(rf"\b{re.escape(name)}\b", transcript))
        if count == 0: continue
        rows.append({
            "name": name,
            "role_inferred": "-",
            "mention_count": int(count),
            "sentiment": "netral",
            "summary": "",
            "action_items": []
        })
    return {"rows": rows}

def analyze_participants_with_gemini(transcript: str) -> Dict[str, any]:
    try:
        model = genai.GenerativeModel(MODEL_NAME, generation_config={"response_mime_type": "application/json"})
    except TypeError:
        model = genai.GenerativeModel(MODEL_NAME)

    instruction = """
Anda adalah extractor entitas peserta rapat.
Kembalikan JSON SAJA (tanpa teks lain) dgn skema:
{
  "rows": [
    {
      "name": "Nama Peserta",
      "role_inferred": "Peran (atau '-')",
      "mention_count": 0,
      "sentiment": "positif|negatif|netral",
      "summary": "Kontribusi/pendapat singkat",
      "action_items": ["tugas 1", "tugas 2"]
    }
  ]
}
Kaidah: satukan panggilan nama yang sama; isi '-' dan 0 jika tidak yakin.
"""
    chunks = chunk_text(transcript)
    text_payload = chunks[0] if len(chunks) == 1 else "\n".join(chunks[:3])
    resp = model.generate_content(instruction + "\n---\nTRANSKRIP:\n" + text_payload)
    raw = resp.text or ""
    parsed = _parse_json_or_none(_extract_json_block(raw))
    if parsed is None:
        try:
            repair_model = genai.GenerativeModel(MODEL_NAME, generation_config={"response_mime_type": "application/json"})
        except TypeError:
            repair_model = genai.GenerativeModel(MODEL_NAME)
        repaired = repair_model.generate_content(
            "Perbaiki output berikut menjadi JSON VALID sesuai skema. Kembalikan JSON SAJA.\n\n" + raw
        ).text or ""
        parsed = _parse_json_or_none(_extract_json_block(repaired))
        if parsed is not None:
            return {"raw": json.dumps(parsed, ensure_ascii=False, indent=2), "rows": parsed.get("rows", [])}
        raw = repaired
    if parsed is None:
        heur = _heuristic_participants(transcript)
        return {"raw": json.dumps(heur, ensure_ascii=False, indent=2), "rows": heur.get("rows", [])}
    return {"raw": json.dumps(parsed, ensure_ascii=False, indent=2), "rows": parsed.get("rows", [])}

# ====== Chat Rapat (QA atas transkrip panjang) ======
def qa_over_transcript(question: str, transcript: str) -> str:
    if not question.strip() or not transcript.strip():
        return "Pertanyaan atau transkrip kosong."
    model = genai.GenerativeModel(MODEL_NAME)
    chunk_answers = []
    chunks = chunk_text(transcript, max_chars=20000)
    for idx, ch in enumerate(chunks, 1):
        prompt = f"""
Anda adalah asisten QA. Jawab pertanyaan **hanya** berdasarkan teks berikut.
Jika tidak ada jawaban di teks ini, balas: N/A.

[CHUNK {idx}/{len(chunks)}]
{ch}

Pertanyaan:
{question}

Balasan (singkat, poin seperlunya; jika tidak ada jawaban: N/A):
"""
        ans = model.generate_content(prompt).text or ""
        ans = ans.strip()
        if ans and ans.upper() != "N/A":
            chunk_answers.append(f"[Dari Chunk {idx}] {ans}")
    if not chunk_answers:
        return "Maaf, aku tidak menemukan jawaban di transkrip."
    combine_prompt = f"""
Gabungkan jawaban-jawaban berikut menjadi satu jawaban final yang ringkas, jelas, dan konsisten.
Hanya gunakan informasi yang muncul di jawaban per-chunk di bawah ini.
Tambahkan bullet seperlunya, pertahankan angka/tanggal/nama, dan akhiri dengan 1–2 kalimat kesimpulan.

Jawaban per-chunk:
{chr(10).join(chunk_answers)}
"""
    final = model.generate_content(combine_prompt).text or ""
    return final.strip()

# ================== Hidden Cache Transkrip ==================
def _audio_hash(b: bytes) -> str:
    return hashlib.sha1(b).hexdigest()

def _now_str() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M")

def ensure_cache():
    if "transcripts_cache" not in st.session_state:
        # key -> {title, created_at, source, hash, text, words, duration_min}
        st.session_state.transcripts_cache = {}
    if "current_transcript_key" not in st.session_state:
        st.session_state.current_transcript_key = None

ensure_cache()

def save_transcript_to_cache(text: str, title: str, source: str = "-", hsh: str | None = None, duration_min: float | None = None) -> str:
    key = str(uuid.uuid4())
    st.session_state.transcripts_cache[key] = {
        "title": title.strip() or f"Transkrip {len(st.session_state.transcripts_cache)+1}",
        "created_at": _now_str(),
        "source": source,
        "hash": hsh,
        "text": text,
        "words": len((text or "").split()),
        "duration_min": float(duration_min) if duration_min else None,
    }
    st.session_state.current_transcript_key = key
    return key

def find_cache_by_hash(hsh: str) -> Optional[str]:
    for k, v in st.session_state.transcripts_cache.items():
        if v.get("hash") == hsh:
            return k
    return None

# ================== Sidebar ==================
with st.sidebar:
    st.header("📎 Upload")
    audio_file = st.file_uploader("Audio (mp3/wav/m4a)", type=["mp3","wav","m4a"])
    transcript_file = st.file_uploader("Transcript/Dokumen (txt/pdf/docx)", type=["txt","pdf","docx"])
    sa_json = st.file_uploader("Service Account JSON (opsional, Google Docs)", type=["json"])

    st.subheader("⚡ Transcribe Settings")
    engine_choice = st.selectbox("Engine", ["auto (prefer Faster)", "faster", "openai"], index=0)
    engine_choice = {"auto (prefer Faster)": "auto", "faster": "faster", "openai": "openai"}[engine_choice]
    model_size = st.selectbox("Model size", ["tiny","base","small","medium"], index=1)
    preset = st.selectbox("Preset", ["Cepat","Seimbang","Akurat"], index=1, help="Cepat=lebih cepat, Akurat=lebih teliti (lebih lambat)")
    lang_hint = st.selectbox("Language hint", ["auto","id","en"], index=0)
    lang = None if lang_hint == "auto" else lang_hint

    st.subheader("⚙️ Advanced Transcribe")
    cpu_threads = st.number_input("CPU threads (CPU mode)", min_value=1, max_value=64, value=8, step=1)
    num_workers = st.number_input("Num workers (FW)", min_value=1, max_value=16, value=2, step=1)
    enable_vad = st.checkbox("Enable VAD (cut silence)", value=True)
    normalize_ffmpeg = st.checkbox("Normalize with FFmpeg (16k mono + trim)", value=True)
    use_cache_if_match = st.checkbox("Gunakan cache jika audio sama", value=True, help="Deteksi otomatis audio yang sama via hash agar tidak transcribe ulang.")

    st.divider()
    st.header("🗂️ Transcript History")

    # Daftar history
    cache_items = [(k, v) for k, v in st.session_state.transcripts_cache.items()]
    cache_items.sort(key=lambda kv: kv[1]["created_at"], reverse=True)
    cache_labels = [f'{v["title"]}  —  {v["created_at"]}' for _, v in cache_items]
    selected_index = st.selectbox("Pilih transkrip tersimpan", list(range(len(cache_items))), format_func=lambda i: cache_labels[i] if cache_labels else "", index=0 if cache_items else 0) if cache_items else None

    col_hist1, col_hist2, col_hist3 = st.columns(3)
    with col_hist1:
        if cache_items and st.button("Load", use_container_width=True):
            key = cache_items[selected_index][0]
            st.session_state.current_transcript_key = key
            st.session_state["manual_override_load"] = True  # hint untuk area utama
    with col_hist2:
        if cache_items and st.button("Rename", use_container_width=True):
            key = cache_items[selected_index][0]
            new_name = st.text_input("Nama baru:", value=st.session_state.transcripts_cache[key]["title"], key="rename_title")
            do = st.button("Simpan Nama")
            if do:
                st.session_state.transcripts_cache[key]["title"] = new_name.strip() or st.session_state.transcripts_cache[key]["title"]
                st.rerun()
    with col_hist3:
        if cache_items and st.button("Delete", use_container_width=True):
            key = cache_items[selected_index][0]
            st.session_state.transcripts_cache.pop(key, None)
            if st.session_state.current_transcript_key == key:
                st.session_state.current_transcript_key = None
            st.rerun()

# ================== Area utama ==================
left, right = st.columns([1.05, 1], gap="large")

with left:
    st.subheader("1) Sumber Teks / Transkrip")
    # Jika user memilih dari history → muat ke transcript_text
    transcript_text = ""
    loaded_from_history = False
    if st.session_state.current_transcript_key and st.session_state.transcripts_cache.get(st.session_state.current_transcript_key):
        transcript_text = st.session_state.transcripts_cache[st.session_state.current_transcript_key]["text"]
        loaded_from_history = True

    # Manual notes override
    manual_notes = st.text_area("Paste catatan / transkrip (opsional)", value="" if loaded_from_history else "", height=180)
    if manual_notes.strip():
        transcript_text = manual_notes.strip()

    # File transcript
    if transcript_file is not None and not transcript_text:
        if transcript_file.type.endswith("plain"):
            transcript_text = transcript_file.getvalue().decode("utf-8", errors="ignore")
        elif transcript_file.name.lower().endswith(".pdf"):
            transcript_text = read_pdf(transcript_file)
        elif transcript_file.name.lower().endswith(".docx"):
            transcript_text = read_docx(transcript_file)

    # Audio → cek cache via hash → transcribe jika belum ada
    audio_duration_min = None
    if audio_file is not None and not transcript_text:
        raw = audio_file.getvalue()
        ahash = _audio_hash(raw)
        # coba ambil durasi
        try:
            tmp = Path(tempfile.mktemp()); tmp.write_bytes(raw)
            cmd = f'ffprobe -v quiet -print_format json -show_format "{tmp}"'
            out = subprocess.check_output(shlex.split(cmd))
            dur = float(json.loads(out)["format"]["duration"]); audio_duration_min = dur / 60.0
            tmp.unlink(missing_ok=True)
        except Exception:
            pass

        cached_key = find_cache_by_hash(ahash) if use_cache_if_match else None
        if cached_key:
            st.success("Menggunakan transkrip dari cache (audio yang sama terdeteksi).")
            st.session_state.current_transcript_key = cached_key
            transcript_text = st.session_state.transcripts_cache[cached_key]["text"]
        else:
            with st.status("Transcribing audio...", expanded=False) as s:
                t0 = time.time()
                txt, engine = transcribe_audio(
                    audio_file,
                    engine_choice=engine_choice,
                    model_size=model_size,
                    preset=preset,
                    force_lang=lang,
                    cpu_threads=cpu_threads,
                    num_workers=num_workers,
                    enable_vad=enable_vad,
                    normalize_ffmpeg=normalize_ffmpeg,
                )
                t1 = time.time()
                transcript_text = txt
                rtf = (t1 - t0) / (audio_duration_min * 60.0) if audio_duration_min else None
                if txt:
                    s.update(label=f"Transcribed with {engine or 'unknown'}", state="complete")
                    st.caption(f"Engine: {engine} | Waktu proses: {t1-t0:.1f}s" + (f" | RTF≈{rtf:.2f}" if rtf else ""))
                    # Auto-save ke cache
                    default_title = f"{Path(audio_file.name).stem} ({_now_str()})"
                    save_transcript_to_cache(txt, default_title, source="audio", hsh=ahash, duration_min=audio_duration_min)
                else:
                    s.update(label="Transcription skipped/failed", state="error")

    if not transcript_text:
        st.info("Berikan **salah satu**: pilih dari History (sidebar), audio (Faster/OpenAI Whisper), file transkrip/dokumen, atau paste catatan.")
    else:
        st.success(f"Transkrip siap. Panjang: {len(transcript_text.split())} kata")
        # Tombol simpan ke cache kalau sumbernya bukan dari audio cache auto
        with st.expander("💾 Simpan transkrip ini ke History"):
            default_title = f"Manual/Doc — { _now_str() }"
            name_to_save = st.text_input("Nama transkrip", value=default_title)
            if st.button("Simpan ke History"):
                save_transcript_to_cache(transcript_text, name_to_save, source="manual/doc")
                st.success("Tersimpan ke History.")
                st.rerun()

    st.subheader("2) Pilih Report Type")
    selected_types = st.multiselect(
        "Pilih satu atau lebih:",
        ["Ringkasan", "Key Point", "Analisis Sentimen", "Notulensi Rapat"],
        default=["Ringkasan"]
    )

    analyze_participants_flag = st.checkbox(
        "Jalankan analisis peserta juga",
        value=True,
        help="Identifikasi nama peserta, peran inferensi, jumlah penyebutan, sentimen, kontribusi, action items."
    )

    st.subheader("3) Generate with Gemini")
    can_generate = bool(transcript_text) and len(selected_types) > 0
    generate = st.button("🚀 Generate", type="primary", use_container_width=True, disabled=not can_generate)

with right:
    st.subheader("4) Hasil")
    results_placeholder = st.empty()

# ================== Proses LLM ==================
def run_reports_and_participants(transcript_text: str, selected_types: List[str], do_participants: bool):
    results: Dict[str, str] = {}
    participants: Dict[str, any] = {}
    with st.spinner("Meminta Gemini membuat laporan..."):
        for t in selected_types:
            results[t] = run_gemini(transcript_text, REPORT_TEMPLATES[t])
        if do_participants:
            participants = analyze_participants_with_gemini(transcript_text)
    return results, participants

results: Dict[str, str] = {}
participants: Dict[str, any] = {}
if generate and transcript_text and selected_types:
    results, participants = run_reports_and_participants(transcript_text, selected_types, analyze_participants_flag)

# ================== Tabs Output (Laporan, Peserta, Chat) ==================
tab_titles = []
if results: tab_titles += list(results.keys())
if participants: tab_titles += ["Analisis Peserta"]
if transcript_text: tab_titles += ["Chat Rapat"]

if tab_titles:
    tabs = st.tabs(tab_titles)

    # Tampilkan laporan
    t_idx = 0
    if results:
        for t in results.keys():
            with tabs[t_idx]:
                st.markdown(results[t] or "_(tidak ada output)_")
            t_idx += 1

    # Tampilkan analisis peserta
    if participants:
        with tabs[t_idx]:
            rows = participants.get("rows", [])
            if rows:
                import pandas as pd
                df = pd.DataFrame(rows, columns=["name","role_inferred","mention_count","sentiment","summary","action_items"])
                st.dataframe(df, use_container_width=True, hide_index=True)
            else:
                st.markdown("*Tidak ada peserta terdeteksi atau JSON gagal diurai.*")
            with st.expander("Raw JSON"):
                st.code(participants.get("raw",""), language="json")
        t_idx += 1

    # ====== Chat Rapat ======
    if transcript_text:
        with tabs[t_idx]:
            st.markdown("**Tanya isi rapat apa saja.** Aku akan menjawab berdasarkan transkrip yang ada.")
            if "chat_history" not in st.session_state:
                st.session_state.chat_history = []

            # Render history
            for msg in st.session_state.chat_history:
                with st.chat_message(msg["role"]):
                    st.markdown(msg["content"])

            user_q = st.chat_input("Tanyakan isi rapat…")
            if user_q:
                st.session_state.chat_history.append({"role": "user", "content": user_q})
                with st.chat_message("user"):
                    st.markdown(user_q)

                with st.chat_message("assistant"):
                    with st.spinner("Mencari jawaban di transkrip..."):
                        ans = qa_over_transcript(user_q, transcript_text)
                    st.markdown(ans)
                st.session_state.chat_history.append({"role": "assistant", "content": ans})

# ================== Ekspor ==================
if results or participants:
    st.divider()
    st.subheader("5) Export")

    choices = list(results.keys()) + (["Analisis Peserta (JSON)"] if participants else [])
    c1, c2, c3 = st.columns([1,1,2])
    with c1:
        target = st.selectbox("Pilih konten", choices)
    with c2:
        fmt = st.selectbox("Format", ["DOCX", "PDF"])

    def export_docx(text: str) -> bytes:
        if docx is None:
            return text.encode("utf-8")
        from docx import Document
        from docx.shared import Pt
        d = Document()
        d.styles["Normal"].font.name = "Calibri"; d.styles["Normal"].font.size = Pt(11)
        for line in text.splitlines(): d.add_paragraph(line)
        out = io.BytesIO(); d.save(out); out.seek(0); return out.read()

    if target == "Analisis Peserta (JSON)":
        export_text = participants.get("raw", json.dumps({"rows": []}, ensure_ascii=False, indent=2))
    else:
        export_text = results.get(target, "")

    with c3:
        if fmt == "DOCX":
            data = export_docx(export_text)
            fname = f"minutes_{target.replace(' ','_').lower()}.docx" if docx else f"minutes_{target.replace(' ','_').lower()}.txt"
            st.download_button("💾 Download", data=data, file_name=fname, use_container_width=True)
        else:
            data = export_pdf(export_text)
            ext = "pdf" if HAS_PDF else "txt"
            fname = f"minutes_{target.replace(' ','_').lower()}.{ext}"
            st.download_button("💾 Download", data=data, file_name=fname, use_container_width=True)

    if st.checkbox("Export ke Google Docs (opsional)"):
        try:
            sa_up = st.sidebar.file_uploader("Service Account JSON (untuk Google Docs)", type=["json"], key="sa_for_export")
            if sa_up and st.button("📤 Export ke Google Docs", use_container_width=True):
                url = export_to_gdocs(sa_up.read(), f"[Minutes] {target}", export_text)
                if url:
                    st.success(f"Berhasil ekspor ke Google Docs: {url}")
        except Exception:
            st.caption("⚠️ Modul Google API belum terpasang.")

# ================== Catatan ==================
with st.expander("ℹ️ Catatan & Tips"):
    st.markdown("""
- **Hidden cache** menyimpan transkrip di memori sesi. Upload audio yang sama → otomatis pakai cache (no re-transcribe).
- **Sidebar History**: pilih transkrip lama, ganti nama, hapus, atau load ke area kerja.
- **Simpan ke History** juga tersedia untuk teks dari manual/Doc/Transkrip (tanpa audio).
- **Engine & Preset**: pilih di sidebar. *Cepat* + model `tiny/base` mempercepat transcribe.
- **Advanced**: atur CPU threads/num workers, VAD, dan normalisasi FFmpeg untuk performa.
- Jika **python-docx**/ReportLab tidak terpasang, ekspor akan fallback ke **.txt**.
""")

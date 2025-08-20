# bot_telegram.py
# Telegram bot: Meeting Minutes (Gemini) + Transcribe (faster-whisper/openai-whisper)
# Fitur:
# - Kirim voice note/audio (mp3/wav/m4a/ogg/oga/mp4) -> transkrip otomatis (cache per chat)
# - /history -> pilih transkrip lama
# - /report -> Ringkasan / Key Point / Analisis Sentimen / Notulensi
# - /participants -> analisis peserta (JSON by Gemini LLM)
# - /qa <pertanyaan> -> Q&A berdasarkan transkrip aktif
# - /export <tipe> <docx|pdf> -> kirim file hasil
# Catatan: butuh ffmpeg terpasang di OS.

import os, io, json, re, hashlib, tempfile, subprocess
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, Optional, Tuple

from dotenv import load_dotenv
load_dotenv()

import google.generativeai as genai

from telegram import (
    Update, InlineKeyboardMarkup, InlineKeyboardButton, InputFile
)
from telegram.ext import (
    ApplicationBuilder, CommandHandler, MessageHandler, CallbackQueryHandler,
    ContextTypes, filters
)

# ---------- Config ----------
BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
MODEL_NAME = "gemini-1.5-flash"

genai.configure(api_key=GEMINI_API_KEY)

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
- Sebutkan kekhawatiran/isu utama dan rekomendasi tindak lanjut.""",
    "Notulensi Rapat": """Buat notulensi rapat formal dalam bahasa Indonesia:
1) Agenda & Ringkasan Diskusi (per agenda)
2) Keputusan
3) Action Items (Task, PIC, Due Date, Status awal 'Open')
4) Risiko/Blocker
5) Next Steps & Jadwal Berikutnya."""
}

# ---------- Transcribe Engines ----------
try:
    from faster_whisper import WhisperModel
    HAS_FAST = True
except Exception:
    HAS_FAST = False

try:
    import whisper as whisper_std
except Exception:
    whisper_std = None

def _ffmpeg_exists() -> bool:
    try:
        subprocess.run(["ffmpeg", "-version"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        return True
    except Exception:
        return False

def _ffmpeg_to_wav16k(src_path: str) -> str:
    if not _ffmpeg_exists():
        return src_path
    out_path = tempfile.mktemp(suffix=".wav")
    cmd = [
        "ffmpeg","-y","-i", src_path,
        "-ac","1","-ar","16000",
        "-af","silenceremove=start_periods=1:start_silence=0.25:start_threshold=-40dB:"
              "end_periods=1:end_silence=0.5:end_threshold=-40dB",
        out_path
    ]
    try:
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        return out_path
    except Exception:
        return src_path

def _sha1(b: bytes) -> str:
    return hashlib.sha1(b).hexdigest()

async def transcribe_bytes(audio_bytes: bytes, filename_hint: str = "audio") -> Tuple[str, str]:
    in_path = tempfile.mktemp(suffix=Path(filename_hint).suffix or ".bin")
    Path(in_path).write_bytes(audio_bytes)
    wav_path = _ffmpeg_to_wav16k(in_path)

    if HAS_FAST:
        try:
            model = WhisperModel("base", device="cpu", compute_type="int8")
            segments, info = model.transcribe(wav_path, vad_filter=True)
            text = " ".join(s.text.strip() for s in segments if s.text)
            return text.strip(), f"faster-whisper(base,cpu,{info.language})"
        except Exception as e:
            print("faster-whisper error:", e)

    if whisper_std is not None:
        try:
            model = whisper_std.load_model("base")
            result = model.transcribe(wav_path, task="transcribe", fp16=False)
            return result.get("text","").strip(), "openai-whisper(base,cpu)"
        except Exception as e:
            print("openai-whisper error:", e)

    return "", "none"

# ---------- Gemini helpers ----------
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

def run_gemini_report(transcript: str, report_instruction: str) -> str:
    if not transcript.strip(): return "Tidak ada transkrip."
    model = genai.GenerativeModel(MODEL_NAME)
    parts = []
    sys = f"Instruksi Laporan:\n{report_instruction}\n\nGunakan bahasa Indonesia, rapi dan terstruktur.\nBerikut transkrip:"
    for i, ch in enumerate(chunk_text(transcript), 1):
        prompt = sys + f"\n---\n[Bagian {i}]\n{ch}"
        parts.append(model.generate_content(prompt).text)
    if len(parts) == 1: return parts[0]
    return model.generate_content("Gabungkan bagian berikut jadi laporan final:\n\n" + "\n\n".join(parts)).text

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

# ---------- Participants (LLM-only) ----------
def analyze_participants(transcript: str) -> dict:
    """Analisis peserta rapat dengan Gemini LLM (tanpa regex fallback)."""
    if not transcript.strip():
        return {"rows": []}

    instr = """
    Kembalikan JSON SAJA dengan skema:
    {"rows":[{"name":"...", "role_inferred":"-", "mention_count":0,
              "sentiment":"positif|negatif|netral",
              "summary":"...",
              "action_items":["..."]}]}

    - Jangan tulis teks lain di luar JSON.
    - Jika tidak ada peserta, kembalikan {"rows": []}.
    - Jika ragu isi '-' atau 0.
    """

    try:
        model = genai.GenerativeModel(MODEL_NAME)
        chunks = chunk_text(transcript, max_chars=20000)
        payload = chunks[0] if len(chunks) == 1 else "\n".join(chunks[:3])
        raw = model.generate_content(instr + "\n---\nTRANSKRIP:\n" + payload).text or "{}"
        parsed = _parse_json_or_none(_extract_json_block(raw))

        if parsed is None:
            repair_raw = model.generate_content(
                "Perbaiki agar valid JSON sesuai skema. Kembalikan JSON SAJA.\n\n" + raw
            ).text or "{}"
            parsed = _parse_json_or_none(_extract_json_block(repair_raw))

        return parsed or {"rows": []}

    except Exception as e:
        print("participants LLM error:", e)
        return {"rows": []}

# ---------- QA ----------
def qa_over_transcript(q: str, transcript: str) -> str:
    if not q.strip() or not transcript.strip():
        return "Pertanyaan atau transkrip kosong."
    model = genai.GenerativeModel(MODEL_NAME)
    chunks = chunk_text(transcript, max_chars=20000)
    partial = []
    for i, ch in enumerate(chunks, 1):
        p = f"Jawab **hanya** dari teks berikut. Jika tidak ada jawaban: N/A.\n[CHUNK {i}/{len(chunks)}]\n{ch}\n\nPertanyaan: {q}\nJawaban singkat:"
        ans = (model.generate_content(p).text or "").strip()
        if ans and ans.upper() != "N/A":
            partial.append(f"[Chunk {i}] {ans}")
    if not partial:
        return "Maaf, aku tidak menemukan jawabannya di transkrip."
    return (model.generate_content("Gabungkan jawaban berikut jadi final yang ringkas:\n\n" + "\n\n".join(partial)).text or "").strip()

# ---------- Exporters ----------
def export_docx(text: str) -> bytes:
    try:
        from docx import Document
        d = Document()
        for line in text.splitlines(): d.add_paragraph(line)
        buf = io.BytesIO(); d.save(buf); buf.seek(0); return buf.read()
    except Exception:
        return text.encode("utf-8")

def export_pdf(text: str) -> bytes:
    try:
        from reportlab.pdfgen import canvas
        from reportlab.lib.pagesizes import letter
        buf = io.BytesIO()
        c = canvas.Canvas(buf, pagesize=letter)
        w,h = letter; x,y = 50, h-50
        c.setFont("Helvetica-Bold", 14); c.drawString(x,y,"Meeting Minutes"); y-=24
        c.setFont("Helvetica", 11)
        for line in text.splitlines():
            if y<50: c.showPage(); y=h-50; c.setFont("Helvetica",11)
            while len(line)>95:
                c.drawString(x,y,line[:95]); y-=14; line=line[95:]
                if y<50: c.showPage(); y=h-50; c.setFont("Helvetica",11)
            c.drawString(x,y,line); y-=14
        c.save(); buf.seek(0); return buf.read()
    except Exception:
        return text.encode("utf-8")

# ---------- Memory ----------
MEM: Dict[int, Dict[str, Any]] = {}

def ensure_chat(chat_id: int):
    if chat_id not in MEM:
        MEM[chat_id] = {"active": None, "items": {}}

def add_transcript(chat_id: int, title: str, sha1: str, text: str) -> str:
    ensure_chat(chat_id)
    key = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    MEM[chat_id]["items"][key] = {"title": title, "ts": datetime.now().strftime("%Y-%m-%d %H:%M"), "sha1": sha1, "text": text}
    MEM[chat_id]["active"] = key
    return key

def find_by_hash(chat_id: int, sha1: str) -> Optional[str]:
    ensure_chat(chat_id)
    for k, v in MEM[chat_id]["items"].items():
        if v["sha1"] == sha1:
            return k
    return None

def get_active_text(chat_id: int) -> Optional[str]:
    ensure_chat(chat_id)
    key = MEM[chat_id]["active"]
    if not key: return None
    return MEM[chat_id]["items"][key]["text"]

# ---------- Telegram Handlers ----------
async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "Halo! Kirim voice note/audio untuk ditranskrip.\n"
        "Perintah:\n"
        "• /history – lihat & pilih transkrip lama\n"
        "• /report – buat Ringkasan/Key Point/Analisis Sentimen/Notulensi\n"
        "• /participants – analisis peserta (JSON)\n"
        "• /qa <pertanyaan> – tanya isi rapat\n"
        "• /export <tipe> <docx|pdf>"
    )

async def receive_audio(update: Update, context: ContextTypes.DEFAULT_TYPE):
    chat_id = update.effective_chat.id
    ensure_chat(chat_id)

    tgfile, fname, mime = None, "audio.bin", None
    msg = update.message
    if msg.voice:
        tgfile = await context.bot.get_file(msg.voice.file_id)
        fname  = "voice.ogg"; mime = "audio/ogg"
    elif msg.audio:
        tgfile = await context.bot.get_file(msg.audio.file_id)
        fname  = msg.audio.file_name or "audio.mp3"; mime = msg.audio.mime_type
    elif msg.document:
        doc = msg.document
        ext = Path(doc.file_name or "").suffix.lower()
        ok_ext = {".mp3",".m4a",".wav",".ogg",".oga",".flac",".aac",".mp4"}
        mime = (doc.mime_type or "").lower()
        looks_audio = (mime.startswith("audio/") or mime in {"video/mp4","application/octet-stream"} or ext in ok_ext)
        if looks_audio:
            tgfile = await context.bot.get_file(doc.file_id)
            fname  = doc.file_name or f"document{ext or '.bin'}"
        else:
            await msg.reply_text("Dokumen tidak terdeteksi sebagai audio.")
            return

    if not tgfile:
        await msg.reply_text("Tidak menemukan file audio pada pesan ini.")
        return

    print(f"[RECV] fname={fname} mime={mime}")
    data = await tgfile.download_as_bytearray()
    b = bytes(data); h = _sha1(b)

    cached_key = find_by_hash(chat_id, h)
    if cached_key:
        MEM[chat_id]["active"] = cached_key
        await msg.reply_text(f"Transkrip sudah ada (cache).")
        return

    await msg.reply_text("⏳ Men-transkrip audio…")
    text, engine = await transcribe_bytes(b, filename_hint=fname)
    if not text:
        await msg.reply_text("Transkrip gagal.")
        return

    title = f"{Path(fname).stem} ({datetime.now().strftime('%H:%M')})"
    add_transcript(chat_id, title, h, text)
    await msg.reply_text(f"✅ Transkrip tersimpan: {title}\nEngine: {engine}")

async def history_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    chat_id = update.effective_chat.id
    ensure_chat(chat_id)
    items = MEM[chat_id]["items"]
    if not items:
        await update.message.reply_text("Belum ada transkrip.")
        return
    buttons = []
    for k, v in sorted(items.items(), key=lambda kv: kv[1]["ts"], reverse=True):
        buttons.append([InlineKeyboardButton(f"{v['title']} • {v['ts']}", callback_data=f"sel:{k}")])
    await update.message.reply_text("Pilih transkrip:", reply_markup=InlineKeyboardMarkup(buttons))

async def on_callback(update: Update, context: ContextTypes.DEFAULT_TYPE):
    query = update.callback_query; await query.answer()
    data = query.data
    if data.startswith("sel:"):
        key = data.split(":",1)[1]
        chat_id = update.effective_chat.id
        ensure_chat(chat_id)
        if key in MEM[chat_id]["items"]:
            MEM[chat_id]["active"] = key
            await query.edit_message_text(f"Transkrip aktif: {MEM[chat_id]['items'][key]['title']}")
        else:
            await query.edit_message_text("Transkrip tidak ditemukan.")
    elif data.startswith("rep:"):
        kind = data.split(":",1)[1]
        chat_id = update.effective_chat.id
        text = get_active_text(chat_id)
        if not text:
            await query.edit_message_text("Transkrip tidak ada.")
            return
        await query.edit_message_text(f"⏳ Membuat laporan: {kind} …")
        report = run_gemini_report(text, REPORT_TEMPLATES[kind])
        MEM[chat_id]["last_report"] = { "kind": kind, "text": report }
        await context.bot.send_message(chat_id, f"✅ *{kind}*\n\n{report}", parse_mode="Markdown")

async def report_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    chat_id = update.effective_chat.id
    text = get_active_text(chat_id)
    if not text:
        await update.message.reply_text("Belum ada transkrip aktif.")
        return
    kb = InlineKeyboardMarkup([
        [InlineKeyboardButton("Ringkasan", callback_data="rep:Ringkasan"),
         InlineKeyboardButton("Key Point", callback_data="rep:Key Point")],
        [InlineKeyboardButton("Analisis Sentimen", callback_data="rep:Analisis Sentimen")],
        [InlineKeyboardButton("Notulensi Rapat", callback_data="rep:Notulensi Rapat")]
    ])
    await update.message.reply_text("Pilih tipe laporan:", reply_markup=kb)

async def participants_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    chat_id = update.effective_chat.id
    text = get_active_text(chat_id)
    if not text:
        await update.message.reply_text("Belum ada transkrip aktif.")
        return

    await update.message.reply_text("⏳ Menganalisis peserta…")
    data = analyze_participants(text)

    rows = data.get("rows", [])
    if not rows:
        await update.message.reply_text("Tidak ada peserta terdeteksi.")
        return

    # Format jadi bullet list
    lines = ["📊 *Analisis Peserta Rapat:*"]
    for p in rows:
        lines.append(
            f"\n👤 *{p.get('name','(tidak diketahui)')}*"
            f"\n   • Peran: {p.get('role_inferred','-')}"
            f"\n   • Jumlah disebut: {p.get('mention_count',0)}"
            f"\n   • Sentimen: {p.get('sentiment','-')}"
            f"\n   • Ringkasan: {p.get('summary','-')}"
        )
        if p.get("action_items"):
            for ai in p["action_items"]:
                lines.append(f"   • [Action] {ai}")

    pretty_text = "\n".join(lines)
    await update.message.reply_text(pretty_text, parse_mode="Markdown")

async def qa_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    chat_id = update.effective_chat.id
    text = get_active_text(chat_id)
    if not text:
        await update.message.reply_text("Belum ada transkrip aktif.")
        return
    q = " ".join(context.args)
    if not q:
        await update.message.reply_text("Gunakan /qa <pertanyaan>")
        return
    await update.message.reply_text(f"⏳ Menjawab pertanyaan…")
    ans = qa_over_transcript(q, text)
    await update.message.reply_text(ans)

async def export_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    chat_id = update.effective_chat.id
    if "last_report" not in MEM.get(chat_id, {}):
        await update.message.reply_text("Belum ada laporan.")
        return
    args = context.args
    if len(args)<1:
        await update.message.reply_text("Gunakan: /export <docx|pdf>")
        return
    fmt = args[0].lower()
    lr = MEM[chat_id]["last_report"]; fname = f"{lr['kind'].replace(' ','_')}.{fmt}"
    data = None
    if fmt=="docx": data = export_docx(lr["text"])
    elif fmt=="pdf": data = export_pdf(lr["text"])
    else: await update.message.reply_text("Hanya mendukung docx/pdf"); return
    await update.message.reply_document(document=InputFile(io.BytesIO(data), filename=fname))

# ---------- Main ----------
def main():
    app = ApplicationBuilder().token(BOT_TOKEN).build()
    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("history", history_cmd))
    app.add_handler(CommandHandler("report", report_cmd))
    app.add_handler(CommandHandler("participants", participants_cmd))
    app.add_handler(CommandHandler("qa", qa_cmd))
    app.add_handler(CommandHandler("export", export_cmd))
    app.add_handler(MessageHandler(filters.AUDIO | filters.VOICE | filters.Document.ALL, receive_audio))
    app.add_handler(CallbackQueryHandler(on_callback))
    print("Bot running…")
    app.run_polling()

if __name__ == "__main__":
    main()

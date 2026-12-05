from __future__ import annotations

import hashlib
import json
import os
import random
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import faiss
import numpy as np
from dotenv import load_dotenv
from openai import OpenAI
from sentence_transformers import SentenceTransformer

load_dotenv()

EMBEDDING_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"
CHAT_MODEL = "gpt-4o-mini"
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
GROQ_BASE_URL = "https://api.groq.com/openai/v1"

BASE_DIR = Path(__file__).resolve().parent
BIRD_PHOTOS_DIR = BASE_DIR / "bird_photos"
PHOTO_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp")

_LOCAL_EMBEDDER: Optional[SentenceTransformer] = None
_GROQ_MODEL_CACHE: Dict[str, str] = {}


def _get_local_embedder() -> SentenceTransformer:
    """延遲載入本機免費多語言 Embedding 模型（支援中文，不消耗 API 額度）。"""
    global _LOCAL_EMBEDDER
    if _LOCAL_EMBEDDER is None:
        _LOCAL_EMBEDDER = SentenceTransformer(EMBEDDING_MODEL)
    return _LOCAL_EMBEDDER


def _clean_llm_output(text: Optional[str]) -> str:
    """移除推理模型的 <think> 標籤；若思考未閉合導致截斷，回傳空字串觸發完整保底排版。"""
    raw = (text or "").strip()
    if not raw:
        return ""
    if "<think>" in raw and "</think>" in raw:
        return re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
    if "<think>" in raw and "</think>" not in raw:
        return ""
    return raw


def _create_chat_completion(
    client: OpenAI,
    model: str,
    messages: List[Dict[str, str]],
    temperature: float,
    max_tokens: int,
) -> str:
    """統一呼叫對話模型；抑制推理耗時並偵測 finish_reason='length'，避免輸出寫到一半被截斷。"""
    is_groq = "groq.com" in str(getattr(client, "base_url", "") or "")
    extra_body: Dict[str, Any] = {}
    if is_groq and any(k in model.lower() for k in ("qwen", "deepseek", "gpt-oss")):
        extra_body["reasoning_format"] = "hidden"
        extra_body["reasoning_effort"] = "none"

    try:
        kwargs: Dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if extra_body:
            kwargs["extra_body"] = extra_body
        res = client.chat.completions.create(**kwargs)
    except Exception:
        res = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )

    choice = res.choices[0]
    if getattr(choice, "finish_reason", None) == "length":
        return ""

    return _clean_llm_output(choice.message.content)


def _pick_available_groq_model(api_key: str) -> str:
    """向 Groq API 動態查詢該金鑰目前有權限存取的可用對話模型，避免因模型下架產生 404。"""
    if api_key in _GROQ_MODEL_CACHE:
        return _GROQ_MODEL_CACHE[api_key]

    temp_client = OpenAI(api_key=api_key, base_url=GROQ_BASE_URL)
    models_resp = temp_client.models.list()
    available_ids = [
        m.id for m in getattr(models_resp, "data", []) if getattr(m, "id", None)
    ]

    strict_excluded = ("whisper", "guard", "embed", "tts", "safeguard", "vision", "r1")
    chat_candidates = [
        mid
        for mid in available_ids
        if not any(kw in mid.lower() for kw in strict_excluded)
    ]

    if not chat_candidates:
        basic_excluded = ("whisper", "guard", "embed", "tts", "safeguard", "vision")
        chat_candidates = [
            mid
            for mid in available_ids
            if not any(kw in mid.lower() for kw in basic_excluded)
        ]

    if not chat_candidates:
        raise RuntimeError(
            f"此 Groq 金鑰目前沒有可用的對話模型，帳號回傳清單：{available_ids}"
        )

    preferred_patterns = (
        "llama-3.3",
        "llama-3.1",
        "llama-4",
        "gpt-oss",
        "llama",
        "gemma",
        "qwen",
    )
    chosen = chat_candidates[0]
    for pattern in preferred_patterns:
        matched = next((mid for mid in chat_candidates if pattern in mid.lower()), None)
        if matched:
            chosen = matched
            break

    _GROQ_MODEL_CACHE[api_key] = chosen
    print(f"🤖 已自動為此 Groq 金鑰選用可用模型：{chosen}")
    return chosen


def normalize_zh(text: str) -> str:
    """統一台/臺與空白，提升鳥名與別名比對準確率。"""
    return re.sub(r"\s+", "", text or "").replace("台", "臺").lower()


def find_bird_photo(
    bird_name: str,
    aliases: Optional[Dict[str, str]] = None,
    photos_dir: Path = BIRD_PHOTOS_DIR,
) -> Optional[Path]:
    """在 bird_photos 資料夾尋找對應鳥種照片（支援標準名稱、括號簡稱與俗名別名）。"""
    if not photos_dir.exists():
        return None

    candidates = [bird_name]
    base_name = re.sub(r"\(.*?\)", "", bird_name).strip()
    if base_name and base_name not in candidates:
        candidates.append(base_name)
    for p in re.findall(r"\((.*?)\)", bird_name):
        if p not in candidates:
            candidates.append(p)
    for alias, target in (aliases or {}).items():
        if target == bird_name and alias not in candidates:
            candidates.append(alias)

    norm_candidates = [normalize_zh(c) for c in candidates if c]
    files = [
        p
        for p in photos_dir.iterdir()
        if p.is_file() and p.suffix.lower() in PHOTO_EXTENSIONS
    ]
    stem_map = {normalize_zh(p.stem): p for p in files}
    for nc in norm_candidates:
        if nc in stem_map:
            return stem_map[nc]
    return None


def collect_bird_photos(
    bird_items: List[Tuple[str, str]],
    aliases: Optional[Dict[str, str]] = None,
    photos_dir: Path = BIRD_PHOTOS_DIR,
) -> List[Tuple[str, str]]:
    """依鳥種清單批次收集存在於資料夾中的照片與標題。"""
    gallery: List[Tuple[str, str]] = []
    for bird_name, caption in bird_items:
        photo_path = find_bird_photo(bird_name, aliases=aliases, photos_dir=photos_dir)
        if photo_path is not None:
            gallery.append((str(photo_path), caption))
    return gallery


def _resolve_api_config(
    api_key: Optional[str] = None, client: Optional[OpenAI] = None
) -> Tuple[str, Optional[str], str, str]:
    """依據金鑰格式（OpenAI、OpenRouter sk-or- 或 Groq gsk_）自動決定 base_url 與可用模型名稱。"""
    resolved_key = (api_key or os.getenv("OPENAI_API_KEY") or "").strip()
    env_base_url = (os.getenv("OPENAI_BASE_URL") or "").strip() or None

    if not env_base_url:
        if resolved_key.startswith("sk-or-"):
            env_base_url = OPENROUTER_BASE_URL
        elif resolved_key.startswith("gsk_"):
            env_base_url = GROQ_BASE_URL

    if not env_base_url and client is not None:
        client_base = str(getattr(client, "base_url", "") or "")
        if "openrouter.ai" in client_base:
            env_base_url = OPENROUTER_BASE_URL
        elif "groq.com" in client_base:
            env_base_url = GROQ_BASE_URL

    is_openrouter = bool(env_base_url and "openrouter.ai" in env_base_url)
    is_groq = bool(env_base_url and "groq.com" in env_base_url)

    if os.getenv("CHAT_MODEL"):
        chat_model = os.getenv("CHAT_MODEL").strip()
    elif is_groq:
        chat_model = _pick_available_groq_model(resolved_key)
    elif is_openrouter:
        chat_model = f"openai/{CHAT_MODEL}"
    else:
        chat_model = CHAT_MODEL

    return resolved_key, env_base_url, EMBEDDING_MODEL, chat_model


def get_client(api_key: Optional[str] = None) -> OpenAI:
    """建立 OpenAI / OpenRouter / Groq 相容 Client，優先使用傳入的金鑰，否則讀取環境變數。"""
    resolved_key, base_url, _, _ = _resolve_api_config(api_key=api_key)
    if not resolved_key:
        raise RuntimeError(
            "找不到 API Key。請設定 OPENAI_API_KEY（支援 OpenAI sk-、OpenRouter sk-or- 或 Groq gsk_），"
            "或在介面上的「🔑 金鑰設定」欄位貼上你的 API Key。"
        )
    return OpenAI(api_key=resolved_key, base_url=base_url) if base_url else OpenAI(
        api_key=resolved_key
    )


class NCCUBirdRAG:
    """政大賞鳥 RAG 知識庫：整合月份統計、鳥種季節、校園地點與 K-pop 歌單四類 chunk，並以 FAISS 索引檢索。"""

    def __init__(
        self,
        month_md_path: str | Path = BASE_DIR / "nccu_birds_by_month.md",
        species_md_path: str | Path = BASE_DIR / "nccu_birds_by_species.md",
        extra_json_path: str | Path = BASE_DIR / "bird_locations_songs.json",
        cache_dir: str | Path = BASE_DIR / ".rag_cache",
        api_key: Optional[str] = None,
        client: Optional[OpenAI] = None,
        lazy_index: bool = False,
    ) -> None:
        self.month_md_path = Path(month_md_path)
        self.species_md_path = Path(species_md_path)
        self.extra_json_path = Path(extra_json_path)
        self.cache_dir = Path(cache_dir)
        self._api_key = api_key
        self._client = client

        self.month_md = self.month_md_path.read_text(encoding="utf-8")
        self.species_md = self.species_md_path.read_text(encoding="utf-8")
        self.extra_data: Dict[str, Any] = json.loads(
            self.extra_json_path.read_text(encoding="utf-8")
        )

        self.chunks: List[Dict[str, Any]] = []
        self.index: Optional[faiss.IndexFlatL2] = None
        self._parse_sources_to_chunks()
        self.ensure_index()

    def _can_create_client(self) -> bool:
        return True

    def _get_client(self, api_key: Optional[str] = None) -> OpenAI:
        if api_key and api_key.strip():
            return get_client(api_key)
        if self._client is not None:
            return self._client
        return get_client(self._api_key)

    def _compute_source_hash(self) -> str:
        hasher = hashlib.sha256()
        hasher.update(EMBEDDING_MODEL.encode("utf-8"))
        hasher.update(self.month_md.encode("utf-8"))
        hasher.update(self.species_md.encode("utf-8"))
        hasher.update(
            json.dumps(self.extra_data, ensure_ascii=False, sort_keys=True).encode("utf-8")
        )
        return hasher.hexdigest()

    def _has_valid_cache(self) -> bool:
        index_path = self.cache_dir / "faiss.index"
        meta_path = self.cache_dir / "meta.json"
        if not (index_path.exists() and meta_path.exists()):
            return False
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            return (
                meta.get("hash") == self._compute_source_hash()
                and meta.get("chunk_count") == len(self.chunks)
            )
        except Exception:
            return False

    def _parse_sources_to_chunks(self) -> None:
        self.chunks = []

        month_sections = re.split(r"\n## ", self.month_md)[1:]
        for sec in month_sections:
            lines = sec.strip().split("\n")
            m_title = lines[0].replace("月", "").strip()
            checklist_match = re.search(r"清單數：(\d+)", sec)
            checklists = int(checklist_match.group(1)) if checklist_match else 0
            birds = re.findall(r"\d+\.\s+([^：]+)：(\d+%)", sec)

            self.chunks.append(
                {
                    "type": "month",
                    "key": m_title,
                    "checklists": checklists,
                    "birds": birds,
                    "text": "## " + sec.strip(),
                }
            )

        species_sections = re.split(r"\n## ", self.species_md)[1:]
        for sec in species_sections:
            lines = sec.strip().split("\n")
            sp_name = lines[0].strip()
            self.chunks.append(
                {
                    "type": "species",
                    "key": sp_name,
                    "text": "## " + sec.strip(),
                }
            )

        for sp_name, info in self.extra_data.get("species_info", {}).items():
            loc_text = (
                f"鳥種地點資料：{sp_name}\n"
                f"政大最佳觀察地點：{', '.join(info['locations'])}\n"
                f"外觀與聲音特徵：{info['features']}\n"
                f"生態小知識：{info['fun_fact']}\n"
                f"專屬配對 K-pop：{info['song']}（{info['song_reason']}）"
            )
            self.chunks.append(
                {
                    "type": "location",
                    "key": sp_name,
                    "info": info,
                    "text": loc_text,
                }
            )

        for m_key, song_info in self.extra_data.get("monthly_songs", {}).items():
            song_text = (
                f"月份歌單：{m_key}月政大賞鳥推薦曲\n"
                f"歌曲：{song_info['song']}\n"
                f"推薦理由：{song_info['reason']}"
            )
            self.chunks.append(
                {
                    "type": "monthly_song",
                    "key": str(m_key),
                    "song_info": song_info,
                    "text": song_text,
                }
            )

    def _embed_batch(
        self, texts: List[str], api_key: Optional[str] = None
    ) -> np.ndarray:
        embedder = _get_local_embedder()
        vectors = embedder.encode(texts, convert_to_numpy=True)
        return np.array(vectors, dtype="float32")

    def _embed(self, text: str, api_key: Optional[str] = None) -> np.ndarray:
        return self._embed_batch([text], api_key=api_key)[0]

    def ensure_index(self, api_key: Optional[str] = None) -> None:
        """確保 FAISS 索引已載入；若無快取則使用本機模型建立並寫入快取。"""
        if self.index is not None:
            return

        index_path = self.cache_dir / "faiss.index"
        meta_path = self.cache_dir / "meta.json"
        if self._has_valid_cache():
            raw = np.frombuffer(index_path.read_bytes(), dtype=np.uint8)
            self.index = faiss.deserialize_index(raw)
            return

        vectors = self._embed_batch(
            [c["text"] for c in self.chunks], api_key=api_key
        )
        index = faiss.IndexFlatL2(vectors.shape[1])
        index.add(vectors)
        self.index = index

        self.cache_dir.mkdir(parents=True, exist_ok=True)
        index_path.write_bytes(faiss.serialize_index(index).tobytes())
        meta_path.write_text(
            json.dumps(
                {
                    "hash": self._compute_source_hash(),
                    "chunk_count": len(self.chunks),
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

    def resolve_species_alias(self, query_name: str) -> str:
        """將常見俗名或簡稱對應到知識庫標準鳥名。"""
        cleaned = (query_name or "").strip()
        aliases = self.extra_data.get("aliases", {})
        if cleaned in aliases:
            return aliases[cleaned]

        norm_q = normalize_zh(cleaned)
        for alias, target in aliases.items():
            if normalize_zh(alias) == norm_q:
                return target

        for c in self.chunks:
            if c["type"] == "species" and normalize_zh(c["key"]) == norm_q:
                return c["key"]

        for c in self.chunks:
            if c["type"] == "species" and norm_q and norm_q in normalize_zh(c["key"]):
                return c["key"]

        return cleaned

    def retrieve_by_month(
        self, month_int: int, api_key: Optional[str] = None
    ) -> Optional[Dict[str, Any]]:
        self.ensure_index(api_key=api_key)
        m_str = str(month_int)
        q_vec = self._embed(f"政大 {m_str}月 常見鳥種 出現頻率", api_key=api_key)
        _, indices = self.index.search(np.array([q_vec]), k=10)
        for idx in indices[0]:
            if (
                0 <= idx < len(self.chunks)
                and self.chunks[idx]["type"] == "month"
                and self.chunks[idx]["key"] == m_str
            ):
                return self.chunks[idx]

        for c in self.chunks:
            if c["type"] == "month" and c["key"] == m_str:
                return c
        return None

    def retrieve_by_species(
        self, species_name: str, api_key: Optional[str] = None
    ) -> Optional[Dict[str, Any]]:
        self.ensure_index(api_key=api_key)
        canonical = self.resolve_species_alias(species_name)

        for c in self.chunks:
            if c["type"] == "species" and normalize_zh(c["key"]) == normalize_zh(
                canonical
            ):
                return c

        q_vec = self._embed(
            f"鳥種：{canonical} 最容易看到的月份 各月頻率", api_key=api_key
        )
        _, indices = self.index.search(np.array([q_vec]), k=20)
        results = [
            self.chunks[idx]
            for idx in indices[0]
            if 0 <= idx < len(self.chunks) and self.chunks[idx]["type"] == "species"
        ]
        return results[0] if results else None

    def retrieve_location_chunks(
        self, bird_names: List[str], api_key: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        self.ensure_index(api_key=api_key)
        loc_map = {
            c["key"]: c for c in self.chunks if c["type"] == "location"
        }
        retrieved: List[Dict[str, Any]] = []
        for name in bird_names:
            canonical = self.resolve_species_alias(name)
            if canonical in loc_map:
                retrieved.append(loc_map[canonical])
                continue
            q_vec = self._embed(
                f"鳥種地點資料：{canonical} 政大最佳觀察地點", api_key=api_key
            )
            _, indices = self.index.search(np.array([q_vec]), k=10)
            matched = next(
                (
                    self.chunks[idx]
                    for idx in indices[0]
                    if 0 <= idx < len(self.chunks)
                    and self.chunks[idx]["type"] == "location"
                ),
                None,
            )
            if matched:
                retrieved.append(matched)
        return retrieved

    def retrieve_monthly_song_chunk(
        self, month_int: int, api_key: Optional[str] = None
    ) -> Dict[str, Any]:
        self.ensure_index(api_key=api_key)
        m_str = str(month_int)
        q_vec = self._embed(f"{m_str}月 政大賞鳥推薦曲 K-pop", api_key=api_key)
        _, indices = self.index.search(np.array([q_vec]), k=10)
        for idx in indices[0]:
            if (
                0 <= idx < len(self.chunks)
                and self.chunks[idx]["type"] == "monthly_song"
                and self.chunks[idx]["key"] == m_str
            ):
                return self.chunks[idx]

        for c in self.chunks:
            if c["type"] == "monthly_song" and c["key"] == m_str:
                return c

        default_song = self.extra_data["monthly_songs"]["1"]
        return {"type": "monthly_song", "key": "1", "song_info": default_song, "text": ""}

    def enrich_birds_context(
        self,
        bird_names: List[str],
        month_str: str,
        api_key: Optional[str] = None,
    ) -> Tuple[str, Dict[str, str]]:
        """為檢索到的鳥種補上校園觀察地點、特徵、生態小知識與配對 K-pop 歌曲。"""
        lines: List[str] = []
        sp_dict = self.extra_data.get("species_info", {})

        for name in bird_names:
            canonical = self.resolve_species_alias(name)
            info = sp_dict.get(name) or sp_dict.get(canonical)
            if info:
                lines.append(
                    f"【{name}】\n"
                    f"- 政大最佳觀察地點：{', '.join(info['locations'])}\n"
                    f"- 外觀與聲音特徵：{info['features']}\n"
                    f"- 生態小知識：{info['fun_fact']}\n"
                    f"- 專屬配對 K-pop：{info['song']}（{info['song_reason']}）"
                )
            else:
                lines.append(
                    f"【{name}】\n"
                    f"- 政大最佳觀察地點：環山道、四維道或指南溪周邊樹林\n"
                    f"- 外觀與聲音特徵：政大校園紀錄鳥種，建議留意樹冠層或草地動靜。\n"
                    f"- 生態小知識：紀錄於 2022–2026 政大 eBird 熱點。\n"
                    f"- 專屬配對 K-pop：SEVENTEEN - God of Music（輕鬆愉快的校園散步配樂）"
                )

        try:
            m_int = int(month_str)
            if 1 <= m_int <= 12:
                song_chunk = self.retrieve_monthly_song_chunk(m_int, api_key=api_key)
                month_song = song_chunk["song_info"]
            else:
                month_song = self.extra_data["monthly_songs"]["1"]
        except Exception:
            month_song = self.extra_data["monthly_songs"].get(
                str(month_str), self.extra_data["monthly_songs"]["1"]
            )

        return "\n\n".join(lines), month_song


def _build_fallback_month_response(
    month: int,
    top_birds_slice: List[Tuple[str, str]],
    rag_kb: NCCUBirdRAG,
    month_song: Dict[str, str],
    recommend_song: bool,
) -> str:
    """當 LLM 輸出達字數上限被截斷時，使用 RAG 檢索結果直接排版，確保永遠有完整文字介紹。"""
    sp_dict = rag_kb.extra_data.get("species_info", {})
    sections = [
        f"歡迎來到政大鳥世界！以下是政大 **{month}月** 最常見的前 {len(top_birds_slice)} 名鳥種推薦：\n"
    ]
    for idx, (name, freq) in enumerate(top_birds_slice, 1):
        canonical = rag_kb.resolve_species_alias(name)
        info = sp_dict.get(name) or sp_dict.get(canonical) or {}
        locs = "、".join(info.get("locations", ["環山道、四維道或指南溪周邊樹林"]))
        feat = info.get("features", "政大校園常見鳥種，建議留意樹冠層或草地動靜。")
        fact = info.get("fun_fact", "")
        tip = f"{feat}（{fact}）" if fact else feat
        sections.append(
            f"{idx}. **{name}（出現頻率：{freq}）**\n"
            f"   - 📍 **政大最佳觀察地點**：{locs}\n"
            f"   - ✨ **特色與觀察撇步**：{tip}"
        )
    if recommend_song:
        sections.append(
            f"\n🎵 **{month}月政大賞鳥推薦曲**：**{month_song['song']}**\n"
            f"> {month_song['reason']}"
        )
    return "\n\n".join(sections)


# ==========================================
# 階段 1：Planning (優先零 Token 本機規則解析，省下 Groq 額度)
# ==========================================
def _extract_json_from_text(raw: str) -> Dict[str, Any]:
    """從模型回覆中安全擷取 JSON 物件。"""
    cleaned = _clean_llm_output(raw)
    match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if not match:
        raise ValueError(f"無法在回覆中找到 JSON：{cleaned[:120]}")
    return json.loads(match.group(0))


def _local_rule_planning(user_input: str, ui_mode: str) -> Optional[Dict[str, Any]]:
    """本機零 Token 快速規劃器：精準解析常見月份、特定鳥種與猜謎指令，避免消耗 Groq 額度。"""
    text = (user_input or "").strip()
    is_quiz = ui_mode in ("政大賞鳥猜謎挑戰", "賞鳥猜謎挑戰")
    recommend_song = not any(
        k in text for k in ("不要推歌", "不用推歌", "不要歌", "不用配樂", "不推歌")
    )

    invalid_month = re.search(r"(?<!\d)(?:0|1[3-9]|[2-9]\d)\s*月", text)
    if invalid_month:
        return {
            "intent": "quiz" if is_quiz else "month_recommend",
            "month": None,
            "target_species": None,
            "top_n": 5,
            "recommend_song": recommend_song,
            "need_clarify": True,
            "quiz_bird_rank": random.randint(0, 7) if is_quiz else None,
        }

    month_match = re.search(r"(?<!\d)(1[0-2]|[1-9])\s*月", text)
    month_val = int(month_match.group(1)) if month_match else None

    if not is_quiz and month_val is None and text:
        species_hints = ("幾月", "哪裡", "看到", "出現", "最多", "特徵", "介紹", "找")
        cleaned_sp = re.sub(
            r"(請問|在政大|政大|幾月|最容易|看到|找得到|有|出現|最多|哪裡|的|？|\?|\s)+",
            "",
            text,
        ).strip()
        if cleaned_sp and (any(h in text for h in species_hints) or len(text) <= 8):
            return {
                "intent": "species_query",
                "month": None,
                "target_species": cleaned_sp,
                "top_n": 5,
                "recommend_song": recommend_song,
                "need_clarify": False,
                "quiz_bird_rank": None,
            }

    if is_quiz or month_val is not None or not text:
        return {
            "intent": "quiz" if is_quiz else "month_recommend",
            "month": month_val,
            "target_species": None,
            "top_n": 5,
            "recommend_song": recommend_song,
            "need_clarify": month_val is None,
            "quiz_bird_rank": random.randint(0, 7) if is_quiz else None,
        }

    return None


def stage1_planning(
    user_input: str,
    ui_mode: str,
    api_key: Optional[str] = None,
    client: Optional[OpenAI] = None,
) -> str:
    """解析使用者輸入與模式，優先使用本機零 Token 規則規劃，複雜語句才呼叫 LLM。"""
    active_client = client or get_client(api_key)

    local_plan = _local_rule_planning(user_input, ui_mode)
    if local_plan is not None:
        return json.dumps(local_plan, ensure_ascii=False, indent=2)

    _, _, _, chat_model = _resolve_api_config(api_key=api_key, client=active_client)
    system_prompt = """
    你是「歡迎來到政大鳥世界」的 Planning 規劃模組。請直接輸出 JSON（不要思考過程與多餘文字）：
{"intent": "month_recommend 或 species_query 或 quiz", "month": 1到12整數或null, "target_species": "鳥名或null", "top_n": 5, "recommend_song": true, "need_clarify": false, "quiz_bird_rank": null}
    """
    raw_content = _create_chat_completion(
        client=active_client,
        model=chat_model,
        messages=[
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": f"介面模式：{ui_mode}\n使用者輸入：{user_input}",
            },
        ],
        temperature=0.1,
        max_tokens=500,
    )
    plan = _extract_json_from_text(raw_content)

    if ui_mode in ("政大賞鳥猜謎挑戰", "賞鳥猜謎挑戰"):
        plan["intent"] = "quiz"

    intent = plan.get("intent", "month_recommend")
    month = plan.get("month")
    if isinstance(month, bool) or not isinstance(month, int) or not (1 <= month <= 12):
        plan["month"] = None

    top_n = plan.get("top_n", 5)
    try:
        plan["top_n"] = max(4, min(6, int(top_n)))
    except Exception:
        plan["top_n"] = 5

    plan["recommend_song"] = bool(plan.get("recommend_song", True))

    if intent == "species_query":
        plan["need_clarify"] = not bool(plan.get("target_species"))
        plan["quiz_bird_rank"] = None
    elif intent == "quiz":
        plan["need_clarify"] = plan["month"] is None
        plan["quiz_bird_rank"] = random.randint(0, 7)
    else:
        plan["intent"] = "month_recommend"
        plan["need_clarify"] = plan["month"] is None
        plan["quiz_bird_rank"] = None

    return json.dumps(plan, ensure_ascii=False, indent=2)


def _format_retrieved_debug(
    plan: Dict[str, Any],
    chunks_info: List[str],
) -> str:
    header = (
        f"**檢索模式**：`{plan.get('intent')}` | "
        f"**月份**：`{plan.get('month')}` | "
        f"**Top N**：`{plan.get('top_n')}` | "
        f"**推歌**：`{plan.get('recommend_song')}`"
    )
    body = "\n\n---\n\n".join(chunks_info) if chunks_info else "（本次未觸發知識庫檢索）"
    return f"{header}\n\n{body}"


def _scrub_bird_name(text: str, bird_name: str, aliases: Dict[str, str]) -> str:
    """確保猜謎線索中不會意外洩漏謎底鳥名或別名。"""
    forbidden = {bird_name}
    base = re.sub(r"\(.*?\)", "", bird_name).strip()
    if base:
        forbidden.add(base)
    paren = re.findall(r"\((.*?)\)", bird_name)
    forbidden.update(paren)
    for alias, target in aliases.items():
        if target == bird_name:
            forbidden.add(alias)

    cleaned = text
    for word in sorted(forbidden, key=len, reverse=True):
        if len(word) >= 2:
            cleaned = cleaned.replace(word, "「神祕小鳥」")
    return cleaned


# ==========================================
# 階段 2：依「計畫 + 檢索結果」生成回覆
# ==========================================
def stage2_generate_with_details(
    plan_json_str: str,
    rag_kb: NCCUBirdRAG,
    api_key: Optional[str] = None,
    client: Optional[OpenAI] = None,
) -> Dict[str, Any]:
    """依據階段 1 JSON 計畫與 FAISS RAG 檢索結果生成回覆，並回傳檢索透明度與猜謎狀態。"""
    try:
        plan = json.loads(plan_json_str)
    except Exception as e:
        return {
            "response": (
                "❌ **計畫 JSON 格式錯誤**：無法解析你編輯的計畫，請確認括號與逗號格式。\n"
                f"錯誤訊息：`{e}`"
            ),
            "retrieved_summary": "JSON 解析失敗，未進行檢索。",
            "quiz_state": None,
        }

    try:
        active_client = client or get_client(api_key)
    except RuntimeError as e:
        return {
            "response": f"⚠️ **尚未設定 API 金鑰**：{e}",
            "retrieved_summary": "未設定 API Key。",
            "quiz_state": None,
        }

    _, _, _, chat_model = _resolve_api_config(api_key=api_key, client=active_client)
    intent = plan.get("intent", "month_recommend")

    # 1. 缺月份 / 缺鳥名 / 輸入無效 -> 主動追問
    if plan.get("need_clarify"):
        msg = (
            "🐦 **歡迎來到政大鳥世界！** 請問你想查詢政大幾月份的鳥類呢？\n\n"
            "💡 你可以試著輸入：\n"
            "- **月份推薦**：`1月`、`5月`、`10月`\n"
            "- **特定鳥種查詢**：`請問在政大幾月最容易看到臺灣藍鵲？`、`五色鳥幾月最多？`\n"
            "- **猜謎挑戰**：切換模式後輸入 `10月` 或 `1月`"
        )
        return {
            "response": msg,
            "retrieved_summary": _format_retrieved_debug(plan, ["need_clarify=true，進入追問流程。"]),
            "quiz_state": None,
        }

    # 2. 分支 A：查詢特定鳥種的最佳月份
    if intent == "species_query":
        target_sp = plan.get("target_species")
        if not target_sp:
            return {
                "response": "🐦 請告訴我你想查詢哪一種鳥類喔！（例如：`請問在政大幾月最容易看到五色鳥？`）",
                "retrieved_summary": _format_retrieved_debug(plan, ["缺少 target_species，請使用者補充鳥名。"]),
                "quiz_state": None,
            }

        sp_chunk = rag_kb.retrieve_by_species(target_sp, api_key=api_key)
        canonical = rag_kb.resolve_species_alias(target_sp)
        if not sp_chunk or (
            normalize_zh(canonical) != normalize_zh(sp_chunk["key"])
            and normalize_zh(canonical) not in normalize_zh(sp_chunk["key"])
        ):
            return {
                "response": (
                    f"抱歉，在政大 2022–2026 的 eBird 紀錄（已過濾出現頻率 < 5% 的稀有紀錄）中，"
                    f"找不到「**{target_sp}**」的達標資料。你可以改查常見鳥種，如 `五色鳥`、`臺灣藍鵲`、`黑冠麻鷺`、`綠繡眼`！"
                ),
                "retrieved_summary": _format_retrieved_debug(plan, [f"查無達 5% 門檻之鳥種：{target_sp}"]),
                "quiz_state": None,
            }

        loc_chunks = rag_kb.retrieve_location_chunks([sp_chunk["key"]], api_key=api_key)
        enrich_text, _ = rag_kb.enrich_birds_context(
            [sp_chunk["key"]], "1", api_key=api_key
        )
        song_rule = (
            "最後請依據資料中的「專屬配對 K-pop」推薦一首正能量 K-pop 歌曲與簡短理由。"
            if plan.get("recommend_song", True)
            else "本次計畫設定 `recommend_song` 為 false，請勿推薦任何歌曲。"
        )
        sys_prompt = f"""
        你是「歡迎來到政大鳥世界」的賞鳥嚮導。請直接用繁體中文**簡潔扼要**回覆（總字數 350 字以內），
        根據檢索資料說明這隻鳥在政大幾月最容易看到、各月頻率變化（可簡短提醒 7 月樣本僅 3 份），
        以及政大觀察地點與小撇步。{song_rule}
        嚴禁編造檢索資料以外的數據、百分比或校園地點。
        """
        reply_text = _create_chat_completion(
            client=active_client,
            model=chat_model,
            messages=[
                {"role": "system", "content": sys_prompt},
                {
                    "role": "user",
                    "content": f"【檢索資料】\n{sp_chunk['text']}\n\n【地點與歌曲補充】\n{enrich_text}",
                },
            ],
            temperature=0.3,
            max_tokens=850,
        )
        if not reply_text:
            sp_info = rag_kb.extra_data.get("species_info", {}).get(sp_chunk["key"], {})
            locs = "、".join(sp_info.get("locations", ["政大校園樹林與步道"]))
            song_line = (
                f"\n\n🎵 **專屬配對 K-pop**：**{sp_info.get('song', 'SEVENTEEN - God of Music')}**\n"
                f"> {sp_info.get('song_reason', '適合在政大校園散步賞鳥時聆聽的正能量歌曲！')}"
                if plan.get("recommend_song", True)
                else ""
            )
            reply_text = (
                f"### 🐦 {sp_chunk['key']} 政大觀察情報\n\n"
                f"{sp_chunk['text']}\n\n"
                f"- 📍 **政大最佳觀察地點**：{locs}\n"
                f"- ✨ **外觀與聲音特徵**：{sp_info.get('features', '政大校園紀錄鳥種。')}\n"
                f"- 💡 **生態小知識**：{sp_info.get('fun_fact', '紀錄於 2022–2026 政大 eBird 熱點。')}"
                f"{song_line}"
            )

        debug_chunks = [sp_chunk["text"]] + [c["text"] for c in loc_chunks]
        bird_photos = collect_bird_photos(
            [(sp_chunk["key"], sp_chunk["key"])],
            aliases=rag_kb.extra_data.get("aliases", {}),
        )
        return {
            "response": reply_text,
            "retrieved_summary": _format_retrieved_debug(plan, debug_chunks),
            "quiz_state": None,
            "bird_photos": bird_photos,
        }

    # 3. 驗證月份合法性
    month = plan.get("month")
    if isinstance(month, bool) or not isinstance(month, int) or not (1 <= month <= 12):
        return {
            "response": "🐦 請輸入有效的月份（**1 到 12 月**之間的數字，例如：「3月」或「11月」）喔！",
            "retrieved_summary": _format_retrieved_debug(plan, [f"無效月份：{month}"]),
            "quiz_state": None,
        }

    month_chunk = rag_kb.retrieve_by_month(month, api_key=api_key)
    if not month_chunk:
        return {
            "response": f"找不到 {month} 月的資料。",
            "retrieved_summary": _format_retrieved_debug(plan, ["找不到月份 chunk"]),
            "quiz_state": None,
        }

    # 4. 樣本數檢查 (如 7 月僅 3 份清單 -> 加註警語)
    warning_banner = ""
    if month_chunk["checklists"] < 10:
        warning_banner = (
            f"> ⚠️ **資料量少，僅供參考**：{month}月在 eBird 上僅累積 **{month_chunk['checklists']} 份**清單"
            "（適逢暑假期間），觀察頻率容易產生極端值，建議搭配其他月份一起參考！\n\n"
        )

    # 5. 分支 B：政大賞鳥猜謎挑戰模式
    if intent == "quiz":
        all_top_birds = month_chunk["birds"][:8]
        raw_rank = plan.get("quiz_bird_rank")
        rank_idx = (
            min(max(0, int(raw_rank)), len(all_top_birds) - 1)
            if raw_rank is not None
            else random.randint(0, len(all_top_birds) - 1)
        )
        secret_bird, secret_freq = all_top_birds[rank_idx]
        loc_chunks = rag_kb.retrieve_location_chunks([secret_bird], api_key=api_key)
        secret_enrich, _ = rag_kb.enrich_birds_context(
            [secret_bird], str(month), api_key=api_key
        )

        sys_prompt = f"""
        你是「政大賞鳥猜謎挑戰」的關主！請直接用繁體中文**簡潔**出題（總字數 300 字以內）。
        【本題謎底】：{secret_bird}（{month}月出現頻率：{secret_freq}）

        規則：
1. **題目與線索中絕對不可出現「{secret_bird}」或其別名**，只能用「我」或「這隻神祕小鳥」。
2. 寫出三道精簡線索：
  - **線索一（出沒熱點與頻率）**：結合 {month} 月頻率（{secret_freq}）與政大觀察地點。
  - **線索二（外觀特徵）**：簡述羽色、體型或辨識重點。
  - **線索三（聲音或習性）**：簡述叫聲或行為。
3. **不要揭曉答案**，最後邀請挑戰者在下方答題區作答！
        """
        raw_clues = _create_chat_completion(
            client=active_client,
            model=chat_model,
            messages=[
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": f"【謎底詳細資料】\n{secret_enrich}"},
            ],
            temperature=0.4,
            max_tokens=750,
        )
        if not raw_clues:
            sp_info = rag_kb.extra_data.get("species_info", {}).get(secret_bird, {})
            locs = "、".join(sp_info.get("locations", ["政大校園"]))
            raw_clues = (
                f"- **線索一（出沒熱點與頻率）**：我在 {month} 月的出現頻率高達 **{secret_freq}**，常出沒在 **{locs}**。\n"
                f"- **線索二（外觀特徵）**：{sp_info.get('features', '我是政大校園常見鳥種！')}\n"
                f"- **線索三（生態小知識）**：{sp_info.get('fun_fact', '在政大散步時很容易遇見我喔！')}\n\n"
                "猜猜我是誰？請在下方互動答題區輸入你的答案！"
            )

        clues_text = _scrub_bird_name(
            raw_clues,
            secret_bird,
            rag_kb.extra_data.get("aliases", {}),
        )
        quiz_state = {
            "active": True,
            "solved": False,
            "month": month,
            "secret_bird": secret_bird,
            "secret_freq": secret_freq,
            "clues_text": clues_text,
            "attempts": 0,
            "recommend_song": plan.get("recommend_song", True),
        }
        debug_chunks = [month_chunk["text"]] + [c["text"] for c in loc_chunks]
        return {
            "response": warning_banner
            + f"### 🧩 政大賞鳥猜謎挑戰（{month}月場次）\n\n"
            + clues_text,
            "retrieved_summary": _format_retrieved_debug(plan, debug_chunks),
            "quiz_state": quiz_state,
        }

    # 6. 分支 C：一般月份賞鳥推薦模式
    top_n = max(4, min(6, int(plan.get("top_n", 5))))
    top_birds_slice = month_chunk["birds"][:top_n]
    bird_names = [b[0] for b in top_birds_slice]

    loc_chunks = rag_kb.retrieve_location_chunks(bird_names, api_key=api_key)
    song_chunk = rag_kb.retrieve_monthly_song_chunk(month, api_key=api_key)
    enrich_text, month_song = rag_kb.enrich_birds_context(
        bird_names, str(month), api_key=api_key
    )

    song_instruction = (
        f"4. 最後用 2 句話附上「🎵 {month}月政大賞鳥推薦曲」：**{month_song['song']}**（理由：{month_song['reason']}）"
        if plan.get("recommend_song", True)
        else "4. 本次計畫設定 `recommend_song` 為 false，**請不要推薦任何歌曲**。"
    )

    sys_prompt = f"""
    你是「歡迎來到政大鳥世界」的賞鳥學長。請直接用繁體中文**精簡扼要**回覆（總字數 400 字以內）：
1. **只能使用檢索資料中的鳥種、出現頻率與政大地點，絕對不可編造**。
2. 依序條列介紹 **前 {top_n} 名**鳥種，每種鳥用 2 行精簡列出：
  - **鳥種名稱（頻率%）**｜📍 觀察地點
  - ✨ 特色與觀察撇步（1 句話重點）
3. 語氣親切熱情，不寫冗長前言與結語。
    {song_instruction}
    """

    reply_text = _create_chat_completion(
        client=active_client,
        model=chat_model,
        messages=[
            {"role": "system", "content": sys_prompt},
            {
                "role": "user",
                "content": (
                    f"【JSON 計畫】\n{plan_json_str}\n\n"
                    f"【月份統計資料】\n{month_chunk['text']}\n\n"
                    f"【校園地點與生態補充】\n{enrich_text}"
                ),
            },
        ],
        temperature=0.35,
        max_tokens=850,
    )
    if not reply_text:
        reply_text = _build_fallback_month_response(
            month=month,
            top_birds_slice=top_birds_slice,
            rag_kb=rag_kb,
            month_song=month_song,
            recommend_song=plan.get("recommend_song", True),
        )

    debug_chunks = (
        [month_chunk["text"]]
        + [c["text"] for c in loc_chunks]
        + [song_chunk["text"]]
    )
    bird_photos = collect_bird_photos(
        [(name, f"{name}（{freq}）") for name, freq in top_birds_slice],
        aliases=rag_kb.extra_data.get("aliases", {}),
    )
    return {
        "response": warning_banner + reply_text,
        "retrieved_summary": _format_retrieved_debug(plan, debug_chunks),
        "quiz_state": None,
        "bird_photos": bird_photos,
    }


def stage2_generate(
    plan_json_str: str,
    rag_kb: NCCUBirdRAG,
    api_key: Optional[str] = None,
    client: Optional[OpenAI] = None,
) -> str:
    """相容舊版介面的包裝函式，只回傳最終 Markdown 回覆字串。"""
    return stage2_generate_with_details(
        plan_json_str, rag_kb, api_key=api_key, client=client
    )["response"]


def _is_guess_correct(
    guess: str, secret_bird: str, aliases: Dict[str, str]
) -> bool:
    """比對使用者輸入的猜測是否命中謎底鳥名或常用別名。"""
    norm_guess = normalize_zh(guess)
    if not norm_guess:
        return False

    candidates = {secret_bird}
    base_name = re.sub(r"\(.*?\)", "", secret_bird).strip()
    if base_name:
        candidates.add(base_name)
    candidates.update(re.findall(r"\((.*?)\)", secret_bird))
    for alias, target in aliases.items():
        if target == secret_bird:
            candidates.add(alias)

    norm_candidates = {normalize_zh(c) for c in candidates if c}
    if norm_guess in norm_candidates:
        return True

    return any(len(c) >= 2 and c in norm_guess for c in norm_candidates)


def evaluate_quiz_turn(
    user_guess: str,
    action: str,
    quiz_state: Optional[Dict[str, Any]],
    rag_kb: NCCUBirdRAG,
    api_key: Optional[str] = None,
    client: Optional[OpenAI] = None,
) -> Tuple[str, Optional[Dict[str, Any]]]:
    """
    處理「政大賞鳥猜謎挑戰」的互動答題回合：
    - action == "guess": 判斷使用者猜測是否正確；答對立即揭曉生態小知識與專屬 K-pop 獎勵，答錯給鼓勵與加碼線索
    - action == "hint": 在不洩漏鳥名的前提下提供額外提示
    - action == "reveal": 直接揭曉謎底、生態小知識與專屬 K-pop 通關獎勵
    """
    if not quiz_state or not quiz_state.get("active"):
        return (
            "🧩 目前還沒有進行中的猜謎關卡喔！請先將模式切換為「政大賞鳥猜謎挑戰」，輸入月份（例如 `10月`）後點擊「🔍 開始探索」開始挑戰！",
            quiz_state,
        )

    secret_bird = quiz_state["secret_bird"]
    secret_freq = quiz_state["secret_freq"]
    month = quiz_state["month"]
    info = rag_kb.extra_data.get("species_info", {}).get(secret_bird, {})
    aliases = rag_kb.extra_data.get("aliases", {})

    def build_victory_block(prefix: str) -> str:
        locations = "、".join(info.get("locations", ["政大校園"]))
        fun_fact = info.get("fun_fact", "政大 eBird 真實紀錄常見鳥種。")
        features = info.get("features", "")
        song_block = ""
        if quiz_state.get("recommend_song", True):
            song = info.get("song", "SEVENTEEN - God of Music")
            reason = info.get("song_reason", "適合在政大校園散步賞鳥時聆聽的正能量歌曲！")
            song_block = f"\n\n🎵 **通關專屬正能量 K-pop 獎勵**：**{song}**\n> {reason}"

        return (
            f"{prefix}\n\n"
            f"### 🐦 謎底揭曉：**{secret_bird}**（{month}月出現頻率：{secret_freq}）\n"
            f"- **政大最佳觀察地點**：{locations}\n"
            f"- **辨識特徵**：{features}\n"
            f"- **生態小知識**：{fun_fact}"
            f"{song_block}"
        )

    if action == "reveal":
        updated_state = {**quiz_state, "solved": True, "active": False}
        return build_victory_block("🎉 **揭曉答案時間！**"), updated_state

    if action == "hint":
        try:
            active_client = client or get_client(api_key)
            _, _, _, chat_model = _resolve_api_config(api_key=api_key, client=active_client)
            raw_hint = _create_chat_completion(
                client=active_client,
                model=chat_model,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            f"你是政大賞鳥猜謎關主，請直接用繁體中文（50字以內）為「{secret_bird}」提供一條更明顯的加碼線索"
                            f"（可提示字數或政大出沒細節），但絕對不可直接說出「{secret_bird}」的名字！"
                        ),
                    },
                    {
                        "role": "user",
                        "content": f"鳥種資料：{json.dumps(info, ensure_ascii=False)}",
                    },
                ],
                temperature=0.4,
                max_tokens=300,
            )
            if not raw_hint:
                raise ValueError("empty hint")
            extra_hint = _scrub_bird_name(raw_hint, secret_bird, aliases)
            return f"💡 **加碼提示**：{extra_hint}", quiz_state
        except Exception:
            first_char = secret_bird[0] if secret_bird else "？"
            return (
                f"💡 **加碼提示**：這隻鳥的名字一共有 **{len(re.sub(r'\\(.*?\\)', '', secret_bird))} 個字**，第一個字是「**{first_char}**」喔！",
                quiz_state,
            )

    # action == "guess"
    if not (user_guess or "").strip():
        return "✍️ 請先在輸入框填入你猜的鳥種名稱再送出喔！", quiz_state

    attempts = int(quiz_state.get("attempts", 0)) + 1
    if _is_guess_correct(user_guess, secret_bird, aliases):
        updated_state = {
            **quiz_state,
            "attempts": attempts,
            "solved": True,
            "active": False,
        }
        return (
            build_victory_block(f"🎊 **太強了！你在第 {attempts} 次就猜對了！**"),
            updated_state,
        )

    updated_state = {**quiz_state, "attempts": attempts}
    first_char = secret_bird[0] if secret_bird else "？"
    return (
        f"🤔 還差一點點喔！（你猜的是「**{user_guess.strip()}**」，目前已嘗試 {attempts} 次）\n\n"
        f"💡 再給你一個小線索：牠的標準名稱第一個字是「**{first_char}**」，常出沒在 **{'、'.join(info.get('locations', ['政大校園']))}** 一帶，再猜猜看吧！",
        updated_state,
    )

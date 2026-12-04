# 🐦 歡迎來到政大鳥世界 (NCCU Birding AI Agent)

「生成式 AI」期末專案。

這是一個專為政大學生與拜訪政大的民眾設計的賞鳥 AI Agent：只要輸入月份或想找的鳥種，Agent 會透過 **FAISS RAG** 檢索 2022–2026 年 [eBird 國立政治大學熱點 (L4285691)](https://ebird.org/hotspot/L4285691) 的真實觀察資料與校園地點紀錄，並以 **Two-Stage Planning（兩階段規劃）** 生成真實不編造的賞鳥指南與鳥兒寫真圖鑑，還附上一首正能量 K-pop 歌曲與互動式「政大賞鳥猜謎挑戰」模式！

---

## ✨ 專案特色與技術架構

1. **真實資料基礎（Zero Hallucination）**
   - 資料來源：eBird「國立政治大學」熱點 2022–2026 年 48 週出現頻率柱狀圖（共 437 份熱點清單）。
   - 資料前處理（`build_knowledge_base.py`）：將每月 4 週依清單數加權平均合併為 1～12 月，移除「鳩鴿科」等 13 項非物種群組，並過濾頻率 `< 5%` 的稀有紀錄，產出 12 個月份資料與 70 種校園常見鳥種資料。
   - 校園地點、鳥照與 K-pop 配對（`bird_locations_songs.json` + `bird_photos/`）：完整收錄全部 **70 種**政大鳥種的最佳觀察地點、外觀聲音特徵、生態小知識與專屬正能量 K-pop 推薦曲，加上 12 個月份主題歌單、俗名別名對照表與校園鳥類寫真圖鑑。

2. **RAG：Embedding + FAISS 四類知識 Chunks**
   - 月份鳥種 chunk（`nccu_birds_by_month.md`）：各月清單數與前 15 名鳥種頻率。
   - 鳥種季節 chunk（`nccu_birds_by_species.md`）：70 種鳥類各月出現頻率與最佳月份。
   - 鳥種地點 chunk（`bird_locations_songs.json`）：校園出沒熱點、辨識特徵、生態小知識。
   - 月份歌單 chunk（`bird_locations_songs.json`）：1～12 月正能量 K-pop 推薦曲。
   - 使用 `text-embedding-3-small` 建立 `faiss.IndexFlatL2` 向量索引，並自動快取於 `.rag_cache/`（來源變動時自動重建）。

3. **Two-Stage Planning（兩階段規劃）**
   - **階段 1（Planning）**：LLM 解析輸入與模式，輸出結構化 JSON 計畫 `{ intent, month, target_species, top_n, recommend_song, need_clarify, quiz_bird_rank }`。
   - **程式檢索與防呆**：
     - 缺月份或輸入無效 → 主動追問使用者。
     - 樣本數檢查（如 7 月僅 3 份清單）→ 自動加註「⚠️ 資料量少，僅供參考」。
   - **階段 2（Generation）**：依「計畫 + 檢索結果」生成親切自然的回覆，並自動於粉藍漸層介面呈現推薦鳥種寫真照片。

4. **額外追加功能：政大賞鳥猜謎挑戰模式**
   - 切換模式並輸入月份後，Agent 從該月前 8 名真實紀錄隨機挑選謎底，生成三道由淺入深的線索提示（校園熱點與頻率 → 外觀特徵 → 聲音習性），同時隱藏照片不爆雷。
   - 使用者可在互動區**輸入猜測**、點擊**「給我更多提示」**或**「揭曉答案與歌曲」**，答對或揭曉後自動展示鳥兒照片、生態小知識與專屬正能量 K-pop 通關獎勵歌曲。

---

## 📁 檔案結構

```text
nccu_bird_agent/
├── app.py                                       # Gradio 粉藍主題互動介面（推薦圖鑑、猜謎作答、直覺金鑰區）
├── agent_core.py                                # Two-Stage Planning + FAISS RAG + 鳥照配對 + 猜謎核心邏輯
├── build_knowledge_base.py                      # eBird 原始資料前處理腳本（4週加權合併、過濾非物種與 <5%）
├── bird_locations_songs.json                    # 70 種政大鳥種地點/特徵/K-pop + 12 月歌單 + 別名表
├── bird_photos/                                 # 政大鳥類寫真照片資料夾
├── nccu_birds_by_month.md                       # 1~12 月政大常見鳥種知識庫
├── nccu_birds_by_species.md                     # 70 種政大鳥種最佳觀察月份知識庫
├── ebird_L4285691__2022_2026_1_12_barchart.txt  # eBird 政大熱點原始下載資料
├── NCCU_Bird_Agent_Colab.ipynb                  # Google Colab 一鍵啟動筆記本
├── tests/test_project.py                        # 自動化單元測試
├── requirements.txt                             # Python 套件相依清單
└── .env.example                                 # 環境變數範例檔
```

---

## 🚀 安裝與執行步驟（本機）

### 1. 安裝套件

```bash
pip install -r requirements.txt
```

### 2. 設定 API Key（支援 OpenAI 與 OpenRouter `sk-or-v1-...`）

複製 `.env.example` 為 `.env`，並填入你的 API Key：

```bash
cp .env.example .env
# 編輯 .env，設定 OPENAI_API_KEY=sk-...
```

> 也可以不建立 `.env`，直接啟動程式後在 Gradio 網頁上方貼上金鑰。

### 3. 啟動 Gradio 應用程式

```bash
python app.py
```

啟動後在瀏覽器開啟終端機顯示的網址（預設為 `http://127.0.0.1:7860`）。

### 4. （選用）重新由 eBird 原始檔生成知識庫與執行測試

```bash
python build_knowledge_base.py --dry-run
pytest -v
```

---

## 🎓 Google Colab 一鍵執行（給助教與體驗者）

1. 點開本倉庫中的 [NCCU_Bird_Agent_Colab.ipynb](NCCU_Bird_Agent_Colab.ipynb)，並點擊上方的 **「Open in Colab」**（或將檔案匯入 Google Colab）。
2. 在 Colab 點選上方選單 **「執行階段」→「全部執行」**（依序執行步驟 1～3）。
3. 執行完成後，點開畫面顯示的 `gradio.live` 網址（或直接在 Colab 內嵌介面操作），於網頁頂端 **「🔑 金鑰設定」** 貼上 OpenAI 或 OpenRouter 金鑰即可開始探索！

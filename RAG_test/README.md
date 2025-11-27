# RAG for PDFs（Python 範例）

簡介：這個範例專案示範如何用 Retrieval-Augmented Generation (RAG) 流程整理 PDF 內容：載入 PDF、分段、建立 embeddings、用 FAISS 建立向量庫，最後檢索相關段落並以 OpenAI 生成整理/摘要。

快速開始

- **安裝依賴**：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
# RAG for PDFs（Python 範例）

範例專案：使用 Retrieval-Augmented Generation (RAG) 流程整理 PDF 內容。主要流程：載入 PDF → 切分成片段 → 產生 embeddings → 建立向量索引 → 檢索相關段落並以本地或遠端 LLM 生成整理/摘要。

注意：此工作區目前**預設使用本地 SBERT** 進行 embeddings 與本地擷取式摘要；LLM 生成功能在預設狀態下為停用（如需啟用，請參見下方「啟用 OpenAI」）。

## 快速開始

- 在專案根目錄執行（Windows PowerShell）：

```powershell
python -m venv .venv
& ".\.venv\Scripts\python.exe" -m pip install --upgrade pip
& ".\.venv\Scripts\python.exe" -m pip install -r requirements.txt
```

### 匯入 PDF 並建立索引（建議使用 SBERT，免 OpenAI 配額）

```powershell
& ".\.venv\Scripts\python.exe" src\rag_pdf.py ingest --pdf "C:\path\to\file.pdf" --index-dir data\index1 --embed-method sbert --vectorstore chroma
```

### 查詢（本地擷取式摘要）

```powershell
& ".\.venv\Scripts\python.exe" src\rag_pdf.py query --index-dir data\index1 --q "請整理這份 PDF 的主要結論" --k 5 --embed-method sbert --vectorstore chroma
```

或直接執行快速檢索腳本（從 `data/index1/store.pkl` 檢索並輸出擷取式摘要）：

```powershell
& ".\.venv\Scripts\python.exe" src\run_query.py
```

## 檔案說明

- `src/rag_pdf.py`: CLI 入口（`ingest` / `query`）。
- `src/pdf_loader.py`: PDF 讀取與文字切分。
- `src/embeddings.py`: Embeddings 抽取（OpenAI 或 SentenceTransformers/SBERT）。
- `src/vectorstore.py`: FAISS helper（可選）。
- `src/vectorstore_chroma2.py`: Chroma（chromadb）helper，包含 local `store.pkl` 備援。
- `src/run_query.py`: 簡易檢索 + 本地擷取式摘要腳本。
- `src/generator.py`: LLM 生成器（目前為停用存根，如需啟用請復原或重寫）。

## 關於 LLM（OpenAI）

- 預設情況：LLM 生成功能為停用（`src/generator.py` 是存根）。若要使用 OpenAI，請自行提供 `OPENAI_API_KEY` 並將 `src/generator.py` 還原為可用實作。
- 如果你有有效的 OpenAI API key，可在單次命令前暫時設定環境變數：

```powershell
$env:OPENAI_API_KEY = "sk-..."
& ".\.venv\Scripts\python.exe" src\rag_pdf.py query --index-dir data\index1 --q "請整理這份 PDF 的主要結論" --k 5 --embed-method openai --vectorstore chroma
```

> 提醒：呼叫 OpenAI embeddings 或 chat 會消耗配額，請先確認帳戶狀態。

## Windows / PowerShell 注意事項

- 如果 `Activate.ps1` 被 PowerShell 的執行政策（ExecutionPolicy）阻擋，可直接以 venv 的 python 執行腳本（上面範例已示範）。
- 若 `faiss-cpu` 在 Windows 上安裝有問題，請改用 `chromadb`（本專案已有支援）或使用 `--embed-method sbert` 並將向量保存在本地檔案。

## 故障排除

- OpenAI 429（insufficient_quota）：改用 `--embed-method sbert` 或檢查帳戶配額／帳務。
- 模組不存在或安裝錯誤：請使用 venv 的 python 安裝套件：

```powershell
& ".\.venv\Scripts\python.exe" -m pip install -r requirements.txt
```

## 我可以幫你

- 將專案改成使用其他向量庫（Chroma / Weaviate 等）。
- 新增批次處理多份 PDF 的功能。

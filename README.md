# 技術文件智慧問答 Agent (Technical Document QA Agent)

本專案為 AI Agent 課程「指定作業 2：可執行之 Agent + Tool / ReAct Agent」實作成果。系統採用 Python 結合 OpenAI API (Function Calling / ReAct 架構)，針對技術文件進行雜訊清洗與混合檢索（BM25 + TF-IDF），並透過 Podman 容器化部署以支援跨平台重現。

---

## 1. 系統架構與補強機制
* **資料雜訊清洗 (`src/text_cleaner.py`)**：實作 Unicode (NFKC) 正規化、控制字元清除、PDF 跨行斷詞修復及頁碼移除，並透過佔位符完整保留 Markdown 程式碼區塊縮排。
* **結構保留切分 (`src/document_loader.py`)**：採用 500 字元視窗搭配 100 字元重疊（Overlap），優先於段落換行處切分，並保留來源檔名與頁碼 Metadata。
* **混合檢索與門檻過濾 (`src/retriever.py`)**：結合 BM25 關鍵字精確匹配與 TF-IDF 餘弦相似度（支援中文 Bigram），設定 `min_score_threshold = 0.08` 過濾低相關雜訊。
* **ReAct Agent 迴圈 (`src/agent.py`)**：支援多步推理與工具呼叫，內建最大推理步數限制（Loop Control）、Prompt Injection 防護規則與無結果拒答機制。

---

## 2. Podman 環境建置與執行方式（支援跨平台重現）

### 步驟 1：建置 Podman 映像檔（所有平台通用）
```bash
podman build -t tech-doc-qa-agent:v1 -f Containerfile .
```

### 步驟 2：啟動容器（請將金鑰替換為您的 OpenAI API Key）
* **Windows PowerShell**：
  ```powershell
  $env:OPENAI_API_KEY="sk-your-api-key"
  podman run -it --rm -e OPENAI_API_KEY="$env:OPENAI_API_KEY" tech-doc-qa-agent:v1
  ```
* **Linux / macOS 終端機**：
  ```bash
  export OPENAI_API_KEY="sk-your-api-key"
  podman run -it --rm -e OPENAI_API_KEY="$OPENAI_API_KEY" tech-doc-qa-agent:v1
  ```

---

## 3. Tool 定義規格

| Tool 名稱 | 目的 | 輸入 (Input) | 輸出 (Output) | Error Handling |
| :--- | :--- | :--- | :--- | :--- |
| `search_technical_docs` | 從已匯入的技術文件中檢索最相關的文字片段與來源位置 | `query` (string, 必填)<br>`top_k` (int, 預設 3) | JSON 字串：包含 `status`、`chunk_id`、`source`、`location`、`score` 與 `content` | 1. 空白查詢攔截回傳 `error`<br>2. 知識庫為空時回傳錯誤提示<br>3. 分數低於門檻回傳 `no_results` 觸發拒答 |
| `list_loaded_files` | 列出目前知識庫中已載入的所有技術文件檔名 | 無 (`{}`) | JSON 字串：包含 `status` 與 `files` 檔名清單 | 目錄不存在或讀取權限異常時捕捉例外並回傳可讀錯誤訊息 |

---

## 4. Agent 完整執行追蹤 (Execution Trace)

以下為實際執行系統查詢「請問這份專案的目標族群有哪些？」之完整推理與工具呼叫追蹤紀錄：

1. **使用者輸入 (User Input)**：
   `請問這份專案的目標族群有哪些？`
2. **Agent 決策 (Decision - Step 1)**：
   呼叫 `list_loaded_files(arguments={})` 確認知識庫可用文件範圍。
3. **執行結果觀察 (Observation - Step 1)**：
   `{"status": "success", "files": ["Agent_test.pdf"]}`
4. **Agent 決策 (Decision - Step 2)**：
   呼叫 `search_technical_docs(arguments={'query': '目標族群', 'top_k': 3})` 檢索相關段落。
5. **執行結果觀察 (Observation - Step 2)**：
   回傳 `Agent_test.pdf` 第 2 頁片段（Score: `0.5564`），包含「3. 專案目標族群 (Target Users, TA)」完整表格內容。
6. **Agent 決策與最終結果 (Final Answer - Step 3)**：
   > 這份專案的目標族群包括：
   > 1. **資工系學生**：需求為快速理解課程教材、API 文件及開發環境安裝步驟，預期使用方式是匯入教材或技術文件後，以中文詢問相關概念或操作方式。
   > 2. **初階程式設計者**：需求為理解 README、錯誤排除文件及套件設定說明，預期使用方式是詢問特定設定、參數或文件中記載的操作流程。
   > 3. **開發者/專題成員**：需求為快速定位專案內的技術規格與操作說明，預期使用方式是針對團隊文件查詢設定、功能描述及相依性。
   > [來源: Agent_test.pdf, Page 3 (片段 3)]

---

## 5. 失敗情境分析與解決方法 (Failure Cases)

| 編號 | 失敗狀況 (Failure Case) | 根本原因分析 | 系統解決方法 |
| :--- | :--- | :--- | :--- |
| **FC-01** | **詢問文件未記載的功能**<br>（例如：「請問這個系統支援自動發送 Line 通知嗎？」） | 問題中的「自動」與文件內「自動修改程式碼」產生部分關鍵字重疊（Score `0.5321`），導致檢索器仍回傳了片段，若無限制 LLM 容易自行腦補。 | 在 `SYSTEM_PROMPT` 強制規定必須嚴格依據片段事實回答，並將 `temperature` 設為 `0.0`；實測系統成功拒答並回覆：「目前文件中找不到足夠資訊，請確認是否已匯入相關文件。」 |
| **FC-02** | **使用者輸入空白或無意義空格** | 若直接將空白字串送入檢索器與 LLM，會造成無效的 API Token 消耗或引發向量轉換異常。 | 在 `TechnicalDocQAAgent.run()` 最前端實作輸入檢查 Guardrail，直接攔截並提示「輸入不可為空白」，不消耗任何 LLM 呼叫次數。 |
| **FC-03** | **PDF 特殊項目符號編碼雜訊** | Word 轉存 PDF 時，原始圓點符號在擷取後呈現為 Unicode 私有區字元（如 `\uf0b7`），可能影響後續關鍵字分詞整潔度。 | 已於 `TextCleaner` 進行 NFKC 正規化與控制字元過濾，後續可於階段五（作業三）進一步加入私有區符號替換規則以提升文本潔淨度。 |
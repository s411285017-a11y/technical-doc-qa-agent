import json
import os
from typing import Dict, Any
from src.document_loader import DocumentLoader
from src.retriever import HybridRetriever

class DocumentToolkit:
    def __init__(self, docs_dir: str = "documents"):
        self.docs_dir = docs_dir
        self.loader = DocumentLoader(chunk_size=500, chunk_overlap=100)
        self.retriever = None
        self.load_errors = []
        self.reload_documents()

    def reload_documents(self) -> str:
        try:
            chunks = self.loader.load_directory(self.docs_dir)
            self.retriever = HybridRetriever(chunks, min_score_threshold=0.08)
            return f"成功載入 {len(chunks)} 個文件片段。"
        except Exception as e:
            self.load_errors.append(str(e))
            return f"[Error] 文件載入失敗: {str(e)}"

    def search_technical_docs(self, query: str, top_k: int = 3) -> str:
        """Tool 1: 檢索技術文件片段"""
        if not query or not query.strip():
            return json.dumps({"status": "error", "message": "查詢關鍵字不可為空白"}, ensure_ascii=False)
        if not self.retriever or not self.retriever.is_ready:
            return json.dumps({"status": "error", "message": "知識庫為空或尚未載入有效文件"}, ensure_ascii=False)

        try:
            hits = self.retriever.search(query=query, top_k=top_k)
            if not hits:
                return json.dumps({
                    "status": "no_results",
                    "message": "找不到相關文件片段（分數低於相關性門檻）。請嘗試更換同義關鍵字，或確認問題是否超出文件範圍。"
                }, ensure_ascii=False)

            return json.dumps({"status": "success", "results": hits}, ensure_ascii=False)
        except Exception as e:
            return json.dumps({"status": "error", "message": f"檢索執行異常: {str(e)}"}, ensure_ascii=False)

    def list_loaded_files(self) -> str:
        """Tool 2: 列出目前知識庫中可用的技術文件清單"""
        try:
            if not os.path.exists(self.docs_dir):
                return json.dumps({"status": "error", "message": "文件目錄不存在"}, ensure_ascii=False)
            files = [
                f for f in os.listdir(self.docs_dir)
                if os.path.splitext(f)[1].lower() in DocumentLoader.SUPPORTED_EXTS
            ]
            return json.dumps({"status": "success", "files": files}, ensure_ascii=False)
        except Exception as e:
            return json.dumps({"status": "error", "message": str(e)}, ensure_ascii=False)

# 提供給 OpenAI API 的 Tool Schema 定義
OPENAI_TOOLS_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "search_technical_docs",
            "description": "從已匯入的技術文件 (PDF, MD, TXT) 中檢索與問題最相關的文字片段與來源位置。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "用於檢索的關鍵字或自然語言查詢句"
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "回傳最相關的片段數量，預設為 3",
                        "default": 3
                    }
                },
                "required": ["query"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "list_loaded_files",
            "description": "列出目前系統已匯入的所有技術文件檔名，用於確認知識庫範圍。",
            "parameters": {"type": "object", "properties": {}}
        }
    }
]
import json
from src.retriever import HybridRetriever

# 全域檢索器實例（由 agent.py 初始化載入）
retriever_instance: HybridRetriever | None = None

TOOLS_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "search_technical_docs",
            "description": "從已載入的技術文件中檢索與查詢問題最相關的文字片段與精確頁碼。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "欲檢索的關鍵字或問題描述（不可為空）"
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "回傳最相關的片段數量，預設為 3"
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
            "description": "列出目前知識庫中所有已載入的技術文件檔案名稱。",
            "parameters": {
                "type": "object",
                "properties": {}
            }
        }
    }
]

def execute_tool(tool_name: str, args: dict) -> str:
    """執行工具並包含完整參數型別驗證與例外防護"""
    if tool_name == "list_loaded_files":
        if retriever_instance is None:
            return json.dumps({"status": "error", "message": "檢索器尚未初始化。"}, ensure_ascii=False)
        
        # 直接從 retriever_instance.chunks 萃取所有不重複的來源檔名
        chunks = getattr(retriever_instance, "chunks", [])
        files = sorted({c.source if hasattr(c, "source") else c["source"] for c in chunks})
        return json.dumps({"status": "success", "files": files}, ensure_ascii=False)

    elif tool_name == "search_technical_docs":
        if retriever_instance is None:
            return json.dumps({"status": "error", "message": "檢索器尚未初始化。"}, ensure_ascii=False)

        # 1. 檢查必填參數 query 是否存在且為字串
        query = args.get("query")
        if query is None or not isinstance(query, str) or not query.strip():
            return json.dumps({
                "status": "error",
                "error_type": "MissingOrInvalidParameter",
                "message": "參數 'query' 為必填且必須是非空白字串。"
            }, ensure_ascii=False)

        # 2. 處理本地模型常把 integer 傳成 string (例如 "3") 的情況
        raw_top_k = args.get("top_k", 3)
        try:
            top_k = int(raw_top_k)
            if top_k <= 0 or top_k > 10:
                top_k = 3
        except (ValueError, TypeError):
            return json.dumps({
                "status": "error",
                "error_type": "InvalidParameterType",
                "message": f"參數 'top_k' 必須為整數，收到無效值：{raw_top_k}"
            }, ensure_ascii=False)

        results = retriever_instance.search(query.strip(), top_k=top_k)
        if not results:
            return json.dumps({
                "status": "no_results",
                "message": "找不到相關度高於門檻的文件片段。"
            }, ensure_ascii=False)

        # 3. 明確生成標準引用字串 exact_citation（兼容 dict 或 tuple/dataclass 回傳格式）
        formatted_results = []
        for idx, item in enumerate(results, 1):
            if isinstance(item, dict):
                source = item["source"]
                location = item["location"]
                content = item["content"]
                score = item.get("score", 0.0)
            elif isinstance(item, tuple) and len(item) == 2:
                chunk, score = item
                source = chunk.source
                location = chunk.location
                content = chunk.content
            else:
                source = item.source
                location = item.location
                content = item.content
                score = getattr(item, "score", 0.0)

            formatted_results.append({
                "rank": idx,
                "source": source,
                "location": location,
                "exact_citation": f"[來源: {source}, {location}]",
                "score": round(float(score), 4),
                "content": content
            })

        return json.dumps({"status": "success", "results": formatted_results}, ensure_ascii=False)

    else:
        return json.dumps({
            "status": "error",
            "error_type": "UnknownTool",
            "message": f"未知的工具名稱：{tool_name}。可用工具僅限：search_technical_docs, list_loaded_files。"
        }, ensure_ascii=False)
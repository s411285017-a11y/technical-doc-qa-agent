import os
from src.agent import TechnicalDocQAAgent

def main():
    docs_dir = os.getenv("DOCS_DIR", "documents")
    print("=== 技術文件智慧問答 Agent (輸入 'exit' 離開) ===")
    try:
        agent = TechnicalDocQAAgent(docs_dir=docs_dir)
    except Exception as e:
        print(f"啟動失敗: {e}")
        return

    while True:
        try:
            query = input("\n請輸入問題 > ").strip()
            if query.lower() in {"exit", "quit"}:
                break

            result = agent.run(query)
            print("\n--- 執行追蹤 (Trace) ---")
            for item in result["trace"]:
                print(f"[{item.get('type')}] {item}")

            print("\n--- Agent 回答 ---")
            print(result["answer"])
        except KeyboardInterrupt:
            print("\n已結束程式。")
            break

if __name__ == "__main__":
    main()
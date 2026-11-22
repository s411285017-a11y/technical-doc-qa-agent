import re
import unicodedata

class TextCleaner:
    """技術文件雜訊清洗器：清理排版雜訊，同時保留程式碼區塊完整性。"""

    @staticmethod
    def clean(text: str, file_ext: str = ".txt") -> str:
        if not text or not text.strip():
            return ""

        # 1. Unicode 正規化 (將全形英數、特殊空白轉為標準半形)
        text = unicodedata.normalize("NFKC", text)

        # 2. 移除不可見控制字元 (保留換行 \n 與製表符 \t)
        text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]", "", text)

        # 3. 保護 Markdown 程式碼區塊 (避免後續空白壓縮破壞縮排)
        code_blocks = []
        def _save_code(match):
            code_blocks.append(match.group(0))
            return f"__CODE_BLOCK_{len(code_blocks) - 1}__"

        text = re.sub(r"```[\s\S]*?```", _save_code, text)

        # 4. 針對 PDF 常見雜訊清洗
        if file_ext.lower() == ".pdf":
            # 修復英文跨行斷字連字號 (e.g., "instal-\nlation" -> "installation")
            text = re.sub(r"(\w+)-\n(\w+)", r"\1\2", text)
            # 移除獨立成行的純數字頁碼或 "Page X of Y"
            text = re.sub(r"(?m)^\s*(?:Page\s*\d+(?:\s*of\s*\d+)?|\d+)\s*$", "", text)

        # 5. 清除 HTML 註解與多餘的裝飾性分隔線
        text = re.sub(r"<!--[\s\S]*?-->", "", text)
        text = re.sub(r"(?m)^[-=*_]{4,}\s*$", "", text)

        # 6. 壓縮連續多餘空行 (超過 2 個換行壓縮為 2 個) 與行尾空白
        text = re.sub(r"[ \t]+$", "", text, flags=re.MULTILINE)
        text = re.sub(r"\n{3,}", "\n\n", text)

        # 7. 還原程式碼區塊
        for idx, block in enumerate(code_blocks):
            text = text.replace(f"__CODE_BLOCK_{idx}__", block)

        return text.strip()
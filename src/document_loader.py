import os
from dataclasses import dataclass
from typing import List
from pypdf import PdfReader
from src.text_cleaner import TextCleaner

@dataclass
class DocumentChunk:
    chunk_id: str
    source: str
    location: str
    content: str

class DocumentLoader:
    SUPPORTED_EXTS = {".txt", ".md", ".pdf"}

    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 100):
        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap 必須小於 chunk_size")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.cleaner = TextCleaner()

    def load_directory(self, dir_path: str) -> List[DocumentChunk]:
        if not os.path.exists(dir_path):
            raise FileNotFoundError(f"找不到指定的文件目錄: {dir_path}")

        all_chunks: List[DocumentChunk] = []
        for root, _, files in os.walk(dir_path):
            for file in sorted(files):
                ext = os.path.splitext(file)[1].lower()
                if ext in self.SUPPORTED_EXTS:
                    full_path = os.path.join(root, file)
                    all_chunks.extend(self.load_file(full_path))
        return all_chunks

    def load_file(self, file_path: str) -> List[DocumentChunk]:
        if not os.path.isfile(file_path):
            raise FileNotFoundError(f"檔案不存在: {file_path}")

        ext = os.path.splitext(file_path)[1].lower()
        filename = os.path.basename(file_path)
        chunks: List[DocumentChunk] = []

        if ext == ".pdf":
            reader = PdfReader(file_path)
            for page_idx, page in enumerate(reader.pages, start=1):
                raw_text = page.extract_text() or ""
                cleaned = self.cleaner.clean(raw_text, ext)
                if cleaned:
                    page_chunks = self._split_text(cleaned, filename, f"Page {page_idx}")
                    chunks.extend(page_chunks)
        else:
            with open(file_path, "r", encoding="utf-8", errors="replace") as f:
                raw_text = f.read()
            cleaned = self.cleaner.clean(raw_text, ext)
            if cleaned:
                chunks.extend(self._split_text(cleaned, filename, "Section"))

        return chunks

    def _split_text(self, text: str, filename: str, loc_prefix: str) -> List[DocumentChunk]:
        """具備重疊視窗與段落邊界優先的切分器"""
        chunks = []
        start = 0
        text_len = len(text)
        idx = 1

        while start < text_len:
            end = min(start + self.chunk_size, text_len)
            # 盡量在換行或句號處斷開，避免切斷單字或指令
            if end < text_len:
                for sep in ["\n\n", "\n", "。", ". ", " "]:
                    split_pos = text.rfind(sep, start + self.chunk_size // 2, end)
                    if split_pos != -1:
                        end = split_pos + len(sep)
                        break

            segment = text[start:end].strip()
            if segment:
                chunks.append(
                    DocumentChunk(
                        chunk_id=f"{filename}#chunk_{idx}",
                        source=filename,
                        location=f"{loc_prefix} (片段 {idx})",
                        content=segment,
                    )
                )
                idx += 1

            if end >= text_len:
                break
            start = max(start + 1, end - self.chunk_overlap)

        return chunks
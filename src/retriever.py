import math
import re
from typing import List, Dict, Any
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from src.document_loader import DocumentChunk

class HybridRetriever:
    """混合檢索器：結合 BM25 關鍵字檢索與 TF-IDF 餘弦相似度 (支援中文雙字元與英文詞彙)。"""

    def __init__(self, chunks: List[DocumentChunk], min_score_threshold: float = 0.08):
        self.chunks = chunks
        self.min_score_threshold = min_score_threshold
        self.is_ready = len(chunks) > 0

        if self.is_ready:
            corpus = [c.content for c in chunks]
            tokenized_corpus = [self._tokenize(doc) for doc in corpus]
            self.bm25 = BM25Okapi(tokenized_corpus)
            self.vectorizer = TfidfVectorizer(tokenizer=self._tokenize, token_pattern=None)
            self.tfidf_matrix = self.vectorizer.fit_transform(corpus)

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        """中英混合分詞：英文保留完整單字/參數名，中文採雙字元 (Bigram) 提升檢索召回率。"""
        text = text.lower()
        en_tokens = re.findall(r"[a-z0-9_.-]+", text)
        zh_chars = re.findall(r"[\u4e00-\u9fff]", text)
        zh_bigrams = [zh_chars[i] + zh_chars[i + 1] for i in range(len(zh_chars) - 1)]
        return en_tokens + zh_chars + zh_bigrams

    def search(self, query: str, top_k: int = 3) -> List[Dict[str, Any]]:
        if not self.is_ready or not query or not query.strip():
            return []

        q_tokens = self._tokenize(query)
        if not q_tokens:
            return []

        # 1. 計算 BM25 分數並正規化
        bm25_scores = self.bm25.get_scores(q_tokens)
        max_bm25 = max(bm25_scores) if max(bm25_scores) > 0 else 1.0
        norm_bm25 = [s / max_bm25 for s in bm25_scores]

        # 2. 計算 TF-IDF 餘弦相似度
        q_vec = self.vectorizer.transform([query])
        cos_scores = cosine_similarity(q_vec, self.tfidf_matrix).flatten()

        # 3. 混合加權分數 (0.5 關鍵字 + 0.5 語意)
        results = []
        for idx, chunk in enumerate(self.chunks):
            hybrid_score = 0.5 * norm_bm25[idx] + 0.5 * float(cos_scores[idx])
            if hybrid_score >= self.min_score_threshold:
                results.append({
                    "chunk_id": chunk.chunk_id,
                    "source": chunk.source,
                    "location": chunk.location,
                    "score": round(hybrid_score, 4),
                    "content": chunk.content,
                })

        results.sort(key=lambda x: x["score"], reverse=True)
        return results[:top_k]
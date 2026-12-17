import json
import os
from pathlib import Path
from uuid import uuid4


def load_or_build_hnsw(vectors: list[list[float]], source_path: Path):
    """从已有向量加载或构建余弦距离 HNSW 图，标签对应原始向量位置。"""
    try:
        import hnswlib
        import numpy as np
    except ImportError as exc:
        raise RuntimeError("HNSW 需要 hnswlib 和 numpy，请先运行 pip install -r requirements.txt") from exc

    if not len(vectors) or not len(vectors[0]):
        raise ValueError("向量索引为空，请先构建文档索引")
    dimension = len(vectors[0])
    source_stat = source_path.stat()
    identity = {"size": source_stat.st_size, "mtime_ns": source_stat.st_mtime_ns,
                "count": len(vectors), "dimension": dimension, "m": 16, "ef_construction": 200}
    index_path = source_path.with_suffix(".hnsw")
    meta_path = source_path.with_suffix(".hnsw.json")
    index = hnswlib.Index(space="cosine", dim=dimension)
    if index_path.exists() and meta_path.exists():
        try:
            if json.loads(meta_path.read_text(encoding="utf-8")) == identity:
                index.load_index(str(index_path), max_elements=len(vectors))
                if index.get_current_count() != len(vectors):
                    raise ValueError("HNSW 元素数量与原始向量不一致")
                index.set_ef(100)
                return index
        except (ValueError, OSError, RuntimeError):
            pass  # 缓存损坏时从原始向量重建。

    print(f"[index] building HNSW for {len(vectors)} vectors (first run may take time)", flush=True)
    # M 控制图中连接数量；ef_construction 越大，建图通常越慢但召回可能更好。
    index.init_index(max_elements=len(vectors), ef_construction=200, M=16, random_seed=100)
    for start in range(0, len(vectors), 4096):
        batch = np.asarray(vectors[start:start + 4096], dtype=np.float32)
        if batch.ndim != 2 or batch.shape[1] != dimension or not np.isfinite(batch).all():
            raise ValueError("向量维度不一致或包含非有限数值")
        index.add_items(batch, np.arange(start, start + len(batch)))
    index.set_ef(100)  # 查询搜索范围；数值越大通常越准，但也更慢。

    # 先写临时文件，再替换缓存，避免中途退出留下半写入的索引。
    token = uuid4().hex
    temp_index = index_path.with_name(index_path.name + "." + token + ".tmp")
    temp_meta = meta_path.with_name(meta_path.name + "." + token + ".tmp")
    try:
        index.save_index(str(temp_index))
        temp_meta.write_text(json.dumps(identity), encoding="utf-8")
        os.replace(temp_index, index_path)
        os.replace(temp_meta, meta_path)
    finally:
        temp_index.unlink(missing_ok=True)
        temp_meta.unlink(missing_ok=True)
    return index

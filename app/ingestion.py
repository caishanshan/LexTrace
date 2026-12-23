"""保留条款、标题和页码；长条款内部按 450 字切分、重叠 60 字。"""
import hashlib
import io
import re

from app.schemas import Chunk


def parse_document(name: str, content: bytes) -> list[tuple[int, str]]:
    """按文件类型提取文本，返回 ``(页码, 文本)`` 列表供后续分块使用。"""
    # 从文件名获得扩展名；统一转为小写以兼容 .PDF、.Docx 等命名。
    suffix = name.rsplit(".", 1)[-1].lower()
    if suffix in {"md", "txt"}:
        # utf-8-sig 可同时兼容带 BOM 和不带 BOM 的 UTF-8 文本。
        # 纯文本没有真实页码，因此统一标为第 1 个逻辑页。
        return [(1, content.decode("utf-8-sig"))]
    if suffix == "pdf":
        from pypdf import PdfReader
        # 上传内容在内存中读取，无需先保存临时 PDF 文件。
        # enumerate 从 0 开始，页码对用户展示时从 1 开始。
        return [(i + 1, page.extract_text() or "")
                for i, page in enumerate(PdfReader(io.BytesIO(content)).pages)]
    if suffix == "docx":
        from docx import Document
        # python-docx 同样支持从内存字节流加载 Word 文档。
        doc = Document(io.BytesIO(content))
        # DOCX 没有稳定页码，使用逻辑页 1；包含表格文本。
        from docx.table import Table
        text = []
        for block in doc.iter_inner_content():
            # 顺序遍历段落和表格，尽可能保留原文中的内容顺序。
            if isinstance(block, Table):
                # 每一行单元格用分隔符连接，避免表格内容在检索时丢失。
                text.extend(" | ".join(c.text for c in row.cells) for row in block.rows)
            else:
                # 非表格块是普通段落，直接取段落文本。
                text.append(block.text)
        # 将段落与表格行统一组织为一段待切分文本。
        return [(1, "\n".join(text))]
    # 不支持的格式在进入分块和入库流程前明确报错。
    raise ValueError("仅支持 UTF-8 MD/TXT、文本型 PDF、DOCX")


def split_document(name: str, content: bytes, effective_date: str = "") -> list[Chunk]:
    """解析文档并按标题和条款切分为带来源信息的文本块。

    Args:
        name: 文档文件名，用于生成来源信息和文档标识。
        content: 文档原始字节内容。
        effective_date: 可选的文档生效日期。

    Returns:
        按原文顺序排列的文本块列表。

    Raises:
        ValueError: 文档不受支持或未提取到可用文本时抛出。
    """
    doc_id = hashlib.sha256(name.encode() + b"\0" + content + effective_date.encode()).hexdigest()[:24]
    chunks: list[Chunk] = []
    chapter, clause = "", ""

    def flush(lines: list[str], page: int):
        """将当前条款文本按长度切块，并为长条款附加完整父级上下文。"""
        text = "\n".join(lines).strip()
        # 长条款切为多个子块时保留整条原文（上限 2000 字）作为父级上下文，避免截断例外条款。
        parent_text = text[:2000] if len(text) > 450 else ""
        start = 0
        while start < len(text):
            part = text[start:start + 450]
            chunks.append(Chunk(
                chunk_id=f"{doc_id}-{len(chunks):04d}", doc_id=doc_id,
                document_name=name, text=part, chapter=chapter, clause=clause,
                page=page, effective_date=effective_date, parent_text=parent_text,
            ))
            if start + 450 >= len(text):
                break
            start += 390

    for page, text in parse_document(name, content):
        lines: list[str] = []
        for line in text.splitlines():
            line = line.strip()
            heading = re.match(r"^(#{1,6}\s+.+|第[零〇一二三四五六七八九十百千万\d]+章.*)$", line)
            article = re.match(r"^(第\s*[零〇一二三四五六七八九十百千万\d]+\s*条)", line)
            if heading or article:
                flush(lines, page)
                lines = []
                if heading:
                    chapter, clause = line.lstrip("# "), ""
                else:
                    clause = re.sub(r"\s+", "", article.group(1))
            if line:
                lines.append(line)
        flush(lines, page)
    if not chunks:
        raise ValueError("文档没有可提取文本；扫描 PDF 需要先进行 OCR")
    return chunks

import os

os.environ["USER_AGENT"] = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"

from langchain_community.document_loaders import WebBaseLoader

def load_web_content(url: str):
    """使用 WebBaseLoader 从网页加载内容"""
    loader = WebBaseLoader(url)
    docs = loader.load()
    
    if docs:
        print(f"成功加载 {len(docs)} 个文档")
        print(f"文档来源: {docs[0].metadata.get('source', '未知')}")
        
        # 获取内容长度
        content_length = len(docs[0].page_content)
        print(f"文档内容长度: {content_length} 字符")
        
        # 只显示前500个字符作为预览（避开可能有特殊字符的标题）
        content_preview = docs[0].page_content[:500]
        print("\n内容预览 (前500字符):")
        print("=" * 50)
        print(content_preview)
        if content_length > 500:
            print("...")
        print("=" * 50)
    else:
        print("未能加载到任何内容")
    
    return docs

if __name__ == "__main__":
    # 示例：加载网页内容
    url = "https://example.com"
    print(f"正在从 {url} 加载内容...\n")
    documents = load_web_content(url)
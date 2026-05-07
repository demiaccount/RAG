import os
from dotenv import load_dotenv

load_dotenv()

os.environ["USER_AGENT"] = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"

from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

# Kimi API 配置
MOONSHOT_API_KEY = os.getenv("MOONSHOT_API_KEY", "")
MOONSHOT_MODEL = os.getenv("MOONSHOT_MODEL", "moonshot-v1-8k")
MOONSHOT_BASE_URL = "https://api.moonshot.cn/v1"
MOONSHOT_EMBEDDING_MODEL = "text-embedding-v1"  # Kimi 嵌入模型

def load_and_split_web_content(url: str):
    """加载网页内容并分割成小块"""
    loader = WebBaseLoader(url)
    docs = loader.load()

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        length_function=len,
    )
    splits = text_splitter.split_documents(docs)

    print(f"从 {url} 加载并分割成 {len(splits)} 个文档块")
    return splits

def create_vector_store(documents, persist_directory="./vector_store"):
    """创建向量数据库（使用 Kimi Embedding）"""
    embeddings = OpenAIEmbeddings(
        model=MOONSHOT_EMBEDDING_MODEL,
        openai_api_key=MOONSHOT_API_KEY,
        openai_api_base=MOONSHOT_BASE_URL
    )
    vector_store = Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        persist_directory=persist_directory
    )
    print(f"向量数据库已创建，存储在 {persist_directory}")
    return vector_store

def create_rag_chain(retriever):
    """创建 RAG 问答链"""
    llm = ChatOpenAI(
        model=MOONSHOT_MODEL,
        temperature=0,
        openai_api_key=MOONSHOT_API_KEY,
        openai_api_base=MOONSHOT_BASE_URL
    )

    template = """使用以下上下文来回答问题。如果你不知道答案，就说不知道，不要编造答案。

上下文:
{context}

问题: {question}

答案:"""

    prompt = ChatPromptTemplate.from_template(template)

    rag_chain = (
        {"context": retriever, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    return rag_chain

def main():
    # 检查 Kimi API Key
    if not MOONSHOT_API_KEY:
        print("错误: 请在 .env 文件中设置 MOONSHOT_API_KEY")
        return

    # 1. 加载网页内容
    url = "https://www.python.org/about/"
    print(f"步骤1: 加载网页内容 - {url}")
    documents = load_and_split_web_content(url)

    # 2. 创建向量数据库
    print("\n步骤2: 创建向量数据库")
    vector_store = create_vector_store(documents)

    # 3. 创建检索器
    retriever = vector_store.as_retriever(search_kwargs={"k": 3})

    # 4. 创建 RAG 链
    print("\n步骤3: 创建 RAG 问答链 (使用 Kimi)")
    rag_chain = create_rag_chain(retriever)

    # 5. 开始问答
    print("\n" + "=" * 50)
    print("RAG 问答系统已准备就绪! (Kimi Model)")
    print("输入 'exit' 或 'quit' 退出")
    print("=" * 50 + "\n")

    while True:
        question = input("你: ")
        if question.lower() in ["exit", "quit", "q"]:
            print("再见!")
            break
        if not question.strip():
            continue

        try:
            answer = rag_chain.invoke(question)
            print(f"\nAI: {answer}\n")
        except Exception as e:
            print(f"\n错误: {e}\n")

if __name__ == "__main__":
    main()
import os
import sys
# Adiciona o diretório raiz ao path do sistema para permitir importações de 'services'
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from dotenv import load_dotenv
from services.firebase_service import get_firestore_db
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter

load_dotenv()

def process_and_upload_file(filepath):
    """Lê um arquivo de texto, o divide, gera embeddings e salva no Firestore."""
    db = get_firestore_db()
    if not db:
        print("Erro: Conexão com Firestore não disponível. Verifique suas credenciais.")
        return
        
    embeddings_model = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1500, chunk_overlap=150)

    print(f"Processando arquivo: {filepath}...")
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            content = f.read()
    except Exception as e:
        print(f"  - Erro ao ler o arquivo {filepath}: {e}")
        return

    chunks = text_splitter.split_text(content)
    print(f"  - Texto dividido em {len(chunks)} chunks.")

    for i, chunk in enumerate(chunks):
        try:
            vector = embeddings_model.embed_query(chunk)
            doc_data = {
                "fonte": os.path.basename(filepath),
                "chunk_id": i + 1,
                "conteudo": chunk,
                "vetor": vector
            }
            doc_id = f"{os.path.basename(filepath).replace('.txt', '')}_{i+1}"
            db.collection('base_conhecimento_neuro').document(doc_id).set(doc_data)
            print(f"  - Chunk {i+1}/{len(chunks)} salvo no Firestore com ID: {doc_id}")
        except Exception as e:
            print(f"  - Erro ao processar ou salvar o chunk {i+1}: {e}")

if __name__ == '__main__':
    # Crie uma pasta chamada 'knowledge_base' na raiz do projeto
    knowledge_base_dir = 'knowledge_base'
    if not os.path.isdir(knowledge_base_dir):
        print(f"Erro: O diretório '{knowledge_base_dir}' não foi encontrado. Crie-o e adicione seus arquivos .txt de conhecimento.")
    else:
        for filename in os.listdir(knowledge_base_dir):
            if filename.endswith(".txt"):
                process_and_upload_file(os.path.join(knowledge_base_dir, filename))
        print("\nProcesso de ingestão de dados concluído.")
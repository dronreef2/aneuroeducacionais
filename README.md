requirements.txt
(Este arquivo deve ficar na raiz do seu projeto)

Plaintext

Flask
python-dotenv
google-cloud-firestore
firebase-admin
langchain
langchain_google_genai
numpy
2. .env
(Este arquivo deve ficar na raiz do seu projeto. NUNCA o compartilhe ou envie para o GitHub)

Snippet de código

# Cole aqui a sua API Key do Google AI Studio
GOOGLE_API_KEY="SUA_GOOGLE_API_KEY"

# Coloque o caminho para o seu arquivo de credenciais que você baixou do Firebase
# Exemplo: FIREBASE_SERVICE_ACCOUNT_KEY_PATH="./luz-do-saber-firebase-adminsdk.json"
FIREBASE_SERVICE_ACCOUNT_KEY_PATH="COLOQUE_O_CAMINHO_PARA_SUA_CHAVE_AQUI.json"
3. .gitignore
(Este arquivo deve ficar na raiz do seu projeto para proteger seus segredos)

Snippet de código

# Python
__pycache__/
*.pyc
venv/
*.env

# Firebase
.firebase/
firebase-debug.log

# Service Account Key
*.json
4. firestore.rules
(Este arquivo é gerado pelo Firebase CLI. Substitua o conteúdo pelo abaixo)

rules_version = '2';
service cloud.firestore {
  match /databases/{database}/documents {
    // Para desenvolvimento, permite leitura e escrita para usuários autenticados.
    // Em produção, você vai querer regras mais granulares.
    match /{document=**} {
      allow read, write: if request.auth != null;
    }
    
    // A base de conhecimento só pode ser lida pela aplicação, nunca escrita por um cliente.
    match /base_conhecimento_neuro/{docId} {
        allow read: if request.auth != null;
        allow write: if false;
    }
  }
}
5. app.py
(Este arquivo deve ficar na raiz do seu projeto)

Python

import os
from flask import Flask, render_template, request, jsonify
from dotenv import load_dotenv
from services.neuro_analysis_service import perform_analysis

# Carregar variáveis de ambiente do arquivo .env
load_dotenv()

app = Flask(__name__)

@app.route('/')
def index():
    """Renderiza a página principal do projeto."""
    return render_template('index.html')

@app.route('/api/analyze', methods=['POST'])
def api_analyze():
    """Endpoint da API que recebe o texto e o tipo de análise, e retorna o resultado."""
    try:
        data = request.get_json()
        text_content = data.get('text')
        analysis_type = data.get('type')  # Ex: 'cognitive_load', 'emotional_engagement'

        if not text_content or not analysis_type:
            return jsonify({'error': 'Texto e tipo de análise são obrigatórios.'}), 400

        # Chama o serviço principal que orquestra a análise RAG
        analysis_result = perform_analysis(text_content, analysis_type)
        
        return jsonify({
            "analysisType": analysis_type,
            "analysis": analysis_result
        })

    except Exception as e:
        # Log do erro para debugging
        print(f"Erro no endpoint /api/analyze: {e}")
        return jsonify({'error': 'Ocorreu um erro interno no servidor.'}), 500

if __name__ == '__main__':
    # Roda a aplicação. Em um ambiente de produção, use um servidor WSGI como Gunicorn.
    app.run(host='0.0.0.0', port=8080, debug=True)
6. services/firebase_service.py
(Crie a pasta services e salve este arquivo dentro dela)

Python

import firebase_admin
from firebase_admin import credentials, firestore
import os

db = None

def initialize_firebase():
    """
    Inicializa o SDK do Firebase Admin usando as credenciais do ambiente.
    Garante que a inicialização ocorra apenas uma vez (padrão singleton).
    """
    global db
    if not firebase_admin._apps:
        try:
            cred_path = os.getenv('FIREBASE_SERVICE_ACCOUNT_KEY_PATH')
            if not cred_path:
                raise ValueError("A variável de ambiente FIREBASE_SERVICE_ACCOUNT_KEY_PATH não está definida.")
            
            cred = credentials.Certificate(cred_path)
            firebase_admin.initialize_app(cred)
            db = firestore.client()
            print("Firebase SDK inicializado com sucesso.")
        except Exception as e:
            print(f"Erro ao inicializar o Firebase SDK: {e}")
            db = None

def get_firestore_db():
    """Retorna a instância do cliente Firestore. Inicializa se necessário."""
    if db is None:
        initialize_firebase()
    return db

# Inicializa o serviço quando o módulo é importado
get_firestore_db()

7. services/neuro_analysis_service.py
(Salve este arquivo na pasta services)

Python

import os
import numpy as np
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from .firebase_service import get_firestore_db

# Inicializa o LLM e o modelo de Embeddings uma vez para reutilização
llm = ChatGoogleGenerativeAI(model="gemini-1.5-pro-latest", temperature=0.7)
embeddings_model = GoogleGenerativeAIEmbeddings(model="models/embedding-001")

def find_relevant_documents(query, top_k=3):
    """
    Encontra os documentos mais relevantes na base de conhecimento no Firestore.
    Esta implementação busca todos os documentos e calcula a similaridade localmente.
    AVISO: Ineficiente para grandes datasets. Para produção, use um banco de dados vetorial.
    """
    db = get_firestore_db()
    if not db:
        raise ConnectionError("A conexão com o Firestore não está disponível.")
        
    collection_ref = db.collection('base_conhecimento_neuro')
    
    query_vector = embeddings_model.embed_query(query)
    docs = collection_ref.stream()

    similarities = []
    for doc in docs:
        doc_data = doc.to_dict()
        if 'vetor' in doc_data and doc_data['vetor']:
            doc_vector = doc_data['vetor']
            cos_sim = np.dot(query_vector, doc_vector) / (np.linalg.norm(query_vector) * np.linalg.norm(doc_vector))
            similarities.append((cos_sim, doc_data['conteudo']))

    similarities.sort(key=lambda x: x[0], reverse=True)
    return [content for _, content in similarities[:top_k]]

def get_analysis_prompt_template(analysis_type):
    """Retorna o template de prompt mestre para cada tipo de análise."""
    prompts = {
        "cognitive_load": """
        Você é um especialista em psicologia cognitiva aplicada à educação.
        Com base nos seguintes documentos de referência sobre carga cognitiva e memória de trabalho:
        ---
        {context}
        ---
        Analise o texto do usuário abaixo. Sua tarefa é identificar até 3 pontos de alta carga cognitiva.
        Para cada ponto, explique de forma clara e objetiva o PORQUÊ ele é cognitivamente exigente (ex: vocabulário denso, sentenças longas, múltiplos conceitos).
        Em seguida, sugira uma estratégia pedagógica prática e acionável que um professor poderia usar para ajudar os alunos.

        Texto do Usuário:
        ---
        {text}
        ---
        """,
        "emotional_engagement": """
        Você é um neurocientista especializado em narrativas.
        Com base nos seguintes documentos de referência sobre neurociência da emoção:
        ---
        {context}
        ---
        Analise o texto do usuário abaixo. Sua tarefa é criar um 'mapa de calor emocional', identificando até 3 passagens com alto potencial de engajamento emocional.
        Para cada passagem, explique o mecanismo linguístico usado (ex: imagem sensorial, metáfora afetiva) e o provável efeito neurocognitivo no leitor.
        Finalize sugerindo uma pergunta de debate instigante para o professor usar em sala de aula que explore essa resposta emocional.

        Texto do Usuário:
        ---
        {text}
        ---
        """
    }
    return prompts.get(analysis_type, "Faça uma análise geral do seguinte texto: {text}")

def perform_analysis(text_content, analysis_type):
    """Orquestra todo o processo de RAG e retorna a análise final do LLM."""
    query_for_context = f"Quais são os princípios de {analysis_type.replace('_', ' ')} aplicados à análise do trecho: {text_content[:250]}"
    
    relevant_docs = find_relevant_documents(query_for_context)
    if not relevant_docs:
        context = "Nenhum documento de referência encontrado. A análise será baseada no conhecimento geral do modelo."
    else:
        context = "\n\n---\n\n".join(relevant_docs)

    prompt_template = get_analysis_prompt_template(analysis_type)
    final_prompt = prompt_template.format(context=context, text=text_content)
    
    result = llm.invoke(final_prompt)
    return result.content
8. scripts/ingest_data.py
(Crie a pasta scripts e salve este arquivo dentro dela)

Python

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
9. templates/index.html
(Crie a pasta templates e salve este arquivo dentro dela)

HTML

<!DOCTYPE html>
<html lang="pt-br">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Luz do Saber - Análise Neuroeducacional</title>
    <style>
        body { font-family: sans-serif; line-height: 1.6; margin: 2em; background-color: #f4f4f9; }
        .container { max-width: 800px; margin: auto; background: white; padding: 2em; border-radius: 8px; box-shadow: 0 0 10px rgba(0,0,0,0.1); }
        h1, h2 { color: #333; }
        textarea { width: 100%; box-sizing: border-box; padding: 10px; border: 1px solid #ccc; border-radius: 4px; }
        .buttons { margin: 1em 0; }
        button { padding: 10px 15px; border: none; background-color: #007bff; color: white; border-radius: 4px; cursor: pointer; margin-right: 10px; }
        button:hover { background-color: #0056b3; }
        button.loading { background-color: #ccc; cursor: not-allowed; }
        #result { white-space: pre-wrap; background-color: #eee; padding: 1em; border-radius: 4px; min-height: 100px; }
    </style>
</head>
<body>
    <div class="container">
        <h1>Luz do Saber</h1>
        <p>Cole um texto literário abaixo e escolha uma lente de análise baseada em neurociência para obter insights pedagógicos.</p>
        
        <textarea id="textContent" rows="15" placeholder="Cole aqui o texto para análise..."></textarea>
        
        <div class="buttons">
            <button id="btnCognitive" onclick="requestAnalysis('cognitive_load')">Analisar Carga Cognitiva</button>
            <button id="btnEmotional" onclick="requestAnalysis('emotional_engagement')">Mapear Engajamento Emocional</button>
        </div>
        
        <hr>
        
        <h2>Resultado da Análise:</h2>
        <div id="result">Aguardando análise...</div>
    </div>

    <script>
        async function requestAnalysis(analysisType) {
            const textContent = document.getElementById('textContent').value;
            if (!textContent.trim()) {
                alert('Por favor, insira um texto para analisar.');
                return;
            }

            const resultDiv = document.getElementById('result');
            const buttons = document.querySelectorAll('button');
            
            // Desabilitar botões e mostrar feedback de carregamento
            buttons.forEach(btn => btn.classList.add('loading'));
            resultDiv.innerHTML = 'Analisando... Isso pode levar alguns segundos.';

            try {
                const response = await fetch('/api/analyze', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ text: textContent, type: analysisType })
                });

                const data = await response.json();

                if (response.ok) {
                    // Substitui quebras de linha por <br> para exibição correta no HTML
                    resultDiv.innerHTML = data.analysis.replace(/\n/g, '<br>');
                } else {
                    resultDiv.innerText = `Erro: ${data.error || 'Não foi possível processar a análise.'}`;
                }
            } catch (error) {
                resultDiv.innerText = 'Erro de conexão com o servidor. Verifique o console.';
                console.error('Fetch error:', error);
            } finally {
                // Habilitar botões novamente
                buttons.forEach(btn => btn.classList.remove('loading'));
            }
        }
    </script>
</body>
</html>
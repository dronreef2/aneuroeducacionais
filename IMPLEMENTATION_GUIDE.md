Guia de Implementação para Firebase: Projeto Luz do Saber
Para: Gemini Code Assistant
De: Arquiteto do Projeto
Assunto: Cronograma de implementação guiada para a plataforma neuroeducacional "Luz do Saber".

Visão Geral
Sua tarefa é implementar a aplicação web "Luz do Saber". Esta plataforma utilizará um backend Flask, um banco de dados Firestore, e a IA Generativa do Google via LangChain para analisar textos literários através de "Lentes Neurocognitivas". Siga os marcos (Milestones) abaixo em ordem sequencial.

Estrutura Final do Projeto:
/luz-do-saber/
|
├── app.py                   # Arquivo principal do Flask (rotas e inicialização)
├── services/
│   ├── __init__.py
│   ├── firebase_service.py    # Lógica para interagir com o Firebase (Admin SDK)
│   ├── gemini_service.py      # Lógica para chamadas diretas ao Gemini (configuração inicial)
│   └── neuro_analysis_service.py # O cérebro: lógica do RAG e das lentes neurocognitivas
│
├── scripts/
│   └── ingest_data.py         # Script para popular o Firestore com a base de conhecimento
│
├── templates/
│   └── index.html             # Frontend principal da aplicação
│
├── static/
│   └── css/
│       └── style.css
│   └── js/
│       └── main.js            # Lógica de frontend (chamadas de API)
│
├── .env                     # Chaves de API e configurações de ambiente (NÃO ENVIAR AO GIT)
├── .gitignore               # Arquivos a serem ignorados pelo Git
├── requirements.txt         # Dependências do Python
├── firebase.json            # Configuração do Firebase CLI
├── firestore.rules          # Regras de segurança do Firestore
└── firestore.indexes.json   # Índices compostos do Firestore (se necessário)
Milestone 0: Configuração do Ambiente e Firebase
Objetivo: Preparar toda a infraestrutura local e na nuvem.

Ação: Inicialize o projeto Firebase.

Execute firebase init no terminal.

Selecione os seguintes serviços:

Firestore: Crie um banco de dados. Deixe os arquivos firestore.rules e firestore.indexes.json padrão por enquanto.

Hosting: Configure como uma aplicação de página única (single-page app) -> Não. Use a pasta public (ou static) como diretório público.

Ação: Crie o arquivo requirements.txt com as seguintes dependências:

Flask
python-dotenv
google-cloud-firestore
firebase-admin
langchain
langchain_google_genai
numpy # Essencial para cálculos de similaridade de vetores
Ação: Crie o arquivo .env. Este arquivo guardará nossas chaves secretas.

# Cole aqui a sua API Key do Google AI Studio
GOOGLE_API_KEY="SUA_GOOGLE_API_KEY"

# Caminho para o seu arquivo de credenciais do Firebase
FIREBASE_SERVICE_ACCOUNT_KEY_PATH="./path/to/your/serviceAccountKey.json"
Ação: Configure as regras de segurança básicas no arquivo firestore.rules. Para desenvolvimento, podemos começar com regras mais abertas, que serão restringidas depois.

rules_version = '2';
service cloud.firestore {
  match /databases/{database}/documents {
    // Permite leitura e escrita apenas para usuários autenticados
    match /{document=**} {
      allow read, write: if request.auth != null;
    }
    // A base de conhecimento só pode ser lida pela aplicação
    match /base_conhecimento_neuro/{docId} {
        allow read: if request.auth != null;
        allow write: if false; // Ninguém pode escrever, exceto via script de ingestão com credenciais de admin
    }
  }
}
Milestone 1: Fundação do Backend com Flask
Objetivo: Criar um servidor web funcional com a estrutura de arquivos correta.

Ação: Crie o arquivo app.py com a seguinte estrutura básica.

Python

import os
from flask import Flask, render_template, request, jsonify
from dotenv import load_dotenv

# Carregar variáveis de ambiente
load_dotenv()

app = Flask(__name__)

@app.route('/')
def index():
    """Renderiza a página principal."""
    return render_template('index.html')

@app.route('/api/analyze', methods=['POST'])
def api_analyze():
    """Endpoint da API para receber texto e tipo de análise."""
    try:
        data = request.get_json()
        text_content = data.get('text')
        analysis_type = data.get('type') # Ex: 'cognitive_load', 'emotional_engagement'

        if not text_content or not analysis_type:
            return jsonify({'error': 'Texto e tipo de análise são obrigatórios.'}), 400

        # TODO: Chamar o serviço de análise neurocognitiva
        # Por enquanto, retornaremos uma resposta mockada
        mock_response = {
            "analysisType": analysis_type,
            "summary": f"Análise de '{analysis_type}' para o texto fornecido.",
            "details": "Aqui estarão os detalhes completos da análise baseada em neurociência."
        }
        return jsonify(mock_response)

    except Exception as e:
        print(f"Erro na API: {e}")
        return jsonify({'error': 'Ocorreu um erro interno.'}), 500

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=8080, debug=True)
Milestone 2: Integração do Serviço de Análise (RAG)
Objetivo: Construir o cérebro da aplicação, conectando o LangChain, Gemini e a lógica de RAG.

Ação: Crie o arquivo services/neuro_analysis_service.py.

Python

import os
import numpy as np
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from .firebase_service import get_firestore_db # Importaremos do nosso serviço de Firebase

# Inicializa o LLM e o modelo de Embeddings
llm = ChatGoogleGenerativeAI(model="gemini-1.5-pro-latest")
embeddings_model = GoogleGenerativeAIEmbeddings(model="models/embedding-001")

def find_relevant_documents(query, top_k=3):
    """
    Encontra os documentos mais relevantes na base de conhecimento no Firestore.
    Esta é uma implementação simplificada. Para produção, um banco de dados vetorial é recomendado.
    """
    db = get_firestore_db()
    collection_ref = db.collection('base_conhecimento_neuro')

    # 1. Gera o embedding da query
    query_vector = embeddings_model.embed_query(query)

    # 2. Busca todos os documentos (ineficiente para grandes datasets)
    docs = collection_ref.stream()

    # 3. Calcula a similaridade de cosseno
    similarities = []
    for doc in docs:
        doc_data = doc.to_dict()
        if 'vetor' in doc_data and doc_data['vetor']:
            doc_vector = doc_data['vetor']
            # Similaridade de cosseno: (A . B) / (||A|| * ||B||)
            cos_sim = np.dot(query_vector, doc_vector) / (np.linalg.norm(query_vector) * np.linalg.norm(doc_vector))
            similarities.append((cos_sim, doc_data['conteudo']))

    # 4. Ordena e retorna os top_k mais relevantes
    similarities.sort(key=lambda x: x[0], reverse=True)
    return [content for _, content in similarities[:top_k]]

def get_analysis_prompt_template(analysis_type):
    """Retorna o template de prompt mestre para cada tipo de análise."""
    prompts = {
        "cognitive_load": """
        Você é um especialista em psicologia cognitiva aplicada à leitura.
        Com base nos seguintes documentos de referência sobre carga cognitiva e memória de trabalho:
        ---
        {context}
        ---
        Analise o texto do usuário abaixo. Identifique os 3 principais pontos de alta carga cognitiva.
        Para cada ponto, explique POR QUE ele é cognitivamente exigente e sugira uma estratégia pedagógica de 'scaffolding' para um professor aplicar.

        Texto do Usuário:
        ---
        {text}
        ---
        """,
        "emotional_engagement": """
        Você é um neurocientista literário.
        Com base nos seguintes documentos de referência sobre neurociência da emoção e narrativas:
        ---
        {context}
        ---
        Analise o texto do usuário abaixo. Crie um 'mapa de calor emocional', identificando as 3 passagens com maior potencial de engajamento emocional.
        Para cada uma, explique o mecanismo linguístico usado e o provável efeito neurocognitivo. Sugira uma pergunta de debate para o professor usar em sala.

        Texto do Usuário:
        ---
        {text}
        ---
        """
    }
    return prompts.get(analysis_type, "Faça uma análise geral do texto: {text}")

def perform_analysis(text_content, analysis_type):
    """Orquestra o processo de RAG e retorna a análise final."""
    # 1. Define a query para busca de contexto
    query_for_context = f"Como analisar {analysis_type.replace('_', ' ')} no texto: {text_content[:200]}"

    # 2. Encontra documentos relevantes (Retrieval)
    relevant_docs = find_relevant_documents(query_for_context)
    context = "\n\n".join(relevant_docs)

    # 3. Seleciona o template de prompt correto
    prompt_template = get_analysis_prompt_template(analysis_type)
    final_prompt = prompt_template.format(context=context, text=text_content)

    # 4. Invoca o LLM para a geração (Generation)
    result = llm.invoke(final_prompt)
    return result.content
Ação: Crie o services/firebase_service.py para encapsular a conexão com o Firebase.

Python

import firebase_admin
from firebase_admin import credentials, firestore
import os

def initialize_firebase():
    """Inicializa o SDK do Firebase Admin se ainda não foi inicializado."""
    if not firebase_admin._apps:
        cred_path = os.getenv('FIREBASE_SERVICE_ACCOUNT_KEY_PATH')
        cred = credentials.Certificate(cred_path)
        firebase_admin.initialize_app(cred)
    return firestore.client()

db = initialize_firebase()

def get_firestore_db():
    """Retorna a instância do cliente Firestore."""
    return db
Ação: Modifique app.py para usar o novo serviço de análise.

Python

# Em app.py, adicione a importação
from services.neuro_analysis_service import perform_analysis

# ... dentro da rota @app.route('/api/analyze', methods=['POST'])
# Substitua o mock_response por:
analysis_result = perform_analysis(text_content, analysis_type)
return jsonify({
    "analysisType": analysis_type,
    "analysis": analysis_result
})
Milestone 3: Ingestão de Dados (Populando o "Cérebro")
Objetivo: Criar e executar um script para processar seus documentos de neurociência e populá-los no Firestore.

Ação: Crie o arquivo scripts/ingest_data.py.

Python

import os
import sys
# Adiciona o diretório raiz ao path para permitir importações de 'services'
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from dotenv import load_dotenv
from services.firebase_service import get_firestore_db
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter

load_dotenv()

def process_and_upload_file(filepath):
    """Lê um arquivo, o divide, gera embeddings e o salva no Firestore."""
    db = get_firestore_db()
    embeddings_model = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)

    print(f"Processando arquivo: {filepath}...")
    with open(filepath, 'r', encoding='utf-8') as f:
        content = f.read()

    chunks = text_splitter.split_text(content)

    for i, chunk in enumerate(chunks):
        try:
            vector = embeddings_model.embed_query(chunk)
            doc_data = {
                "fonte": os.path.basename(filepath),
                "chunk_id": i,
                "conteudo": chunk,
                "vetor": vector
            }
            # Cria um ID de documento único
            doc_id = f"{os.path.basename(filepath)}_{i}"
            db.collection('base_conhecimento_neuro').document(doc_id).set(doc_data)
            print(f"  - Chunk {i} salvo no Firestore.")
        except Exception as e:
            print(f"  - Erro ao processar chunk {i}: {e}")

if __name__ == '__main__':
    # Crie uma pasta chamada 'knowledge_base' e coloque seus arquivos .txt lá
    knowledge_base_dir = 'knowledge_base'
    for filename in os.listdir(knowledge_base_dir):
        if filename.endswith(".txt"):
            process_and_upload_file(os.path.join(knowledge_base_dir, filename))
    print("Ingestão de dados concluída.")

Instrução: Crie uma pasta knowledge_base, adicione seus artigos de pesquisa (convertidos para .txt) e rode python scripts/ingest_data.py.

Milestone 4: Frontend e Conexão Final
Objetivo: Criar a interface do usuário e o JavaScript para interagir com o backend.

Ação: Crie o arquivo templates/index.html.

HTML

<!DOCTYPE html>
<html lang="pt-br">
<head>
    <meta charset="UTF-8">
    <title>Luz do Saber - Análise Neuroeducacional</title>
</head>
<body>
    <h1>Luz do Saber</h1>
    <textarea id="textContent" rows="15" cols="80" placeholder="Cole aqui o texto para análise..."></textarea>
    <br>
    <button onclick="requestAnalysis('cognitive_load')">Analisar Carga Cognitiva</button>
    <button onclick="requestAnalysis('emotional_engagement')">Mapear Engajamento Emocional</button>
    <hr>
    <h2>Resultado da Análise:</h2>
    <div id="result">Aguardando análise...</div>

    <script>
        async function requestAnalysis(analysisType) {
            const textContent = document.getElementById('textContent').value;
            const resultDiv = document.getElementById('result');
            resultDiv.innerHTML = 'Analisando... Por favor, aguarde.';

            const response = await fetch('/api/analyze', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ text: textContent, type: analysisType })
            });

            if (response.ok) {
                const data = await response.json();
                // Simples formatação de texto para exibir. Pode ser melhorado com Markdown parser.
                resultDiv.innerHTML = `<pre>${data.analysis.replace(/\n/g, '<br>')}</pre>`;
            } else {
                resultDiv.innerText = 'Erro ao processar a análise.';
            }
        }
    </script>
</body>
</html>
Fim do Guia. Com estes arquivos e esta estrutura, a aplicação principal estará funcional. Os próximos passos seriam adicionar autenticação de usuários (Firebase Auth), melhorar o CSS, e fazer o deploy no Firebase Hosting + Cloud Run.
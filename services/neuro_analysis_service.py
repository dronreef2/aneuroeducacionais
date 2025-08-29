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
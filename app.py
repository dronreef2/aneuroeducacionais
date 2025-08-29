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
    app.run(host='0.0.0.0', port=int(os.environ.get('PORT', 8080)), debug=True)
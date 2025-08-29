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
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from google.auth.transport.requests import Request
from googleapiclient.discovery import build
from googleapiclient.http import MediaIoBaseDownload

from docling.document_converter import DocumentConverter

from sentence_transformers import SentenceTransformer

import os
import pickle
import io
import tempfile

from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance, PointStruct

SCOPES = [
    "https://www.googleapis.com/auth/drive.readonly"
]

id_pasta = "1kGDpPkYHl2AXJYb9VCTeH3HcBk0G793u"

def conectar_google_drive():

    credenciais = None

    if os.path.exists("token.pickle"):

        with open("token.pickle", "rb") as token:
            credenciais = pickle.load(token)

    if not credenciais or not credenciais.valid:

        if credenciais and credenciais.expired and credenciais.refresh_token:

            credenciais.refresh(Request())

        else:

            fluxo = InstalledAppFlow.from_client_secrets_file(
                "credentials.json",
                SCOPES
            )

            credenciais = fluxo.run_local_server(
                port=0
            )

        with open("token.pickle", "wb") as token:
            pickle.dump(credenciais, token)

    servico = build(
        "drive",
        "v3",
        credentials=credenciais
    )

    return servico

def listar_arquivos(servico, id):
    pagina = None
    arquivos_finais = []

    while True:
        resultado = servico.files().list(
            q=f"'{id}' in parents and trashed = false",
            pageSize=1000,
            pageToken=pagina,
            fields="nextPageToken, files(id, name, mimeType)"
        ).execute()

        arquivos = resultado.get("files", [])

        for arquivo in arquivos:
                if arquivo["mimeType"] == "application/vnd.google-apps.folder":

                    arquivos_finais.extend(
                        listar_arquivos(servico, arquivo["id"])
                    )

                else:
                    arquivos_finais.append(arquivo)

        pagina = resultado.get("nextPageToken")
        if pagina == None:
            break

    return arquivos_finais

servico = conectar_google_drive()
arquivos = listar_arquivos(servico, id_pasta)
for arquivo in arquivos:
        print("Nome:", arquivo["name"])
        print("ID:", arquivo["id"])
        print("Tipo:", arquivo["mimeType"])
        print()
      
def extrair_texto(arquivos):
    converter = DocumentConverter()
    documentos = []
    texto = ""

    for arquivo in arquivos:
        print(f"Baixando: {arquivo['name']}")
        buffer = io.BytesIO()

        request = servico.files().get_media(
            fileId=arquivo['id']
        )

        downloader = MediaIoBaseDownload(
            buffer,
            request
        )

        done = False

        while not done:
            status, done = downloader.next_chunk()

        buffer.seek(0)

        tempArquivo = tempfile.NamedTemporaryFile(delete=False)
        tempArquivo.write(buffer.getvalue())
        tempArquivo.flush()
        tempArquivo.close()

        resul = converter.convert(tempArquivo.name)

        texto = resul.document.export_to_text()

        os.remove(tempArquivo.name)

        documentos.append({
            "name": arquivo['name'],
            "id": arquivo['id'],
            "mime_type": arquivo['mimeType'],
            "texto": texto
        })
    return documentos
        
documentos_semV = extrair_texto(arquivos)
modelo_embedding = SentenceTransformer("all-MiniLM-L6-v2")

def embeddings(documentos, modelo_embedding):
    for documento in documentos:
        texto = documento['texto']
        embedding_texto = modelo_embedding.encode(texto)
        documento['vector'] = embedding_texto
    return documentos

documentos_comV = embeddings(documentos_semV, modelo_embedding)

size = modelo_embedding.get_embedding_dimension()
client = QdrantClient(path='qdrant_db')

if not client.collection_exists('Editais_ETE'):
    client.create_collection(
        collection_name='Editais_ETE',
        vectors_config=VectorParams(
            size=size,
            distance=Distance.COSINE
        )
    )

def adicionar_dadosBV(documentos_comV, client):
   for i,documento in enumerate(documentos_comV):
    print(f"Adicionando: {documento['name']}")
    client.upsert(
        collection_name = 'Editais_ETE',
        wait = True,
        points = [
            PointStruct(id = i, 
            vector=documento['vector'].tolist(), 
            payload={
                "name": documento['name'],
                "id": documento['id'],
                "mime_type": documento['mime_type'],
                "text": documento['texto']
            }
            )
        ]
    )

adicionar_dadosBV(documentos_comV, client)   
print("Dados adicionados!")

colecoes = client.get_collections()
print(colecoes)

pontos, proximo = client.scroll(
    collection_name="Editais_ETE",
    limit=1000,
    with_payload=True,
    with_vectors=False
)

for ponto in pontos:
    print("ID:", ponto.id)
    print("Arquivo:", ponto.payload["name"])
    print("Texto:", ponto.payload["text"][:50])
    print()

client.close()
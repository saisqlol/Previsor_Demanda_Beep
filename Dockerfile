
FROM python:3.12-slim

# Define o diretório de trabalho dentro do container
WORKDIR /app

# Variáveis de ambiente para otimizar o Python no Docker e Cloud Run
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH="/app" \
    PORT=8080

# Copia apenas o requirements.txt primeiro para otimizar o cache de build do Docker
COPY requirements.txt constraints.txt ./

# Instala as dependências listadas no requirements.txt
RUN pip install --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt -c constraints.txt

# Copia todo o conteúdo do repositório para o container
COPY . .

# Expõe a porta padrão do Cloud Run
EXPOSE 8080

# Inicia o servidor Uvicorn apontando para a sua aplicação FastAPI
CMD ["uvicorn", "modelo_novo.core.main:app", "--host", "0.0.0.0", "--port", "8080"]
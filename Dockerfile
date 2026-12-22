FROM python:3.11-slim
WORKDIR /app
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY *.py ./
RUN python preparar_corpus.py && python -c "import api; api._buscador_padrao()"
RUN useradd -m app && chown -R app /app
USER app
CMD ["sh", "-c", "uvicorn api:criar_app --factory --host 0.0.0.0 --port ${PORT:-8000}"]

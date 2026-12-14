FROM python:3.13-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 SCOUT_DATA_DIR=/data \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt && \
    useradd --create-home scout && mkdir /data && chown scout /data
COPY backend/ backend/
COPY frontend/ frontend/
USER scout
EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health',timeout=3)"
CMD ["python","-m","streamlit","run","frontend/app.py","--server.headless=true","--server.address=0.0.0.0","--server.port=8501"]

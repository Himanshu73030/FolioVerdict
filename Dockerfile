FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HOME=/home/appuser \
    XDG_CACHE_HOME=/home/appuser/.cache \
    MPLCONFIGDIR=/home/appuser/.cache/matplotlib \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0 \
    STREAMLIT_SERVER_PORT=7860 \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_SERVER_MAX_UPLOAD_SIZE=20 \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

WORKDIR /home/appuser/app

# Install Python dependencies as root into global site-packages for clean layer caching
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# Non-root user with UID 1000 (required by Hugging Face Spaces and good VPS hygiene)
RUN useradd --create-home --uid 1000 --shell /usr/sbin/nologin appuser && \
    mkdir -p /home/appuser/.cache/matplotlib /home/appuser/.cache/py-yfinance && \
    chown -R 1000:1000 /home/appuser

# Copy only Streamlit config and runtime application modules
COPY --chown=1000:1000 .streamlit/config.toml ./.streamlit/config.toml
COPY --chown=1000:1000 *.py ./

USER 1000

EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD ["python", "-c", "import os, urllib.request; port = os.environ.get('STREAMLIT_SERVER_PORT', '7860'); urllib.request.urlopen(f'http://127.0.0.1:{port}/_stcore/health', timeout=4)"]

CMD ["streamlit", "run", "app.py"]

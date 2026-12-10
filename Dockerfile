FROM python:3.13-slim

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /app

COPY requirements.txt ./
RUN python -m pip install --no-cache-dir -r requirements.txt

COPY app.py settings.toml ./
COPY okpd2_agent/ okpd2_agent/
COPY data/okpd2.csv data/okpd2_tnved.csv data/okpd2_tnved_pairs.csv data/

CMD ["sh", "-c", "exec python -m streamlit run app.py --server.headless=true --server.address=0.0.0.0 --server.port=${PORT:-8600} --browser.gatherUsageStats=false"]

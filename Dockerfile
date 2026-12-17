FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 APP_ENV=production
WORKDIR /app
COPY requirements-docker.txt .
RUN pip install --no-cache-dir -r requirements-docker.txt
COPY Research_agent ./Research_agent
EXPOSE 8002
CMD ["python", "-m", "Research_agent.main"]

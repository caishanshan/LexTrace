FROM node:22-alpine AS frontend-build
WORKDIR /web
COPY frontend/package.json frontend/angular.json frontend/tsconfig.json frontend/tsconfig.app.json ./
RUN npm install
COPY frontend/src ./src
RUN npm run build

FROM python:3.11-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
ARG INSTALL_RAG=false
COPY pyproject.toml ./
COPY app ./app
RUN if [ "$INSTALL_RAG" = "true" ]; then pip install --no-cache-dir '.[rag]'; else pip install --no-cache-dir .; fi
COPY --from=frontend-build /web/dist/traceable-rag ./frontend/dist/traceable-rag
COPY evaluation ./evaluation
COPY examples ./examples
RUN useradd --create-home appuser && mkdir /app/data && chown appuser:appuser /app/data
USER appuser
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]

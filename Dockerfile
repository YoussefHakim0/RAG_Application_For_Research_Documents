FROM python:3.13-slim
WORKDIR /app
RUN pip install --no-cache-dir "uv>=0.9,<1"
ENV PATH="/app/.venv/bin:$PATH"
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project
COPY src src
RUN uv sync --frozen --no-dev --no-editable
RUN useradd --create-home app && mkdir data && chown app data
USER app
VOLUME /app/data
EXPOSE 8000
CMD ["paper-rag", "serve", "--host", "0.0.0.0"]

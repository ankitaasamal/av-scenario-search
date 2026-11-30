# Serves the search API on CPU. Mount an index built with `cli build`:
#   docker build -t scenario-search .
#   docker run -p 8000:8000 -v $PWD/artifacts:/app/artifacts -v /path/to/images:/path/to/images scenario-search
FROM python:3.11-slim
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -e ".[model,api]"
ENV SCENARIO_INDEX=/app/artifacts
EXPOSE 8000
CMD ["uvicorn", "scenario_search.api:app", "--host", "0.0.0.0", "--port", "8000"]

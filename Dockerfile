# Local and public registry build. Publish the multi-platform image with deploy/Dockerfile.entroly.
FROM python:3.13-slim@sha256:8ecf205d1da0963036b80808e1d91b2a92c6eb305ecf9e663b5b4934e33d0f1f
WORKDIR /app
COPY pyproject.toml PYPI_README.md README.md LICENSE NOTICE ./
COPY docs/assets/logo.png docs/assets/logo.png
COPY entroly/ ./entroly/
RUN python -m pip install --no-cache-dir ".[full]"

# The runtime has no installer, writable application code or root privileges.
RUN python -m pip uninstall -y pip \
    && rm -rf /usr/local/lib/python3.13/ensurepip \
    && groupadd --gid 10001 entroly \
    && useradd --uid 10001 --gid 10001 --create-home --shell /usr/sbin/nologin entroly \
    && install -d -o 10001 -g 10001 -m 0700 /home/entroly/.entroly
ENV HOME=/home/entroly PYTHONDONTWRITEBYTECODE=1 ENTROLY_NO_SELF_HEAL=1
USER 10001:10001

ENV ENTROLY_MCP_PROFILE=public \
    ENTROLY_MCP_PASSIVE=1 \
    ENTROLY_NO_DOCKER=1

HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
    CMD ["python", "-m", "entroly.container_health"]
ENTRYPOINT ["entroly", "serve"]

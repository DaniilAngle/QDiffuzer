FROM python:3.12-slim

# gh CLI for issue filing
RUN apt-get update && apt-get install -y --no-install-recommends curl ca-certificates gpg \
 && curl -fsSL https://cli.github.com/packages/githubcli-archive-keyring.gpg \
      -o /usr/share/keyrings/githubcli-archive-keyring.gpg \
 && echo "deb [signed-by=/usr/share/keyrings/githubcli-archive-keyring.gpg] https://cli.github.com/packages stable main" \
      > /etc/apt/sources.list.d/github-cli.list \
 && apt-get update && apt-get install -y --no-install-recommends gh \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY . /app
RUN pip install --no-cache-dir -e ".[compilers,dev]"

# State lives in a volume so findings and dedup survive restarts.
ENV QFUZZ_DATA=/data
VOLUME /data

# Fail fast if an adapter convention is broken for the installed versions.
CMD python -m pytest -q tests/test_adapters.py -x && exec bash scripts/continuous.sh

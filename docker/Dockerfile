FROM pgvector/pgvector:pg17 AS pg-textsearch-builder

ARG PG_TEXTSEARCH_VERSION=v1.2.0

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        build-essential \
        ca-certificates \
        git \
        postgresql-server-dev-17 \
    && rm -rf /var/lib/apt/lists/*

RUN git clone --branch "${PG_TEXTSEARCH_VERSION}" --depth 1 \
        https://github.com/timescale/pg_textsearch.git /tmp/pg_textsearch \
    && make -C /tmp/pg_textsearch \
    && make -C /tmp/pg_textsearch install DESTDIR=/tmp/pg_textsearch-install

FROM pgvector/pgvector:pg17

COPY --from=pg-textsearch-builder /tmp/pg_textsearch-install/ /

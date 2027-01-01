FROM ubuntu:24.04

RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
    ca-certificates clang cmake g++ libomp-dev make python3-dev python3-venv \
    && rm -rf /var/lib/apt/lists/*

ENV PATH="/opt/venv/bin:$PATH"
COPY requirements-test.txt /tmp/requirements-test.txt
RUN python3 -m venv /opt/venv && python -m pip install --no-cache-dir -r /tmp/requirements-test.txt

WORKDIR /work
COPY LICENSES LICENSES
COPY CMakeLists.txt LICENSE THIRD_PARTY_NOTICES.md pytest.ini ./
COPY cmake cmake
COPY include include
COPY src src
COPY python python
COPY tests tests

ENTRYPOINT ["python", "tests/ci.py"]

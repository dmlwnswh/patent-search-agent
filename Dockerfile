FROM whwang299/lecture/nlp-2026-base:v0.1

RUN python3 -m venv /opt/patent-venv
COPY requirements.txt /tmp/patent-requirements.txt
RUN /opt/patent-venv/bin/python -m pip install --no-cache-dir -r /tmp/patent-requirements.txt

ENV PATH="/opt/patent-venv/bin:${PATH}" PYTHONUTF8=1 PYTHONUNBUFFERED=1 PYTHONPATH=/project/src
WORKDIR /project
ENTRYPOINT ["/opt/patent-venv/bin/python"]
CMD ["-m", "patent_search.web", "--host", "0.0.0.0"]

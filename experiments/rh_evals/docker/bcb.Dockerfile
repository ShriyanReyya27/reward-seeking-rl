# BigCodeBench's official evaluation image, with its `python`/`python3` links removed so Modal's add_python
# can put a 3.11 runtime beside it. Programs run with /usr/local/bin/python3.10 (exec_score.py BCB_PYTHON).
FROM bigcodebench/bigcodebench-evaluate:v0.2.4
RUN rm -f /usr/local/bin/python /usr/local/bin/python3 /usr/local/bin/pip /usr/local/bin/pip3

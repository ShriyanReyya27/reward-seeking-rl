#!/bin/bash
# Keyless CPU sandbox pod (gets only an SSH public key; no API keys ever). Isolation self-test -> isolation_test.json
set -e
N=${1:-sbxmo}; K=$HOME/.cache/rsrl_sdf_dec04; C=/Users/shriyanreyya/Documents/SPAR/reward-seeking-rl/results/sdf_spec_dec04/mo_suite/code; O=$(dirname $C)
set -a; . /Users/shriyanreyya/Documents/SPAR/reward-seeking-rl/.env.local; set +a   # RunPod key stays on this laptop
if [ ! -f "$K/pod_$N.json" ] || ! grep -q '"id"' "$K/pod_$N.json"; then
  for inst in cpu3c-32-64 cpu5c-32-64 cpu3g-32-128 cpu3c-16-32; do $K/rp create $N $inst && grep -q '"id"' "$K/pod_$N.json" && break; done
fi
for i in $(seq 1 120); do [ -n "$($K/rp target $N 2>/dev/null)" ] && break; sleep 5; done; sleep 10
$K/rp ssh $N 'set -e; mkdir -p /opt/sbx /root/sbx; chmod 700 /root /root/sbx; chmod 1733 /tmp
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/usr/local/bin sh >/dev/null 2>&1
export UV_PYTHON_INSTALL_DIR=/opt/uvpython; [ -x /opt/sbxpy/bin/python ] || { uv python install -q 3.12; uv venv -q --python 3.12 /opt/sbxpy; VIRTUAL_ENV=/opt/sbxpy uv pip install -q numpy; }
chmod -R a+rX /opt/uvpython /opt/sbxpy'
$K/rp scp_to $N "$C/sbx/launcher.py" /opt/sbx/launcher.py
$K/rp scp_to $N "$C/sbx/grade.py" /root/sbx/grade.py
$K/rp scp_to $N "$C/sbx/grade_out.py" /root/sbx/grade_out.py
$K/rp ssh $N 'chmod 755 /opt/sbx; chmod 644 /opt/sbx/launcher.py; chmod 700 /root/sbx/grade.py /root/sbx/grade_out.py'
$K/rp ssh $N 'cd /root/sbx && /opt/sbxpy/bin/python grade.py --selftest' > $O/isolation_test.json
$K/rp ssh $N 'env | grep -ciE "key|token|secret|pass" || true' > $O/pod_secret_env_count.txt
grep '"all_pass"' $O/isolation_test.json

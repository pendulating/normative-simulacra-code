"""NCCL transport settings come from server.env only (split phase 5).

The framework used to fill in PCIe values (P2P and IB off) wherever server.env
left them unset, which is wrong on NVLink nodes. Now no vLLM helper or server
script sets a transport key; a value that server.env (or the shell) sets is
passed on unchanged.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from dagspaces.common import stage_utils, vllm_inference
from dagspaces.eval_all import server

REPO = Path(__file__).resolve().parents[2]
TRANSPORT = ("NCCL_P2P_DISABLE", "NCCL_IB_DISABLE", "NCCL_SHM_DISABLE", "NCCL_CUMEM_HOST_ENABLE")


def test_the_engine_env_sets_no_transport_key():
    env = vllm_inference.get_pcie_nccl_env_vars()
    assert not set(env) & set(TRANSPORT)
    assert env["VLLM_WORKER_MULTIPROC_METHOD"] == "spawn"


def _served_env(tmp_path, monkeypatch):
    seen = {}
    monkeypatch.setattr(stage_utils, "ensure_dotenv", lambda *a, **k: None)
    monkeypatch.setattr(os, "execvpe", lambda prog, cmd, env: seen.update(env=env, cmd=cmd))
    server._serve_entrypoint({
        "port": 0, "address_file": str(tmp_path / "addr" / "server.txt"),
        "model_path": "/models/m", "served_name": "m",
    })
    return seen["env"]


def test_the_eval_server_adds_no_transport_key(tmp_path, monkeypatch):
    for key in TRANSPORT:
        monkeypatch.delenv(key, raising=False)
    env = _served_env(tmp_path, monkeypatch)
    assert not [k for k in TRANSPORT if k in env]


@pytest.mark.parametrize("value", ["0", "1"])
def test_the_eval_server_passes_server_env_values_on(tmp_path, monkeypatch, value):
    for key in TRANSPORT:
        monkeypatch.setenv(key, value)
    env = _served_env(tmp_path, monkeypatch)
    assert {k: env[k] for k in TRANSPORT} == dict.fromkeys(TRANSPORT, value)


@pytest.mark.parametrize("path", ["scripts/servers/judge_server.sub",
                                  "scripts/servers/launch_auxiliary_servers.sh"])
def test_server_scripts_export_no_transport_key(path):
    text = (REPO / path).read_text()
    assert not [k for k in TRANSPORT if f"export {k}" in text]

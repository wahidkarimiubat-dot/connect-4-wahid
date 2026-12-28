"""Load + cache the trained Connect Four model; hot-reload when model.pt
changes on disk (e.g. after a retrain)."""
from __future__ import annotations

import os
import threading

import torch

from connect4.net import ConnectFourNet

ROOT = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(ROOT, "connect4", "model.pt")

_lock = threading.Lock()
_net: ConnectFourNet | None = None
_stamp: tuple[int, int] | None = None   # (mtime_ns, size) of loaded file


def _file_stamp():
    try:
        st = os.stat(MODEL_PATH)
    except OSError:
        return None
    return (st.st_mtime_ns, st.st_size)


def get_net() -> ConnectFourNet:
    """Return the current network, reloading the checkpoint if it changed.

    A corrupt/incompatible checkpoint never takes the server down: the
    previous network (or a fresh untrained one) is kept and the load error
    is logged once per file change.
    """
    global _net, _stamp
    stamp = _file_stamp()
    with _lock:
        if _net is not None and stamp == _stamp:
            return _net
        if stamp is None:
            if _net is not None:
                n = _net
                if _stamp is not None:
                    print("[model] checkpoint missing; keeping previous network")
            else:
                n = ConnectFourNet()
        else:
            try:
                state = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
                n = ConnectFourNet()
                n.load_state_dict(state)
            except Exception as e:
                print(f"[model] failed to load checkpoint: {e}")
                n = _net if _net is not None else ConnectFourNet()
        n.eval()
        _net, _stamp = n, stamp
    return _net


def model_trained() -> bool:
    return os.path.exists(MODEL_PATH)

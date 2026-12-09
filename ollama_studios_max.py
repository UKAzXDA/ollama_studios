#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Ollama Studio Pro
=================
Painel web local para o Ollama: conversa com parâmetros avançados, comparação de
modelos, agentes com ferramentas (arquivos e terminal) e gerenciamento completo
de modelos, biblioteca e ambiente offline.

Uso:
    python ollama_studios_pro.py [--port 8765] [--no-browser] [--ollama http://127.0.0.1:11434]

Segurança (resumo):
    * O servidor escuta somente em 127.0.0.1.
    * Toda chamada /api/* exige um token de sessão gerado a cada execução.
    * Host, Origin e Sec-Fetch-Site são validados (bloqueia CSRF e DNS rebinding).
    * POST só aceita application/json.
    * Agentes ficam presos à pasta do projeto; escritas e comandos pedem aprovação.
    * Comandos rodam sem shell, com lista de bloqueio e limite de tempo.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import difflib
import fnmatch
import hashlib
import hmac
import http.server
import json
import os
import platform
import re
import secrets
import shlex
import shutil
import socketserver
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import urllib.error
import urllib.parse
import urllib.request
import uuid
import webbrowser
import zipfile
from pathlib import Path


# ==============================================================================
# 1. NÚCLEO: configuração, armazenamento e utilitários
# ==============================================================================

APP_NAME = "Ollama Studio"
APP_VERSION = "3.0"


def _normalize_host(raw: str) -> str:
    raw = (raw or "").strip().rstrip("/") or "http://127.0.0.1:11434"
    if not re.match(r"^https?://", raw, re.I):
        raw = "http://" + raw
    return raw.replace("//0.0.0.0", "//127.0.0.1")


OLLAMA_HOST = _normalize_host(os.environ.get("OLLAMA_HOST", ""))
PORT = int(os.environ.get("OLLAMA_STUDIO_PORT", "8765"))
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("OLLAMA_STUDIO_DATA", str(BASE_DIR / "studio_data")))
LEGACY_CONFIG = BASE_DIR / "ollama_studio_config.json"
SESSION_TOKEN = secrets.token_urlsafe(32)
MAX_BODY_BYTES = 64 * 1024 * 1024
MAX_STORE_BYTES = 16 * 1024 * 1024


def log(msg: str) -> None:
    print(f"[studio] {msg}", flush=True)


def no_window() -> dict:
    """Evita abrir janelas de console no Windows."""
    if os.name == "nt":
        return {"creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0)}
    return {}


def run_quiet(cmd: list[str], timeout: float = 4.0) -> str:
    try:
        out = subprocess.check_output(
            cmd, stderr=subprocess.DEVNULL, text=True, timeout=timeout, **no_window()
        )
        return out.strip()
    except Exception:
        return ""


def clean_path(value) -> str:
    """Resolve um caminho informado pelo usuário (aspas, ~ e relativos)."""
    raw = str(value or "").strip().strip('"').strip("'")
    if not raw:
        return ""
    try:
        return str(Path(raw).expanduser().resolve())
    except Exception:
        return os.path.normpath(raw)


# ---- JSON em disco (atômico e com trava) -------------------------------------
_FILE_LOCK = threading.RLock()


def read_json(path: Path, default):
    with _FILE_LOCK:
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return default


def write_json_atomic(path: Path, data) -> None:
    with _FILE_LOCK:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, path)


# ---- Configuração ------------------------------------------------------------
CFG_FILE = DATA_DIR / "config.json"


def cfg_load() -> dict:
    data = read_json(CFG_FILE, None)
    if isinstance(data, dict):
        return data
    legacy = read_json(LEGACY_CONFIG, {})
    return legacy if isinstance(legacy, dict) else {}


def cfg_update(**changes) -> dict:
    with _FILE_LOCK:
        cfg = cfg_load()
        cfg.update(changes)
        write_json_atomic(CFG_FILE, cfg)
        return cfg


# ---- Nomes de modelos e favoritos --------------------------------------------
MODEL_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._\-/:@+]*$")


def normalize_model_name(name: str) -> str:
    """Valida o nome e acrescenta ':latest' quando a tag foi omitida."""
    clean = re.sub(r"\s+", "-", str(name or "").strip())
    if not clean or len(clean) > 200 or not MODEL_NAME_RE.match(clean):
        return ""
    if ":" not in clean.rsplit("/", 1)[-1]:
        clean += ":latest"
    return clean


def favorites_get() -> list[str]:
    favs = cfg_load().get("favorites", [])
    seen, out = set(), []
    for item in favs if isinstance(favs, list) else []:
        n = normalize_model_name(str(item))
        if n and n not in seen:
            seen.add(n)
            out.append(n)
    return out


def favorites_set(name: str, state: bool | None = None) -> tuple[bool, list[str]]:
    n = normalize_model_name(name)
    favs = favorites_get()
    if not n:
        return False, favs
    want = (n not in favs) if state is None else bool(state)
    if want and n not in favs:
        favs.append(n)
    elif not want:
        favs = [f for f in favs if f != n]
    cfg_update(favorites=favs)
    return n in favs, favs


def favorites_rename(old: str, new: str, keep_old: bool = False) -> None:
    o, n = normalize_model_name(old), normalize_model_name(new)
    favs = favorites_get()
    if o not in favs:
        return
    out = []
    for f in favs:
        if f == o:
            if keep_old:
                out.append(o)
            if n and n not in out:
                out.append(n)
        elif f not in out:
            out.append(f)
    cfg_update(favorites=out)


# ---- Armazenamento chave/valor para a interface (conversas, perfis...) -------
STORE_KEY_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,60}$")


def _store_path(key: str) -> Path:
    if not STORE_KEY_RE.match(str(key or "")):
        raise ValueError("Chave de armazenamento inválida.")
    return DATA_DIR / "store" / f"{key}.json"


def store_get(key: str):
    return read_json(_store_path(key), None)


def store_set(key: str, value) -> None:
    raw = json.dumps(value, ensure_ascii=False)
    if len(raw.encode("utf-8")) > MAX_STORE_BYTES:
        raise ValueError("Conteúdo grande demais para salvar.")
    write_json_atomic(_store_path(key), value)


def store_delete(key: str) -> bool:
    p = _store_path(key)
    with _FILE_LOCK:
        if p.exists():
            p.unlink()
            return True
    return False


def store_list(prefix: str = "") -> list[str]:
    d = DATA_DIR / "store"
    if not d.exists():
        return []
    return sorted(p.stem for p in d.glob("*.json") if p.stem.startswith(prefix))


def fmt_gb(n: float) -> float:
    return round(float(n), 2)


# ==============================================================================
# 2. HARDWARE E FERRAMENTAS DO SISTEMA
# ==============================================================================

_HW_CACHE = {"t": 0.0, "v": None}


def _detect_gpu() -> tuple[str, float, float]:
    out = run_quiet(["nvidia-smi", "--query-gpu=name,memory.total,memory.free",
                     "--format=csv,noheader,nounits"], 3)
    if out:
        parts = [p.strip() for p in out.splitlines()[0].split(",")]
        if len(parts) >= 3:
            try:
                return parts[0], round(float(parts[1]) / 1024, 2), round(float(parts[2]) / 1024, 2)
            except ValueError:
                pass
    if os.name == "nt":
        raw = run_quiet(["powershell", "-NoProfile", "-Command",
                         "Get-CimInstance Win32_VideoController | Select-Object Name, AdapterRAM | ConvertTo-Json -Compress"], 5)
        try:
            gpus = json.loads(raw) if raw else []
            gpus = [gpus] if isinstance(gpus, dict) else gpus
            best = max(gpus, key=lambda g: int(g.get("AdapterRAM") or 0))
            total = round(int(best.get("AdapterRAM") or 0) / 1024 ** 3, 2)
            return str(best.get("Name") or "GPU").strip(), total, round(total * 0.85, 2)
        except Exception:
            pass
    return "CPU", 0.0, 0.0


def _detect_ram() -> tuple[float, float]:
    try:
        if os.name == "nt":
            import ctypes

            class MEM(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("sullAvailExtendedVirtual", ctypes.c_ulonglong)]

            s = MEM()
            s.dwLength = ctypes.sizeof(MEM)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s))
            return round(s.ullTotalPhys / 1024 ** 3, 2), round(s.ullAvailPhys / 1024 ** 3, 2)
        if platform.system() == "Darwin":
            total = int(run_quiet(["sysctl", "-n", "hw.memsize"]) or 0)
            return round(total / 1024 ** 3, 2), round(total / 1024 ** 3 * 0.5, 2)
        meminfo = Path("/proc/meminfo").read_text()
        kv = {m.group(1): int(m.group(2)) for m in re.finditer(r"^(\w+):\s+(\d+) kB", meminfo, re.M)}
        return round(kv["MemTotal"] / 1024 ** 2, 2), round(kv.get("MemAvailable", kv["MemFree"]) / 1024 ** 2, 2)
    except Exception:
        return 8.0, 4.0


def _detect_cpu_name() -> str:
    name = ""
    if os.name == "nt":
        name = run_quiet(["powershell", "-NoProfile", "-Command",
                          "Get-CimInstance Win32_Processor | Select-Object -First 1 -ExpandProperty Name"], 5)
    elif platform.system() == "Darwin":
        name = run_quiet(["sysctl", "-n", "machdep.cpu.brand_string"])
    else:
        try:
            for line in Path("/proc/cpuinfo").read_text(errors="replace").splitlines():
                if line.lower().startswith("model name"):
                    name = line.split(":", 1)[1]
                    break
        except Exception:
            pass
    name = re.sub(r"\s+", " ", name or "").strip()
    return name or platform.processor() or platform.machine() or "CPU"


def detect_hardware(force: bool = False) -> dict:
    if not force and _HW_CACHE["v"] and time.time() - _HW_CACHE["t"] < 5:
        return _HW_CACHE["v"]
    gpu, vram_total, vram_free = _detect_gpu()
    ram_total, ram_free = _detect_ram()
    safe_vram = round(max(0.0, vram_total - 0.55), 2)
    hw = {
        "os": platform.system(),
        "cpu_name": _detect_cpu_name(),
        "cpu_cores": os.cpu_count() or 1,
        "gpu_name": gpu,
        "has_gpu": vram_total > 0,
        "vram_total_gb": vram_total,
        "vram_free_gb": vram_free,
        "ram_total_gb": ram_total,
        "ram_free_gb": ram_free,
        "safe_vram_model_gb": safe_vram,
        "safe_hybrid_gb": round(safe_vram + max(0.0, ram_free - 1.5), 2),
    }
    _HW_CACHE.update(t=time.time(), v=hw)
    return hw


def find_tool(cmd: str) -> str:
    found = shutil.which(cmd)
    if not found and os.name == "nt":
        local = os.environ.get("LOCALAPPDATA", "")
        extra = {
            "ollama": Path(local) / "Programs" / "Ollama" / "ollama.exe",
            "code": Path(local) / "Programs" / "Microsoft VS Code" / "bin" / "code.cmd",
        }.get(cmd)
        if extra and extra.exists():
            found = str(extra)
    return found or ""


def system_audit() -> dict:
    tools = {}
    for key, cmd in (("ollama", "ollama"), ("git", "git"), ("python", "python"), ("node", "node"),
                     ("vscode", "code"), ("aider", "aider"), ("nvidia_smi", "nvidia-smi")):
        path = find_tool(cmd)
        tools[key] = {"installed": bool(path), "path": path}
    disks = []
    models_dir = ollama_models_dir()
    try:
        du = shutil.disk_usage(models_dir if models_dir.exists() else Path.home())
        disks.append({"label": "Modelos", "path": str(models_dir),
                      "free_gb": round(du.free / 1024 ** 3, 1), "total_gb": round(du.total / 1024 ** 3, 1)})
    except Exception:
        pass
    cont = Path.home() / ".continue" / "config.json"
    return {"tools": tools, "disks": disks, "continue_configured": cont.exists(), "continue_path": str(cont)}


def ollama_models_dir() -> Path:
    env = clean_path(os.environ.get("OLLAMA_MODELS", ""))
    return Path(env) if env else Path.home() / ".ollama" / "models"


def apply_persisted_models_dir() -> None:
    d = clean_path(cfg_load().get("models_dir") or "")
    if d:
        os.environ["OLLAMA_MODELS"] = d


def set_models_directory(new_dir: str) -> str:
    cleaned = clean_path(new_dir)
    if not cleaned:
        raise ValueError("Informe um caminho válido.")
    target = Path(cleaned)
    target.mkdir(parents=True, exist_ok=True)
    os.environ["OLLAMA_MODELS"] = str(target)
    if os.name == "nt":
        try:
            subprocess.run(["setx", "OLLAMA_MODELS", str(target)], stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL, timeout=8, **no_window())
        except Exception:
            pass
    cfg_update(models_dir=str(target))
    return str(target)


_START_LOCK = threading.Lock()
OLLAMA_STARTING = threading.Event()


def ollama_is_local() -> bool:
    host = (urllib.parse.urlparse(OLLAMA_HOST).hostname or "").lower()
    return host in ("127.0.0.1", "localhost", "::1", "0.0.0.0", "")


def start_ollama(wait: float = 20.0) -> dict:
    """Inicia `ollama serve` em segundo plano (somente quando o Ollama é local) e espera ele responder."""
    if ollama_status()["online"]:
        return {"ok": True, "started": False, "message": "O Ollama já está em execução."}
    if not ollama_is_local():
        return {"ok": False, "started": False,
                "message": f"O Ollama configurado ({OLLAMA_HOST}) fica em outro computador. Inicie-o lá."}
    with _START_LOCK:
        if ollama_status()["online"]:  # outra requisição acabou de iniciar
            return {"ok": True, "started": False, "message": "O Ollama já está em execução."}
        OLLAMA_STARTING.set()
        try:
            env = os.environ.copy()
            netloc = urllib.parse.urlparse(OLLAMA_HOST).netloc
            if netloc:
                env["OLLAMA_HOST"] = netloc
            if os.name == "nt":
                kw = {"creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)}
            else:
                kw = {"start_new_session": True}
            quiet = dict(stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            exe, launched = find_tool("ollama"), False
            if exe:
                try:
                    subprocess.Popen([exe, "serve"], env=env, **quiet, **kw)
                    launched = True
                except OSError as e:
                    log(f"Falha ao executar {exe}: {e}")
            if not launched and platform.system() == "Darwin":
                try:
                    subprocess.Popen(["open", "-a", "Ollama"], **quiet)
                    launched = True
                except OSError:
                    pass
            if not launched:
                return {"ok": False, "started": False,
                        "message": "Ollama não encontrado neste computador. Instale em https://ollama.com/download e tente de novo."}
            deadline = time.time() + wait
            while time.time() < deadline:
                time.sleep(0.4)
                if ollama_status()["online"]:
                    return {"ok": True, "started": True, "message": "Ollama iniciado."}
            return {"ok": False, "started": True,
                    "message": "O Ollama foi iniciado, mas ainda não respondeu. Aguarde alguns segundos e atualize."}
        finally:
            OLLAMA_STARTING.clear()


def restart_ollama() -> dict:
    """Reinicia o servidor do Ollama sem derrubar este painel."""
    if os.name == "nt":
        for image in ("ollama app.exe", "ollama.exe"):
            subprocess.run(["taskkill", "/IM", image, "/F"], stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL, timeout=10, **no_window())
    else:
        # -x casa só o nome exato do processo (o `pkill -f ollama` antigo também matava este painel).
        subprocess.run(["pkill", "-x", "ollama"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=8)
    time.sleep(1.0)
    result = start_ollama(wait=25)
    result["models_dir"] = str(ollama_models_dir())
    if result["ok"]:
        result["message"] = "Ollama reiniciado."
    return result


def sync_continue_config() -> dict:
    names = sorted(m["name"] for m in list_models(light=True))
    if not names:
        raise RuntimeError("Nenhum modelo instalado para configurar o Continue.dev.")
    chat = [n for n in names if not re.search(r"embed|bge|minilm", n, re.I)] or names
    auto = chat[0]
    for n in chat:
        if re.search(r"(1\.5b|0\.5b|1b|3b)", n, re.I) and re.search(r"code", n, re.I):
            auto = n
            break
    entries = [{"title": f"Local: {n}", "provider": "ollama", "model": n, "apiBase": OLLAMA_HOST} for n in chat[:8]]
    path = Path.home() / ".continue" / "config.json"
    write_json_atomic(path, {
        "models": entries,
        "tabAutocompleteModel": {"title": f"Autocomplete: {auto}", "provider": "ollama", "model": auto, "apiBase": OLLAMA_HOST},
        "allowAnonymousTelemetry": False,
    })
    return {"ok": True, "path": str(path), "count": len(entries), "autocomplete": auto}


PIP_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._\-]*(\[[A-Za-z0-9,._\-]+\])?((==|>=|<=|~=|!=|<|>)[A-Za-z0-9.*+!_\-]+)?$")


def pip_download(dest_dir: str, packages: str) -> dict:
    """Baixa .whl para uso offline. Os nomes são validados (nada de opções como --index-url)."""
    dest = clean_path(dest_dir)
    if not dest:
        raise ValueError("Informe a pasta de destino.")
    pkgs = [p for p in re.split(r"[\s,]+", packages or "") if p]
    if not pkgs:
        raise ValueError("Informe ao menos um pacote (ex.: requests pytest).")
    bad = [p for p in pkgs if not PIP_NAME_RE.match(p)]
    if bad:
        raise ValueError(f"Nome de pacote inválido: {bad[0]}")
    Path(dest).mkdir(parents=True, exist_ok=True)
    proc = subprocess.run([sys.executable, "-m", "pip", "download", "-d", dest, "--", *pkgs],
                          capture_output=True, text=True, encoding="utf-8", errors="replace",
                          timeout=300, **no_window())
    return {"ok": proc.returncode == 0, "dest_dir": dest, "output": (proc.stdout + "\n" + proc.stderr)[-8000:]}


# ==============================================================================
# 3. CLIENTE DO OLLAMA, MODELOS E BIBLIOTECA
# ==============================================================================

class OllamaError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status
        self.message = message


def _error_message(body, fallback: str = "") -> str:
    text = body.decode("utf-8", "replace") if isinstance(body, bytes) else str(body or "")
    try:
        obj = json.loads(text)
        if isinstance(obj, dict) and obj.get("error"):
            return str(obj["error"])
    except ValueError:
        pass
    return text.strip() or fallback


def _unreachable(exc: Exception) -> str:
    return f"Não foi possível falar com o Ollama em {OLLAMA_HOST}. Ele está em execução? ({exc})"


def ollama_request(method: str, path: str, payload: dict | None = None, timeout: float = 300):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(OLLAMA_HOST + path, data=data, method=method,
                                 headers={"Content-Type": "application/json"} if data else {})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", "replace").strip()
            if not raw:
                return resp.status, {"ok": True}
            try:
                obj = json.loads(raw)
            except ValueError:
                obj = json.loads([ln for ln in raw.splitlines() if ln.strip()][-1])
            return resp.status, obj if isinstance(obj, dict) else {"data": obj}
    except urllib.error.HTTPError as e:
        return e.code, {"error": _error_message(e.read(), str(e))}
    except Exception as e:
        return 502, {"error": _unreachable(e)}


def ollama_stream(path: str, payload: dict, cancel: threading.Event | None = None, timeout: float = 900):
    """Gera objetos JSON de uma resposta NDJSON do Ollama; fecha a conexão ao cancelar."""
    req = urllib.request.Request(OLLAMA_HOST + path, data=json.dumps(payload).encode("utf-8"), method="POST",
                                 headers={"Content-Type": "application/json"})
    try:
        resp = urllib.request.urlopen(req, timeout=timeout)
    except urllib.error.HTTPError as e:
        raise OllamaError(e.code, _error_message(e.read(), str(e)))
    except Exception as e:
        raise OllamaError(502, _unreachable(e))

    finished = threading.Event()
    if cancel is not None:
        def watch():
            while not finished.is_set():
                if cancel.wait(0.4):
                    try:
                        resp.close()
                    except Exception:
                        pass
                    return
        threading.Thread(target=watch, daemon=True).start()
    try:
        for raw in resp:
            if cancel is not None and cancel.is_set():
                return
            line = raw.strip()
            if not line:
                continue
            try:
                evt = json.loads(line)
            except ValueError:
                continue
            if isinstance(evt, dict) and evt.get("error"):
                raise OllamaError(500, str(evt["error"]))
            yield evt
    except (OSError, ValueError):
        if cancel is None or not cancel.is_set():
            raise
    finally:
        finished.set()
        try:
            resp.close()
        except Exception:
            pass


def ollama_status() -> dict:
    code, data = ollama_request("GET", "/api/version", timeout=2.5)
    return {"online": code < 400, "version": data.get("version", "") if code < 400 else "", "host": OLLAMA_HOST,
            "error": data.get("error", "") if code >= 400 else "", "starting": OLLAMA_STARTING.is_set(),
            "local": ollama_is_local()}


# ---- Capacidades e categorias -------------------------------------------------
def guess_capabilities(name: str, families=None) -> list[str]:
    low = (name or "").lower()
    fam = " ".join(str(f).lower() for f in (families or []))
    if re.search(r"embed|bge|minilm|arctic-embed|gte", low):
        return ["embedding"]
    caps = ["completion"]
    if re.search(r"vision|llava|moondream|minicpm-v|pixtral|-vl|vl:|gemma3|qwen2\.5vl|bakllava|ocr", low) or re.search(r"clip|mllama", fam):
        caps.append("vision")
    if re.search(r"llama3\.[1-3]|qwen2\.5|qwen3|mistral|mixtral|command-r|gpt-oss|granite|hermes|firefunction|devstral|smollm2|phi4-mini", low):
        caps.append("tools")
    if re.search(r"deepseek-r1|qwq|qwen3|gpt-oss|magistral|phi4-reasoning|thinking|cogito", low):
        caps.append("thinking")
    return caps


def infer_category(name: str, caps=None, desc: str = "") -> str:
    low = f"{name} {' '.join(caps or [])} {desc}".lower()
    if re.search(r"embed|bge|minilm", low):
        return "embedding"
    if re.search(r"coder|code|devstral|starcoder|codellama|copilot", low):
        return "code"
    if "vision" in low or re.search(r"llava|moondream|minicpm-v|pixtral|-vl", low):
        return "vision"
    if re.search(r"thinking|deepseek-r1|reasoning|qwq|marco-o1", low):
        return "reasoning"
    return "general"


_INFO_CACHE: dict[tuple, dict] = {}


def model_info(name: str, digest: str = "") -> dict:
    """Capacidades e janela de contexto de um modelo (cache por nome+digest)."""
    key = (name, digest)
    if key in _INFO_CACHE:
        return _INFO_CACHE[key]
    code, data = ollama_request("POST", "/api/show", {"model": name}, timeout=20)
    if code >= 400:
        return {"capabilities": guess_capabilities(name), "context_length": 0}
    details = data.get("details") or {}
    mi = data.get("model_info") or {}
    ctx = next((int(v) for k, v in mi.items() if k.endswith(".context_length") and isinstance(v, (int, float))), 0)
    caps = data.get("capabilities") or guess_capabilities(name, details.get("families"))
    info = {"capabilities": list(caps), "context_length": ctx}
    _INFO_CACHE[key] = info
    return info


def list_models(light: bool = False) -> list[dict]:
    code, tags = ollama_request("GET", "/api/tags", timeout=10)
    if code >= 400:
        raise OllamaError(code, tags.get("error", "Falha ao listar modelos"))
    models = tags.get("models") or []
    loaded = {}
    c2, ps = ollama_request("GET", "/api/ps", timeout=5)
    if c2 < 400:
        for m in ps.get("models") or []:
            loaded[m.get("name") or m.get("model")] = {
                "size": m.get("size", 0), "size_vram": m.get("size_vram", 0), "expires_at": m.get("expires_at", ""),
                "context_length": m.get("context_length", 0)}
    favs = set(favorites_get())
    infos: dict[str, dict] = {}
    if not light and models:
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
            futs = {pool.submit(model_info, m["name"], m.get("digest", "")): m["name"] for m in models}
            for f, n in futs.items():
                try:
                    infos[n] = f.result(timeout=30)
                except Exception:
                    infos[n] = {"capabilities": guess_capabilities(n), "context_length": 0}
    out = []
    for m in models:
        n = m["name"]
        d = m.get("details") or {}
        info = infos.get(n) or {"capabilities": guess_capabilities(n, d.get("families")), "context_length": 0}
        out.append({
            "name": n, "size": m.get("size", 0), "digest": (m.get("digest") or "")[:12],
            "modified_at": m.get("modified_at", ""), "family": d.get("family", ""),
            "parameter_size": d.get("parameter_size", ""), "quantization": d.get("quantization_level", ""),
            "capabilities": info["capabilities"], "context_length": info["context_length"],
            "category": infer_category(n, info["capabilities"]),
            "favorite": normalize_model_name(n) in favs, "loaded": loaded.get(n),
        })
    return out


def model_details(name: str) -> dict:
    code, data = ollama_request("POST", "/api/show", {"model": name}, timeout=30)
    if code >= 400:
        raise OllamaError(code, data.get("error", "Modelo não encontrado"))
    mi = data.get("model_info") or {}
    keep = {k: v for k, v in mi.items() if not isinstance(v, (list, dict)) and not k.startswith("tokenizer.")}
    return {"name": name, "details": data.get("details") or {}, "capabilities": data.get("capabilities") or guess_capabilities(name),
            "parameters": data.get("parameters", ""), "template": data.get("template", ""), "system": data.get("system", ""),
            "modelfile": data.get("modelfile", ""), "license": (data.get("license") or "")[:1500], "model_info": keep}


def load_model(name: str, keep_alive: str = "30m") -> dict:
    code, data = ollama_request("POST", "/api/generate", {"model": name, "prompt": "", "keep_alive": keep_alive, "stream": False}, timeout=600)
    if code >= 400:
        raise OllamaError(code, data.get("error", "Falha ao carregar"))
    return {"ok": True}


def unload_model(name: str) -> dict:
    code, data = ollama_request("POST", "/api/generate", {"model": name, "prompt": "", "keep_alive": 0, "stream": False}, timeout=60)
    if code >= 400:
        raise OllamaError(code, data.get("error", "Falha ao descarregar"))
    return {"ok": True}


def _ok(code: int, data: dict, default_msg: str) -> dict:
    if code >= 400 or data.get("error"):
        raise OllamaError(code if code >= 400 else 500, data.get("error", default_msg))
    return data


def copy_model(source: str, dest: str) -> str:
    d = normalize_model_name(dest)
    if not source or not d:
        raise ValueError("Origem e destino são obrigatórios.")
    _ok(*ollama_request("POST", "/api/copy", {"source": source, "destination": d}), "Falha ao copiar")
    favorites_rename(source, d, keep_old=True)
    return d


def rename_model(old: str, new: str) -> str:
    n = normalize_model_name(new)
    if not old or not n:
        raise ValueError("Nomes obrigatórios.")
    if normalize_model_name(old) == n:
        raise ValueError("O novo nome é igual ao atual.")
    _ok(*ollama_request("POST", "/api/copy", {"source": old, "destination": n}), "Falha ao renomear")
    if n not in {m["name"] for m in list_models(light=True)}:
        raise RuntimeError(f"Não foi possível confirmar a cópia '{n}'. O original foi mantido.")
    _ok(*ollama_request("DELETE", "/api/delete", {"model": old, "name": old}), "Falha ao remover o nome antigo")
    favorites_rename(old, n, keep_old=False)
    return n


def delete_model(name: str) -> None:
    _ok(*ollama_request("DELETE", "/api/delete", {"model": name, "name": name}), "Falha ao excluir")
    favorites_set(name, False)


def create_model(name: str, base: str = "", system: str = "", parameters: dict | None = None,
                 template: str = "", modelfile: str = "") -> str:
    n = normalize_model_name(name)
    if not n:
        raise ValueError("Nome inválido para o novo modelo.")
    if modelfile.strip():
        fields = parse_modelfile(modelfile)
        base, system = fields.get("from", base), fields.get("system", system)
        template = fields.get("template", template)
        parameters = {**(parameters or {}), **fields.get("parameters", {})}
    if not base:
        raise ValueError("Informe o modelo base (FROM).")
    payload: dict = {"model": n, "from": base, "stream": False}
    if system.strip():
        payload["system"] = system
    if template.strip():
        payload["template"] = template
    clean_params = {}
    for k, v in (parameters or {}).items():
        if k in ("temperature", "top_p", "top_k", "repeat_penalty", "num_ctx", "num_gpu", "num_predict", "seed", "min_p", "stop"):
            clean_params[k] = v
    if clean_params:
        payload["parameters"] = clean_params
    _ok(*ollama_request("POST", "/api/create", payload, timeout=600), "Falha ao criar modelo")
    favorites_rename(base, n, keep_old=True)
    return n


def parse_modelfile(text: str) -> dict:
    """Interpreta um Modelfile simples (FROM, SYSTEM, TEMPLATE, PARAMETER)."""
    out: dict = {"parameters": {}}
    stops: list[str] = []
    pos = 0
    pat = re.compile(r'^\s*(FROM|SYSTEM|TEMPLATE|PARAMETER)\s+(.*)$', re.I)
    lines = text.replace("\r\n", "\n").split("\n")
    while pos < len(lines):
        m = pat.match(lines[pos])
        pos += 1
        if not m:
            continue
        key, rest = m.group(1).lower(), m.group(2)
        if key in ("system", "template") and rest.lstrip().startswith('"""'):
            body = rest.lstrip()[3:]
            while '"""' not in body and pos < len(lines):
                body += "\n" + lines[pos]
                pos += 1
            out[key] = body.split('"""')[0].strip("\n")
        elif key in ("system", "template"):
            out[key] = rest.strip().strip('"')
        elif key == "from":
            out["from"] = rest.strip().strip('"')
        else:
            parts = rest.strip().split(None, 1)
            if len(parts) == 2:
                pk, pv = parts[0].lower(), parts[1].strip().strip('"')
                if pk == "stop":
                    stops.append(pv)
                else:
                    try:
                        out["parameters"][pk] = int(pv) if re.fullmatch(r"-?\d+", pv) else float(pv)
                    except ValueError:
                        out["parameters"][pk] = pv
    if stops:
        out["parameters"]["stop"] = stops
    return out


# ---- Biblioteca online (ollama.com) com cache e catálogo embutido --------------
LIBRARY_CACHE = DATA_DIR / "library_cache.json"
LIBRARY_TTL = 6 * 3600
_LIBRARY_LOCK = threading.Lock()

BUILTIN_LIBRARY = [
    ("llama3.2", ["1b", "3b"], "Modelos compactos da Meta para uso geral e dispositivos modestos.", ["tools"]),
    ("llama3.1", ["8b", "70b"], "Família Llama 3.1 com contexto longo e bom uso de ferramentas.", ["tools"]),
    ("llama3.2-vision", ["11b", "90b"], "Llama com entrada de imagens.", ["vision"]),
    ("qwen3", ["0.6b", "1.7b", "4b", "8b", "14b", "30b", "32b"], "Qwen 3 com modo de raciocínio e ferramentas.", ["tools", "thinking"]),
    ("qwen2.5", ["0.5b", "1.5b", "3b", "7b", "14b", "32b"], "Qwen 2.5 multilíngue para uso geral.", ["tools"]),
    ("qwen2.5-coder", ["0.5b", "1.5b", "3b", "7b", "14b", "32b"], "Especializado em programação.", ["tools"]),
    ("gemma3", ["1b", "4b", "12b", "27b"], "Gemma 3 do Google, com visão nos tamanhos maiores.", ["vision"]),
    ("deepseek-r1", ["1.5b", "7b", "8b", "14b", "32b", "70b"], "Raciocínio passo a passo.", ["thinking"]),
    ("gpt-oss", ["20b", "120b"], "Modelos abertos da OpenAI com raciocínio e ferramentas.", ["tools", "thinking"]),
    ("mistral", ["7b"], "Mistral 7B, rápido e equilibrado.", ["tools"]),
    ("phi4", ["14b"], "Phi 4 da Microsoft, forte em lógica.", []),
    ("phi4-mini", ["3.8b"], "Phi 4 mini com suporte a ferramentas.", ["tools"]),
    ("codellama", ["7b", "13b", "34b"], "Llama ajustado para código.", []),
    ("starcoder2", ["3b", "7b", "15b"], "Modelos de código e autocompletar.", []),
    ("devstral", ["24b"], "Agente de código da Mistral.", ["tools"]),
    ("llava", ["7b", "13b", "34b"], "Modelo de visão e linguagem.", ["vision"]),
    ("moondream", ["1.8b"], "Visão minúscula para dispositivos limitados.", ["vision"]),
    ("nomic-embed-text", ["latest"], "Embeddings de texto.", ["embedding"]),
    ("mxbai-embed-large", ["335m"], "Embeddings de alta qualidade.", ["embedding"]),
    ("bge-m3", ["567m"], "Embeddings multilíngues.", ["embedding"]),
]


def _estimate_size_gb(tag: str) -> float:
    t = (tag or "").strip().lower()
    if t in ("latest", ""):
        return 4.5
    m = re.match(r"^e?(\d+(?:\.\d+)?)([mbt])$", t)
    if not m:
        return 4.5
    num, unit = float(m.group(1)), m.group(2)
    if unit == "m":
        return round(max(0.05, num / 1000 * 0.8), 2)
    if unit == "t":
        return round(num * 620, 1)
    return round(max(0.3, num * 0.62), 1)


def _builtin_catalog() -> list[dict]:
    items = []
    for slug, tags, desc, caps in BUILTIN_LIBRARY:
        for tag in tags:
            items.append({"name": f"{slug}:{tag}", "slug": slug, "tag": tag, "size_gb": _estimate_size_gb(tag),
                          "category": infer_category(slug, caps, desc), "caps": caps, "desc": desc, "source": "embutido"})
    return items


def _fetch_html(url: str) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 OllamaStudio/3.0", "Accept": "text/html,*/*"})
    with urllib.request.urlopen(req, timeout=15) as resp:
        return resp.read(3_000_000).decode("utf-8", "replace")


def _parse_library_html(html_text: str) -> list[dict]:
    found: dict[str, dict] = {}
    for m in re.finditer(r'href=["\']/library/([a-zA-Z0-9._-]+)["\']', html_text):
        slug = m.group(1).strip().lower()
        if not slug or slug == "library":
            continue
        chunk = html_text[max(0, m.start() - 200): min(len(html_text), m.end() + 1800)]
        plain = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", chunk)).strip().lower()
        tags = sorted(set(re.findall(r"\b(\d+(?:\.\d+)?[mbt]|e\d+b)\b", plain))) or ["latest"]
        dm = re.search(r"x-test-search-response-description[^>]*>([^<]+)<", chunk, re.I)
        desc = re.sub(r"\s+", " ", dm.group(1)).strip() if dm else f"Modelo {slug}."
        caps = [c for c in ("vision", "tools", "thinking", "embedding") if re.search(rf"\b{c}\b", plain)]
        cat = infer_category(slug, caps, desc)
        for tag in tags[:8]:
            name = f"{slug}:{tag}"
            found.setdefault(name, {"name": name, "slug": slug, "tag": tag, "size_gb": _estimate_size_gb(tag),
                                    "category": cat, "caps": caps, "desc": desc, "source": "ollama.com"})
    return list(found.values())


def library_catalog(force: bool = False) -> dict:
    cache = read_json(LIBRARY_CACHE, {}) if isinstance(read_json(LIBRARY_CACHE, {}), dict) else {}
    items, ts = cache.get("items") or [], float(cache.get("updated_at") or 0)
    if items and not force and time.time() - ts < LIBRARY_TTL:
        return {"items": items, "updated_at": ts, "online": True}
    with _LIBRARY_LOCK:
        fetched: list[dict] = []
        for url in ("https://ollama.com/library", "https://ollama.com/search?c=tools"):
            try:
                fetched.extend(_parse_library_html(_fetch_html(url)))
            except Exception:
                continue
        if fetched:
            dedup = {it["name"].lower(): it for it in fetched}
            items, ts = list(dedup.values()), time.time()
            write_json_atomic(LIBRARY_CACHE, {"updated_at": ts, "items": items})
            return {"items": items, "updated_at": ts, "online": True}
    if items:
        return {"items": items, "updated_at": ts, "online": False}
    return {"items": _builtin_catalog(), "updated_at": 0, "online": False}


# ==============================================================================
# 4. DOWNLOADS (pull) E TRANSFERÊNCIA DE MODELOS
# ==============================================================================

PULL_JOBS: dict[str, dict] = {}
PULL_LOCK = threading.Lock()
_PULL_CANCEL: dict[str, threading.Event] = {}


def _pull_snapshot(job: dict) -> dict:
    return {k: v for k, v in job.items() if not k.startswith("_")}


def _pull_worker(job_id: str) -> None:
    with PULL_LOCK:
        job = PULL_JOBS.get(job_id)
        cancel = _PULL_CANCEL.get(job_id)
        if not job or cancel is None:
            return
        model = job["model"]
        job.update(status="downloading", text="Conectando...", error="")
    layers: dict[str, list[int]] = job.setdefault("_layers", {})
    samples: list[tuple[float, int]] = []
    try:
        for evt in ollama_stream("/api/pull", {"model": model, "stream": True}, cancel=cancel, timeout=3600):
            status = str(evt.get("status", ""))
            total, done = int(evt.get("total") or 0), int(evt.get("completed") or 0)
            digest = evt.get("digest")
            if digest and total:
                layers[digest] = [total, done]
            all_total = sum(v[0] for v in layers.values())
            all_done = sum(v[1] for v in layers.values())
            now = time.time()
            samples.append((now, all_done))
            samples[:] = [s for s in samples if now - s[0] <= 6]
            speed = 0.0
            if len(samples) >= 2 and samples[-1][0] > samples[0][0]:
                speed = max(0.0, (samples[-1][1] - samples[0][1]) / (samples[-1][0] - samples[0][0]))
            with PULL_LOCK:
                cur = PULL_JOBS.get(job_id)
                if not cur or cur["status"] in ("paused", "removed"):
                    return
                pct = int(all_done / all_total * 100) if all_total else cur["percent"]
                if status == "success":
                    pct = 100
                cur.update(text=status or "Baixando...", percent=min(pct, 100), completed=all_done, total=all_total,
                           speed=speed, eta=int((all_total - all_done) / speed) if speed > 0 and all_total else 0)
        with PULL_LOCK:
            cur = PULL_JOBS.get(job_id)
            if cur and cur["status"] == "downloading":
                cur.update(status="done", percent=100, text="Concluído", speed=0, eta=0)
    except OllamaError as e:
        with PULL_LOCK:
            cur = PULL_JOBS.get(job_id)
            if cur and cur["status"] not in ("paused", "removed"):
                cur.update(status="error", text=e.message, error=e.message, speed=0)
    except Exception as e:
        with PULL_LOCK:
            cur = PULL_JOBS.get(job_id)
            if cur and cur["status"] not in ("paused", "removed"):
                cur.update(status="error", text=str(e), error=str(e), speed=0)


def pull_start(name: str) -> dict:
    model = normalize_model_name(name)
    if not model:
        raise ValueError("Nome de modelo inválido.")
    with PULL_LOCK:
        existing = PULL_JOBS.get(model)
        if existing and existing["status"] in ("downloading", "queued"):
            return _pull_snapshot(existing)
        job = {"id": model, "model": model, "status": "queued", "text": "Na fila...", "percent": 0,
               "completed": 0, "total": 0, "speed": 0, "eta": 0, "error": "", "started_at": time.time()}
        PULL_JOBS[model] = job
        _PULL_CANCEL[model] = threading.Event()
    threading.Thread(target=_pull_worker, args=(model,), daemon=True).start()
    return _pull_snapshot(job)


def pull_control(job_id: str, action: str) -> dict:
    with PULL_LOCK:
        job = PULL_JOBS.get(job_id)
        if not job:
            raise KeyError("Download não encontrado.")
        if action == "pause":
            if job["status"] in ("downloading", "queued"):
                job.update(status="paused", text="Pausado", speed=0)
                _PULL_CANCEL[job_id].set()
        elif action == "resume":
            if job["status"] in ("paused", "error"):
                _PULL_CANCEL[job_id] = threading.Event()
                job.update(status="queued", text="Continuando...", error="")
                threading.Thread(target=_pull_worker, args=(job_id,), daemon=True).start()
        elif action in ("remove", "cancel"):
            job["status"] = "removed"
            _PULL_CANCEL[job_id].set()
            PULL_JOBS.pop(job_id, None)
            return {"removed": True}
        else:
            raise ValueError("Ação inválida.")
        return _pull_snapshot(job)


def pull_list() -> list[dict]:
    with PULL_LOCK:
        return [_pull_snapshot(j) for j in PULL_JOBS.values()]


# ---- Exportar / importar -------------------------------------------------------
DIGEST_RE = re.compile(r"^sha256[:-][0-9a-f]{64}$")


def _parse_ref(name: str) -> tuple[str, str]:
    n = normalize_model_name(name)
    repo, tag = n.rsplit(":", 1) if ":" in n.rsplit("/", 1)[-1] else (n, "latest")
    return repo, tag


def export_model_zip(name: str, dest_dir: str) -> str:
    models_dir = ollama_models_dir()
    repo, tag = _parse_ref(name)
    # nome curto -> library/<nome>; hf.co/... e usuario/modelo mantêm o host/namespace.
    parts = repo.split("/")
    if len(parts) == 1:
        manifest_rel = Path("registry.ollama.ai", "library", parts[0], tag)
        arc_repo = f"registry.ollama.ai/library/{parts[0]}"
    elif "." in parts[0] or ":" in parts[0]:
        manifest_rel = Path(*parts, tag)
        arc_repo = "/".join(parts)
    else:
        manifest_rel = Path("registry.ollama.ai", *parts, tag)
        arc_repo = "registry.ollama.ai/" + "/".join(parts)
    manifest = models_dir / "manifests" / manifest_rel
    if not manifest.is_file():
        raise FileNotFoundError(f"Manifesto não encontrado em {manifest}")
    data = json.loads(manifest.read_text(encoding="utf-8"))
    digests = [data.get("config", {}).get("digest")] + [layer.get("digest") for layer in data.get("layers", [])]
    digests = [d for d in digests if d and DIGEST_RE.match(d)]
    out_dir = Path(clean_path(dest_dir) or ".")
    out_dir.mkdir(parents=True, exist_ok=True)
    zip_path = out_dir / (re.sub(r"[^A-Za-z0-9._-]+", "_", name) + ".zip")
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as zf:
        zf.writestr("export_meta.json", json.dumps({"model_name": normalize_model_name(name), "repo": arc_repo, "tag": tag}, indent=2))
        zf.write(manifest, arcname=f"manifests/{arc_repo}/{tag}")
        for d in digests:
            blob = models_dir / "blobs" / d.replace(":", "-")
            if blob.is_file():
                zf.write(blob, arcname=f"blobs/{blob.name}")
    return str(zip_path)


def _safe_member(member: str) -> str:
    p = Path(member.replace("\\", "/"))
    if p.is_absolute() or ".." in p.parts or not p.parts:
        raise ValueError(f"Caminho inválido no pacote: {member}")
    top = p.parts[0]
    if top == "blobs":
        if len(p.parts) != 2 or not DIGEST_RE.match(p.parts[1]):
            raise ValueError(f"Blob inválido no pacote: {member}")
    elif top != "manifests":
        raise ValueError(f"Entrada inesperada no pacote: {member}")
    return "/".join(p.parts)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _import_gguf(src: Path, model_name: str) -> None:
    if re.search(r'["\n\r]', str(src)):
        raise ValueError("O caminho do arquivo contém caracteres inválidos.")
    digest = sha256_file(src)
    code, _ = ollama_request("HEAD", f"/api/blobs/sha256:{digest}", timeout=15)
    if code >= 400:
        req = urllib.request.Request(f"{OLLAMA_HOST}/api/blobs/sha256:{digest}", data=open(src, "rb"), method="POST",
                                     headers={"Content-Type": "application/octet-stream", "Content-Length": str(src.stat().st_size)})
        try:
            urllib.request.urlopen(req, timeout=3600).close()
        except Exception as e:
            raise RuntimeError(f"Falha ao enviar o arquivo ao Ollama: {e}")
    code, data = ollama_request("POST", "/api/create", {"model": model_name, "files": {src.name: f"sha256:{digest}"}, "stream": False}, timeout=900)
    if code >= 400:  # versões antigas do Ollama
        code, data = ollama_request("POST", "/api/create", {"model": model_name, "modelfile": f'FROM "{src.as_posix()}"\n', "stream": False}, timeout=900)
    _ok(code, data, "Erro ao importar GGUF")


def import_model(file_path: str, custom_name: str = "") -> str:
    src = Path(clean_path(file_path))
    if not src.is_file():
        raise FileNotFoundError(f"Arquivo não encontrado: {src}")
    suffix = src.suffix.lower()
    if suffix == ".zip":
        models_dir = ollama_models_dir()
        models_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(src) as zf:
            if "export_meta.json" not in zf.namelist():
                raise ValueError("O ZIP não tem export_meta.json (não foi exportado por este painel).")
            meta = json.loads(zf.read("export_meta.json").decode("utf-8"))
            orig = normalize_model_name(meta.get("model_name", ""))
            root = models_dir.resolve()
            for member in zf.namelist():
                if member == "export_meta.json" or member.endswith("/"):
                    continue
                dest = (root / _safe_member(member)).resolve()
                if root not in dest.parents:
                    raise ValueError(f"Tentativa de escrita fora da pasta de modelos: {member}")
                dest.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(member) as s, open(dest, "wb") as o:
                    shutil.copyfileobj(s, o, 1024 * 1024)
        final = normalize_model_name(custom_name) if custom_name.strip() else orig
        if custom_name.strip() and orig and final != orig:
            _ok(*ollama_request("POST", "/api/copy", {"source": orig, "destination": final}), "Erro ao renomear")
        return final or orig
    if suffix == ".gguf":
        name = normalize_model_name(custom_name or src.stem)
        if not name:
            raise ValueError("Nome inválido.")
        _import_gguf(src, name)
        return name
    raise ValueError("Use um arquivo .zip exportado ou um .gguf.")


# ==============================================================================
# 5. WORKSPACE SEGURO: arquivos e comandos dos agentes
# ==============================================================================

IGNORED_DIRS = {".git", "node_modules", "__pycache__", ".venv", "venv", "env", "dist", "build", ".ollama_bak",
                ".next", ".mypy_cache", ".pytest_cache", ".idea", ".vscode", "target", ".gradle", ".cache"}
PROTECTED_PARTS = {".git", ".ollama_bak"}
MAX_READ_CHARS = 30000
MAX_WRITE_BYTES = 2 * 1024 * 1024
MAX_TOOL_OUTPUT = 12000

# Padrões que nunca são executados, mesmo no modo automático.
BLOCKED_COMMANDS = [
    (r"(^|\s)rm\s+(-[a-z]*r[a-z]*f|-[a-z]*f[a-z]*r|--recursive)\b[^\n]*(\s/($|\s)|\s~|\s\*|\s\.\.?($|\s)|\s[a-zA-Z]:[\\/]?($|\s))", "remoção recursiva de áreas amplas"),
    (r"\b(del|erase)\b[^\n]*\s/[sq]\b", "remoção em massa (del /s)"),
    (r"\brmdir\b[^\n]*\s/s\b", "remoção recursiva (rmdir /s)"),
    (r"\b(mkfs|fdisk|diskpart)(\.\w+)?\b|(^|[\s;&|])format(\.com)?\s+[a-zA-Z]:", "formatação ou particionamento de disco"),
    (r"\bdd\s+if=", "escrita direta em disco (dd)"),
    (r"\b(shutdown|reboot|poweroff|halt|init\s+0)\b", "desligar ou reiniciar o computador"),
    (r"(^|[\s;&|])(sudo|doas|runas)\b|^\s*su(\s|$)", "elevação de privilégio"),
    (r"\b(curl|wget|iwr|invoke-webrequest|invoke-restmethod)\b[^\n]*(\||;)\s*(sh|bash|zsh|iex|invoke-expression|powershell|python)", "baixar e executar código remoto"),
    (r"\b(iex|invoke-expression)\b", "execução dinâmica de PowerShell"),
    (r"powershell(\.exe)?\b[^\n]*(-enc|-encodedcommand|-e\s)", "PowerShell codificado"),
    (r"\breg\s+(delete|add|import)\b", "alteração do registro do Windows"),
    (r"\bchmod\s+(-r\s+)?[0-7]*7[0-7]*\s+/($|\s)", "permissões amplas na raiz"),
    (r":\(\)\s*\{", "fork bomb"),
    (r"\b(netsh|schtasks|crontab|launchctl|systemctl)\b", "alteração de serviços do sistema"),
    (r"\b(git\s+push|git\s+remote\s+add)\b", "publicação em repositório remoto"),
    (r"\bgit\s+(reset\s+--hard|clean\s+-[a-z]*f)", "descarta alterações do git sem volta"),
]
SHELL_TOKENS = {"&&", "||", "|", ";", ">", ">>", "<", "&", "2>", "2>&1", "`"}


class Workspace:
    """Pasta de projeto isolada: todo caminho é resolvido e confinado à raiz."""

    def __init__(self, path: str):
        raw = clean_path(path)
        if not raw:
            raise ValueError("Informe a pasta do projeto.")
        p = Path(raw)
        if not p.is_dir():
            raise FileNotFoundError(f"Pasta não encontrada: {raw}")
        if p == Path(p.anchor) or p == Path.home():
            raise PermissionError("Escolha a pasta de um projeto, não a raiz do disco nem a pasta do usuário.")
        self.root = p

    def resolve(self, rel: str = ".") -> Path:
        text = str(rel or ".").replace("\\", "/").strip().strip('"')
        cand = Path(text)
        target = (cand if cand.is_absolute() else self.root / cand).resolve()
        if target != self.root and self.root not in target.parents:
            raise PermissionError(f"Caminho fora da pasta do projeto: {rel}")
        return target

    def rel(self, p: Path) -> str:
        r = p.resolve().relative_to(self.root).as_posix()
        return r or "."

    def check_writable(self, target: Path) -> None:
        parts = set(target.relative_to(self.root).parts)
        if parts & PROTECTED_PARTS:
            raise PermissionError("Pastas .git e .ollama_bak são protegidas.")

    # ---- leitura ----
    def tree(self, max_files: int = 400) -> list[dict]:
        out = []
        for cur, dirs, files in os.walk(self.root):
            dirs[:] = sorted(d for d in dirs if d not in IGNORED_DIRS and not d.startswith("."))
            for f in sorted(files):
                if f.startswith(".") and f not in (".env.example", ".gitignore", ".editorconfig"):
                    continue
                fp = Path(cur) / f
                try:
                    out.append({"path": fp.relative_to(self.root).as_posix(), "size": fp.stat().st_size})
                except OSError:
                    continue
                if len(out) >= max_files:
                    return out
        return out

    def list_files(self, path: str = ".", depth: int = 2) -> str:
        base = self.resolve(path)
        if not base.is_dir():
            raise NotADirectoryError(f"Não é uma pasta: {path}")
        depth = max(1, min(int(depth or 2), 6))
        lines: list[str] = []

        def walk(d: Path, level: int):
            if len(lines) >= 300:
                return
            try:
                entries = sorted(d.iterdir(), key=lambda e: (not e.is_dir(), e.name.lower()))
            except OSError:
                return
            for e in entries:
                if e.name in IGNORED_DIRS or (e.name.startswith(".") and e.name not in (".gitignore", ".env.example")):
                    continue
                pad = "  " * level
                if e.is_dir():
                    lines.append(f"{pad}{e.name}/")
                    if level + 1 < depth:
                        walk(e, level + 1)
                else:
                    try:
                        size = e.stat().st_size
                    except OSError:
                        size = 0
                    lines.append(f"{pad}{e.name} ({size} B)")
                if len(lines) >= 300:
                    lines.append("... (lista truncada)")
                    return

        walk(base, 0)
        return "\n".join(lines) or "(pasta vazia)"

    @staticmethod
    def _is_binary(p: Path) -> bool:
        try:
            with open(p, "rb") as f:
                return b"\x00" in f.read(4096)
        except OSError:
            return True

    def read_text(self, path: str, start: int = 1, end: int = 0, numbered: bool = True) -> str:
        p = self.resolve(path)
        if not p.is_file():
            raise FileNotFoundError(f"Arquivo não encontrado: {path}")
        if self._is_binary(p):
            raise ValueError("Arquivo binário: não é possível ler como texto.")
        lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
        start = max(1, int(start or 1))
        end = int(end or 0) or len(lines)
        chunk = lines[start - 1:end]
        text = "\n".join(f"{i}\t{ln}" for i, ln in enumerate(chunk, start)) if numbered else "\n".join(chunk)
        if len(text) > MAX_READ_CHARS:
            text = text[:MAX_READ_CHARS] + f"\n... [truncado; arquivo tem {len(lines)} linhas. Use start_line/end_line]"
        return text or "(arquivo vazio)"

    def search(self, pattern: str, path: str = ".", glob: str = "", ignore_case: bool = True, max_results: int = 60) -> str:
        if not pattern or len(pattern) > 300:
            raise ValueError("Padrão vazio ou longo demais.")
        try:
            rx = re.compile(pattern, re.I if ignore_case else 0)
        except re.error as e:
            raise ValueError(f"Expressão regular inválida: {e}")
        base = self.resolve(path)
        hits: list[str] = []
        files = [base] if base.is_file() else None
        if files is None:
            files = []
            for cur, dirs, names in os.walk(base):
                dirs[:] = [d for d in dirs if d not in IGNORED_DIRS and not d.startswith(".")]
                files.extend(Path(cur) / n for n in names if not glob or fnmatch.fnmatch(n, glob))
        for fp in files:
            try:
                if fp.stat().st_size > 1_500_000 or self._is_binary(fp):
                    continue
                for i, line in enumerate(fp.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
                    if rx.search(line):
                        hits.append(f"{self.rel(fp)}:{i}: {line.strip()[:200]}")
                        if len(hits) >= max_results:
                            return "\n".join(hits) + f"\n... (limite de {max_results} resultados)"
            except OSError:
                continue
        return "\n".join(hits) or "Nenhuma ocorrência."

    # ---- escrita ----
    def plan_write(self, path: str, content: str) -> dict:
        p = self.resolve(path)
        self.check_writable(p)
        if p.is_dir():
            raise IsADirectoryError(f"{path} é uma pasta.")
        if len(content.encode("utf-8")) > MAX_WRITE_BYTES:
            raise ValueError("Conteúdo maior que 2 MB.")
        old = p.read_text(encoding="utf-8", errors="replace") if p.is_file() else None
        return {"path": self.rel(p), "old": old, "new": content, "created": old is None}

    def plan_edit(self, path: str, old_text: str, new_text: str, replace_all: bool = False) -> dict:
        p = self.resolve(path)
        self.check_writable(p)
        if not p.is_file():
            raise FileNotFoundError(f"Arquivo não encontrado: {path}")
        if not old_text:
            raise ValueError("old_text não pode ser vazio.")
        cur = p.read_text(encoding="utf-8", errors="replace")
        n = cur.count(old_text)
        if n == 0:
            raise ValueError("old_text não foi encontrado. Releia o arquivo e copie o trecho exato (incluindo espaços).")
        if n > 1 and not replace_all:
            raise ValueError(f"old_text aparece {n} vezes. Inclua mais contexto ou use replace_all=true.")
        new = cur.replace(old_text, new_text) if replace_all else cur.replace(old_text, new_text, 1)
        return {"path": self.rel(p), "old": cur, "new": new, "created": False}

    @staticmethod
    def make_diff(plan: dict, max_lines: int = 300) -> str:
        old = (plan["old"] or "").splitlines()
        new = plan["new"].splitlines()
        diff = list(difflib.unified_diff(old, new, fromfile="(novo arquivo)" if plan["created"] else "antes",
                                         tofile=plan["path"], lineterm="", n=2))
        if len(diff) > max_lines:
            diff = diff[:max_lines] + [f"... (+{len(diff) - max_lines} linhas)"]
        return "\n".join(diff)

    def apply_plan(self, plan: dict, changes: dict) -> dict:
        p = self.resolve(plan["path"])
        backup = None
        if plan["old"] is not None and plan["path"] not in changes:
            bak = self.root / ".ollama_bak" / f"{plan['path']}.{time.strftime('%Y%m%d_%H%M%S')}.bak"
            bak.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, bak)
            backup = str(bak)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(plan["new"], encoding="utf-8", newline="")
        if plan["path"] not in changes:
            changes[plan["path"]] = {"path": plan["path"], "created": plan["created"], "backup": backup}
        return {"path": plan["path"], "bytes": len(plan["new"].encode("utf-8")), "created": plan["created"]}

    def revert(self, changes: dict) -> list[dict]:
        done = []
        for ch in list(changes.values()):
            try:
                p = self.resolve(ch["path"])
                if ch["created"]:
                    if p.is_file():
                        p.unlink()
                    done.append({"path": ch["path"], "action": "removido"})
                elif ch.get("backup") and Path(ch["backup"]).is_file():
                    shutil.copy2(ch["backup"], p)
                    done.append({"path": ch["path"], "action": "restaurado"})
            except Exception as e:
                done.append({"path": ch["path"], "action": f"falhou: {e}"})
        changes.clear()
        return done

    # ---- comandos ----
    @staticmethod
    def split_command(cmd: str) -> list[str]:
        try:
            argv = shlex.split(cmd, posix=(os.name != "nt"))
        except ValueError as e:
            raise ValueError(f"Comando mal formatado: {e}")
        if os.name == "nt":
            argv = [a[1:-1] if len(a) > 1 and a[0] == a[-1] == '"' else a for a in argv]
        return argv

    def command_check(self, cmd: str) -> dict:
        """Retorna {'blocked': motivo|None, 'warnings': [...], 'argv': [...]}"""
        cmd = (cmd or "").strip()
        if not cmd:
            raise ValueError("Comando vazio.")
        if len(cmd) > 2000 or "\n" in cmd or "\r" in cmd:
            raise ValueError("Comando longo demais ou com várias linhas. Execute um comando por vez.")
        for rx, why in BLOCKED_COMMANDS:
            if re.search(rx, cmd, re.I):
                return {"blocked": why, "warnings": [], "argv": []}
        argv = self.split_command(cmd)
        if not argv:
            raise ValueError("Comando vazio.")
        if any(a in SHELL_TOKENS for a in argv):
            raise ValueError("Pipes, redirecionamentos, '&&' e ';' não são suportados. Execute um comando por vez.")
        warnings = []
        for a in argv[1:]:
            if a.startswith("-"):
                continue
            looks_path = a.startswith(("/", "~", "\\")) or re.match(r"^[A-Za-z]:[\\/]", a) or ".." in Path(a.replace("\\", "/")).parts
            if looks_path:
                try:
                    t = Path(a).expanduser()
                    t = t if t.is_absolute() else (self.root / t)
                    t = t.resolve()
                    if t != self.root and self.root not in t.parents:
                        warnings.append(f"Acessa um caminho fora do projeto: {a}")
                except Exception:
                    warnings.append(f"Caminho suspeito: {a}")
        if re.search(r"\b(rm|del|rmdir|rd|remove-item|mv|move)\b", argv[0], re.I):
            warnings.append("Comando destrutivo ou que move arquivos.")
        if re.search(r"\b(npm|pip|pip3|yarn|pnpm|cargo|go|gem|composer)\b", argv[0], re.I) and any(a in ("install", "add", "i", "get") for a in argv[1:3]):
            warnings.append("Instala dependências (pode acessar a internet).")
        return {"blocked": None, "warnings": warnings, "argv": argv}

    def run_command(self, cmd: str, timeout: int, cancel: threading.Event | None = None) -> dict:
        chk = self.command_check(cmd)
        if chk["blocked"]:
            raise PermissionError(f"Comando bloqueado: {chk['blocked']}.")
        argv = chk["argv"]
        exe = shutil.which(argv[0], path=os.environ.get("PATH")) or (argv[0] if Path(argv[0]).is_file() else None)
        if not exe:
            raise FileNotFoundError(f"Comando não encontrado no PATH: {argv[0]}")
        if os.name == "nt" and exe.lower().endswith((".cmd", ".bat")) and any(re.search(r'[%^&|<>"]', a) for a in argv[1:]):
            raise ValueError("Argumentos com caracteres especiais não são permitidos em scripts .cmd/.bat.")
        env = {k: v for k, v in os.environ.items() if not re.search(r"(KEY|TOKEN|SECRET|PASSWORD|PASSWD|CREDENTIAL)", k, re.I)}
        env.update(PYTHONIOENCODING="utf-8", PYTHONUTF8="1", NO_COLOR="1", CI="1")
        timeout = max(5, min(int(timeout or 60), 300))
        kw: dict = no_window()
        if os.name != "nt":
            kw["start_new_session"] = True
        out_f, err_f = tempfile.TemporaryFile(), tempfile.TemporaryFile()
        t0 = time.time()
        status = "ok"
        try:
            proc = subprocess.Popen([exe, *argv[1:]], cwd=str(self.root), env=env, stdin=subprocess.DEVNULL,
                                    stdout=out_f, stderr=err_f, **kw)
            while True:
                try:
                    proc.wait(timeout=0.25)
                    break
                except subprocess.TimeoutExpired:
                    if cancel is not None and cancel.is_set():
                        status = "cancelado"
                    elif time.time() - t0 > timeout:
                        status = "tempo esgotado"
                    if status != "ok":
                        self._kill_tree(proc)
                        break
            rc = proc.returncode if proc.returncode is not None else -1

            def tail(f) -> str:
                f.seek(0, os.SEEK_END)
                size = f.tell()
                f.seek(max(0, size - 20000))
                return f.read().decode("utf-8", "replace")

            return {"returncode": rc, "status": status, "stdout": tail(out_f), "stderr": tail(err_f),
                    "seconds": round(time.time() - t0, 1)}
        finally:
            out_f.close()
            err_f.close()

    @staticmethod
    def _kill_tree(proc: subprocess.Popen) -> None:
        try:
            if os.name == "nt":
                subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], stdout=subprocess.DEVNULL,
                               stderr=subprocess.DEVNULL, timeout=8, **no_window())
            else:
                import signal
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
        try:
            proc.wait(timeout=3)
        except Exception:
            pass


def browse_directory(path: str = "") -> dict:
    """Navegador de pastas para escolher o projeto (somente nomes de diretórios)."""
    if not path:
        if os.name == "nt":
            import string
            drives = [f"{d}:\\" for d in string.ascii_uppercase if Path(f"{d}:\\").exists()]
            return {"path": "", "parent": None, "dirs": [{"name": d, "path": d} for d in drives], "home": str(Path.home())}
        path = str(Path.home())
    p = Path(clean_path(path))
    if not p.is_dir():
        raise FileNotFoundError(f"Pasta não encontrada: {path}")
    dirs = []
    try:
        for e in sorted(p.iterdir(), key=lambda x: x.name.lower()):
            if e.is_dir() and not e.name.startswith("."):
                dirs.append({"name": e.name, "path": str(e)})
    except PermissionError:
        pass
    parent = str(p.parent) if p.parent != p else ("" if os.name == "nt" else None)
    return {"path": str(p), "parent": parent, "dirs": dirs[:500], "home": str(Path.home())}


# ==============================================================================
# 6. MOTOR DE AGENTES (ferramentas, aprovação, equipes e histórico de alterações)
# ==============================================================================

class ClientGone(Exception):
    """O navegador fechou a conexão de streaming."""


def _tool(desc: str, props: dict, required: list[str]) -> dict:
    return {"description": desc, "parameters": {"type": "object", "properties": props, "required": required}}


_S, _I, _B = {"type": "string"}, {"type": "integer"}, {"type": "boolean"}

TOOL_SPECS = {
    "list_files": _tool("List files and folders of the project as a tree.",
                        {"path": {**_S, "description": "Folder relative to the project root. Default '.'"},
                         "depth": {**_I, "description": "Levels to show (1-6). Default 2"}}, []),
    "read_file": _tool("Read a text file. Lines are numbered for reference only (do not include the numbers when editing).",
                       {"path": _S, "start_line": _I, "end_line": _I}, ["path"]),
    "search_files": _tool("Search a regular expression in project files (like grep). Returns file:line: text.",
                          {"pattern": _S, "path": {**_S, "description": "Folder or file. Default '.'"},
                           "glob": {**_S, "description": "Filename filter, e.g. *.py"}}, ["pattern"]),
    "write_file": _tool("Create a file or fully overwrite it. Prefer edit_file for small changes.",
                        {"path": _S, "content": _S}, ["path", "content"]),
    "edit_file": _tool("Replace an exact snippet in an existing file. old_text must match exactly once (or use replace_all).",
                       {"path": _S, "old_text": _S, "new_text": _S, "replace_all": _B}, ["path", "old_text", "new_text"]),
    "run_command": _tool("Run ONE command in the project folder (no pipes, no &&, no redirects). Example: pytest -q",
                         {"command": _S, "timeout_seconds": {**_I, "description": "5-300, default 60"}}, ["command"]),
    "finish": _tool("Call when the task is complete, with a short summary of what was done and what remains.",
                    {"summary": _S}, ["summary"]),
}
TOOL_SIGNATURES = {
    "list_files": "list_files(path?, depth?)", "read_file": "read_file(path, start_line?, end_line?)",
    "search_files": "search_files(pattern, path?, glob?)", "write_file": "write_file(path, content)",
    "edit_file": "edit_file(path, old_text, new_text, replace_all?)",
    "run_command": "run_command(command, timeout_seconds?)", "finish": "finish(summary)",
}
READ_ONLY_TOOLS = ("list_files", "read_file", "search_files")
ALL_TOOLS = READ_ONLY_TOOLS + ("write_file", "edit_file", "run_command")
APPROVAL_MODES = ("ask", "auto_edits", "auto_all")


def tool_schemas(names) -> list[dict]:
    return [{"type": "function", "function": {"name": n, **TOOL_SPECS[n]}} for n in list(names) + ["finish"]]


# ---- Perfis prontos -----------------------------------------------------------
_COMMON = ("Responda no mesmo idioma do usuário. Nunca invente o conteúdo de arquivos que você não leu. "
           "Quando concluir, chame a ferramenta finish com um resumo objetivo.")

DEV_SYSTEM = (
    "Você é um engenheiro de software sênior e autônomo trabalhando dentro de uma pasta de projeto.\n"
    "Método: 1) explore antes de mudar (list_files, search_files, read_file); 2) pense em um plano curto; "
    "3) faça mudanças pequenas e verificáveis com edit_file (use write_file só para arquivos novos ou reescritas completas); "
    "4) valide com testes ou linters via run_command, um comando por vez, sem pipes nem '&&'; "
    "5) corrija o que falhar e só então finalize.\n"
    "Leia o trecho exato antes de editar. Não apague nem sobrescreva sem necessidade. " + _COMMON)
DEBUG_SYSTEM = (
    "Você é um especialista em depuração. Reproduza o problema primeiro (rode o teste ou comando que falha), "
    "formule uma hipótese sobre a causa raiz, confirme lendo o código e aplique a menor correção possível. "
    "Rode novamente o comando que falhava para provar que foi resolvido. Explique a causa raiz no resumo final. " + _COMMON)
REVIEW_SYSTEM = (
    "Você é um revisor de código rigoroso e somente leitura. Examine o projeto ou as alterações indicadas, "
    "procurando bugs, falhas de segurança, casos de borda, problemas de desempenho e dívida técnica. "
    "Cite arquivo e linha, classifique cada achado (crítico, importante, sugestão) e proponha a correção. " + _COMMON)
EXPLORE_SYSTEM = (
    "Você é um analista de código somente leitura. Mapeie a estrutura do projeto, as tecnologias, os pontos de entrada, "
    "o fluxo principal e os riscos. Entregue um resumo claro e organizado, citando arquivos. " + _COMMON)
PLANNER_SYSTEM = (
    "Você é o arquiteto da equipe. Explore o projeto com as ferramentas de leitura e produza um plano de implementação "
    "numerado: arquivos a alterar, o que mudar em cada um, riscos e como validar. Não altere nada. " + _COMMON)
REVIEWER_SYSTEM = (
    "Você é o revisor da equipe. Verifique as alterações feitas (diferenças fornecidas) lendo os arquivos e, se possível, "
    "rodando testes. Aponte problemas concretos. Termine sua resposta final com uma linha exata: "
    "'VEREDITO: APROVADO' ou 'VEREDITO: REPROVADO' seguida dos motivos e correções necessárias. " + _COMMON)

AGENT_PRESETS = [
    {"id": "dev", "name": "Desenvolvedor", "description": "Explora, edita, testa e corrige com ferramentas completas.",
     "stages": [{"role": "engineer", "system": DEV_SYSTEM, "tools": list(ALL_TOOLS), "max_steps": 24, "temperature": 0.2, "num_ctx": 16384}]},
    {"id": "debug", "name": "Depurador", "description": "Reproduz o erro, acha a causa raiz e aplica a correção mínima.",
     "stages": [{"role": "engineer", "system": DEBUG_SYSTEM, "tools": list(ALL_TOOLS), "max_steps": 24, "temperature": 0.1, "num_ctx": 16384}]},
    {"id": "review", "name": "Revisor de código", "description": "Somente leitura. Procura bugs, riscos e melhorias.",
     "stages": [{"role": "reviewer", "system": REVIEW_SYSTEM, "tools": list(READ_ONLY_TOOLS), "max_steps": 20, "temperature": 0.2, "num_ctx": 16384}]},
    {"id": "explore", "name": "Explorador", "description": "Somente leitura. Mapeia e documenta o projeto.",
     "stages": [{"role": "planner", "system": EXPLORE_SYSTEM, "tools": list(READ_ONLY_TOOLS), "max_steps": 16, "temperature": 0.2, "num_ctx": 16384}]},
    {"id": "team", "name": "Equipe: planejar, implementar, revisar",
     "description": "Três agentes em sequência. O revisor pode devolver o trabalho para correção.",
     "stages": [
         {"role": "planner", "system": PLANNER_SYSTEM, "tools": list(READ_ONLY_TOOLS), "max_steps": 14, "temperature": 0.2, "num_ctx": 16384},
         {"role": "engineer", "system": DEV_SYSTEM, "tools": list(ALL_TOOLS), "max_steps": 28, "temperature": 0.2, "num_ctx": 16384},
         {"role": "reviewer", "system": REVIEWER_SYSTEM, "tools": list(READ_ONLY_TOOLS) + ["run_command"], "max_steps": 14, "temperature": 0.1, "num_ctx": 16384}]},
]

TEXT_PROTOCOL = (
    "\nPROTOCOLO DE FERRAMENTAS: para usar uma ferramenta, responda com UM bloco como o abaixo e pare. "
    "Você receberá o resultado na próxima mensagem.\n"
    "```tool\n{\"name\": \"read_file\", \"arguments\": {\"path\": \"src/app.py\"}}\n```\n"
    "Assinaturas: {sigs}\nSem bloco de ferramenta, sua resposta é considerada final."
)


# ---- Estado de uma execução ---------------------------------------------------
class AgentRun:
    def __init__(self, ws: Workspace, mode: str):
        self.id = uuid.uuid4().hex[:12]
        self.ws, self.mode = ws, mode
        self.cancel = threading.Event()
        self.changes: dict[str, dict] = {}
        self.pending: dict[str, dict] = {}
        self.cond = threading.Condition()
        self.auto_allow: set[str] = set()
        self.created = time.time()
        self.status = "running"
        self.steps = 0
        self.tokens = 0

    def open_approval(self, approval_id: str) -> None:
        """Registra o pedido ANTES de avisar o navegador, para que uma resposta rápida nunca se perca."""
        with self.cond:
            self.pending[approval_id] = {"decision": None}

    def wait_approval(self, approval_id: str, timeout: float = 1800) -> str:
        deadline = time.time() + timeout
        with self.cond:
            slot = self.pending[approval_id]
            while slot["decision"] is None:
                if self.cancel.is_set():
                    slot["decision"] = "cancel"
                elif time.time() > deadline:
                    slot["decision"] = "deny"
                else:
                    self.cond.wait(0.5)
            self.pending.pop(approval_id, None)
            return slot["decision"]

    def resolve(self, approval_id: str, decision: str) -> bool:
        with self.cond:
            slot = self.pending.get(approval_id)
            if slot is None or slot["decision"] is not None:
                return False
            slot["decision"] = decision if decision in ("allow", "allow_always", "deny") else "deny"
            self.cond.notify_all()
            return True


RUNS: dict[str, AgentRun] = {}
RUNS_LOCK = threading.Lock()


def get_run(run_id: str) -> AgentRun:
    with RUNS_LOCK:
        run = RUNS.get(str(run_id))
    if not run:
        raise KeyError("Execução não encontrada (reinicie o painel e ela é perdida).")
    return run


def _register(run: AgentRun) -> None:
    with RUNS_LOCK:
        RUNS[run.id] = run
        if len(RUNS) > 20:
            for rid in [r for r, x in RUNS.items() if x.status != "running"][: len(RUNS) - 20]:
                RUNS.pop(rid, None)


# ---- Utilidades ------------------------------------------------------------------
def _clamp(v, lo, hi, default):
    try:
        return max(lo, min(hi, type(default)(v)))
    except (TypeError, ValueError):
        return default


def truncate(text: str, limit: int = MAX_TOOL_OUTPUT) -> str:
    text = str(text)
    if len(text) <= limit:
        return text
    head = limit // 3
    return text[:head] + f"\n... [{len(text) - limit} caracteres omitidos] ...\n" + text[-(limit - head):]


def chunk_stats(c: dict) -> dict:
    ev, ed = int(c.get("eval_count") or 0), c.get("eval_duration") or 0
    return {"tokens": ev, "prompt_tokens": int(c.get("prompt_eval_count") or 0),
            "tps": round(ev / (ed / 1e9), 1) if ed else 0, "total_s": round((c.get("total_duration") or 0) / 1e9, 2),
            "load_s": round((c.get("load_duration") or 0) / 1e9, 2), "done_reason": c.get("done_reason", "")}


_FENCE_RE = re.compile(r"```[ \t]*(?:tool|json|tool_call|tool_code|function)?[ \t]*\n(.*?)```", re.S | re.I)


def _coerce_call(obj, valid: set[str]) -> dict | None:
    if not isinstance(obj, dict):
        return None
    fn = obj.get("function") if isinstance(obj.get("function"), dict) else {}
    name = obj.get("name") or fn.get("name") or obj.get("tool")
    args = obj.get("arguments", obj.get("parameters", obj.get("args", fn.get("arguments", {}))))
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except ValueError:
            args = {}
    if name in valid and isinstance(args, dict):
        return {"name": name, "arguments": args}
    return None


def extract_text_tool_calls(content: str, valid: set[str]) -> tuple[list[dict], str]:
    calls, cleaned = [], content
    for m in _FENCE_RE.finditer(content):
        try:
            obj = json.loads(m.group(1).strip())
        except ValueError:
            continue
        for item in obj if isinstance(obj, list) else [obj]:
            c = _coerce_call(item, valid)
            if c:
                calls.append(c)
                cleaned = cleaned.replace(m.group(0), "")
    if not calls:
        dec, tries = json.JSONDecoder(), 0
        for m in re.finditer(r"\{", content):
            tries += 1
            if tries > 25:
                break
            try:
                obj, end = dec.raw_decode(content[m.start():])
            except ValueError:
                continue
            c = _coerce_call(obj, valid)
            if c:
                calls.append(c)
                cleaned = cleaned.replace(content[m.start(): m.start() + end], "")
                break
    return calls, cleaned.strip()


def _native_calls(raw: list) -> list[dict]:
    out = []
    for tc in raw or []:
        fn = tc.get("function") or {}
        args = fn.get("arguments", {})
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except ValueError:
                args = {}
        if fn.get("name"):
            out.append({"name": fn["name"], "arguments": args if isinstance(args, dict) else {}})
    return out


def compact_messages(messages: list[dict], num_ctx: int, emit) -> None:
    marker = "[... resultado antigo omitido para economizar contexto]"

    def est() -> int:
        return sum(len(m.get("content") or "") + len(json.dumps(m.get("tool_calls") or [])) for m in messages) // 3

    limit = int(num_ctx * 0.7)
    if est() <= limit:
        return
    for m in messages[2:-6]:
        if m["role"] in ("tool", "user") and len(m.get("content") or "") > 400 and marker not in m["content"]:
            m["content"] = m["content"][:300] + "\n" + marker
            if est() <= limit:
                break
    emit({"type": "note", "level": "info", "message": "Contexto compactado: resultados antigos de ferramentas foram resumidos."})


def changes_summary(run: AgentRun, limit: int = 12000) -> str:
    parts = []
    for ch in run.changes.values():
        try:
            cur = run.ws.resolve(ch["path"]).read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        if ch["created"]:
            parts.append(f"### {ch['path']} (arquivo novo)\n" + "\n".join(cur.splitlines()[:80]))
        elif ch.get("backup") and Path(ch["backup"]).is_file():
            old = Path(ch["backup"]).read_text(encoding="utf-8", errors="replace").splitlines()
            diff = "\n".join(difflib.unified_diff(old, cur.splitlines(), "antes", ch["path"], lineterm="", n=2))
            parts.append(f"### {ch['path']}\n{diff}")
    return truncate("\n\n".join(parts) or "(nenhuma alteração de arquivo foi feita)", limit)


# ---- Ferramentas ------------------------------------------------------------------
def needs_approval(run: AgentRun, name: str, warnings: list[str]) -> bool:
    if name in READ_ONLY_TOOLS:
        return False
    if name in run.auto_allow and not warnings:
        return False
    if run.mode == "ask":
        return True
    if run.mode == "auto_edits":
        return name == "run_command" or bool(warnings)
    return bool(warnings)


def ask_approval(run: AgentRun, emit, call_id: str, name: str, args: dict, diff: str = "", warnings=()) -> str:
    aid = uuid.uuid4().hex[:8]
    run.open_approval(aid)
    try:
        emit({"type": "approval", "approval_id": aid, "call_id": call_id, "name": name,
              "args": {k: truncate(v, 600) if isinstance(v, str) else v for k, v in args.items()},
              "diff": diff, "warnings": list(warnings)})
    except ClientGone:
        with run.cond:
            run.pending.pop(aid, None)
        raise
    decision = run.wait_approval(aid)
    emit({"type": "approval_result", "approval_id": aid, "decision": decision})
    if decision == "allow_always":
        if not warnings:
            run.auto_allow.add(name)
        decision = "allow"
    return decision


def execute_tool(run: AgentRun, emit, call_id: str, name: str, args: dict) -> tuple[bool, str]:
    ws = run.ws
    s = lambda k, d="": str(args.get(k) if args.get(k) is not None else d)  # noqa: E731
    try:
        if name == "list_files":
            return True, ws.list_files(s("path", "."), _clamp(args.get("depth"), 1, 6, 2))
        if name == "read_file":
            if not s("path"):
                return False, "Erro: o parâmetro 'path' é obrigatório."
            return True, ws.read_text(s("path"), _clamp(args.get("start_line"), 1, 10 ** 9, 1), _clamp(args.get("end_line"), 0, 10 ** 9, 0))
        if name == "search_files":
            return True, ws.search(s("pattern"), s("path", "."), s("glob"))
        if name in ("write_file", "edit_file"):
            if not s("path"):
                return False, "Erro: o parâmetro 'path' é obrigatório."
            if name == "write_file":
                plan = ws.plan_write(s("path"), s("content"))
            else:
                plan = ws.plan_edit(s("path"), s("old_text"), s("new_text"), bool(args.get("replace_all")))
            if plan["old"] == plan["new"]:
                return True, "Nenhuma mudança: o conteúdo já é idêntico."
            if needs_approval(run, name, []):
                if ask_approval(run, emit, call_id, name, args, ws.make_diff(plan)) != "allow":
                    return False, "O usuário NEGOU esta alteração. Não tente a mesma alteração de novo; pergunte ou escolha outra abordagem."
            res = ws.apply_plan(plan, run.changes)
            emit({"type": "change", "path": res["path"], "created": res["created"]})
            return True, f"{'Criado' if res['created'] else 'Atualizado'}: {res['path']} ({res['bytes']} bytes)."
        if name == "run_command":
            cmd = s("command")
            chk = ws.command_check(cmd)
            if chk["blocked"]:
                return False, f"BLOQUEADO por política de segurança: {chk['blocked']}. Use outra abordagem."
            if needs_approval(run, name, chk["warnings"]):
                if ask_approval(run, emit, call_id, name, {"command": cmd}, "", chk["warnings"]) != "allow":
                    return False, "O usuário NEGOU a execução deste comando."
            res = ws.run_command(cmd, _clamp(args.get("timeout_seconds"), 5, 300, 60), run.cancel)
            body = f"código de saída: {res['returncode']} ({res['seconds']}s)"
            if res["status"] != "ok":
                body += f" [{res['status']}]"
            if res["stdout"].strip():
                body += "\n--- stdout ---\n" + res["stdout"].strip()
            if res["stderr"].strip():
                body += "\n--- stderr ---\n" + res["stderr"].strip()
            return res["returncode"] == 0 and res["status"] == "ok", truncate(body)
        return False, f"Ferramenta desconhecida: {name}"
    except ClientGone:
        raise
    except (PermissionError, FileNotFoundError, NotADirectoryError, IsADirectoryError, ValueError) as e:
        return False, f"Erro: {e}"
    except Exception as e:  # noqa: BLE001
        return False, f"Erro inesperado: {type(e).__name__}: {e}"


# ---- Etapas -------------------------------------------------------------------------
def _clean_stage(raw: dict) -> dict:
    if not isinstance(raw, dict):
        raise ValueError("Etapa inválida.")
    model = str(raw.get("model") or "").strip()
    if not model or len(model) > 200:
        raise ValueError("Escolha um modelo para cada etapa do agente.")
    tools = [t for t in (raw.get("tools") or list(ALL_TOOLS)) if t in ALL_TOOLS]
    role = re.sub(r"[^a-z_]", "", str(raw.get("role") or "engineer").lower())[:20] or "engineer"
    return {"role": role, "model": model, "system": str(raw.get("system") or "")[:8000], "tools": tools,
            "max_steps": _clamp(raw.get("max_steps"), 1, 60, 20), "temperature": _clamp(raw.get("temperature"), 0.0, 2.0, 0.2),
            "num_ctx": _clamp(raw.get("num_ctx"), 2048, 262144, 16384), "think": raw.get("think"),
            "tool_mode": raw.get("tool_mode") if raw.get("tool_mode") in ("auto", "native", "text") else "auto"}


def run_stage(run: AgentRun, emit, idx: int, stage: dict, prompt: str) -> tuple[str, str]:
    ws, model, tools = run.ws, stage["model"], stage["tools"]
    caps = model_info(model)["capabilities"]
    native = ("tools" in caps) if stage["tool_mode"] == "auto" else stage["tool_mode"] == "native"
    valid = set(tools) | {"finish"}
    system = (stage["system"].strip() or DEV_SYSTEM) + f"\n\nPasta do projeto: {ws.root}\nSistema: {platform.system()}\n" \
        "Use caminhos relativos à pasta do projeto. Ferramentas disponíveis: " + ", ".join(sorted(valid)) + "."
    if not native:
        system += TEXT_PROTOCOL.replace("{sigs}", "; ".join(TOOL_SIGNATURES[t] for t in sorted(valid)))
    messages: list[dict] = [{"role": "system", "content": system}, {"role": "user", "content": prompt}]
    options = {"temperature": stage["temperature"], "num_ctx": stage["num_ctx"]}
    think = stage["think"] if stage["think"] is not None and "thinking" in caps else None
    emit({"type": "stage_start", "stage": idx, "role": stage["role"], "model": model, "native_tools": native, "max_steps": stage["max_steps"]})
    seen: dict[str, int] = {}
    final, status = "", "limit"
    for step in range(1, stage["max_steps"] + 1):
        if run.cancel.is_set():
            return final, "cancelled"
        compact_messages(messages, stage["num_ctx"], emit)
        payload = {"model": model, "messages": messages, "stream": True, "options": options, "keep_alive": "30m"}
        if native:
            payload["tools"] = tool_schemas(tools)
        if think is not None:
            payload["think"] = think
        run.steps += 1
        emit({"type": "step", "stage": idx, "step": step, "max": stage["max_steps"]})
        content, thinking, raw_calls, stats = "", "", [], {}
        try:
            for chunk in ollama_stream("/api/chat", payload, cancel=run.cancel):
                msg = chunk.get("message") or {}
                if msg.get("thinking"):
                    thinking += msg["thinking"]
                    emit({"type": "thinking", "stage": idx, "content": msg["thinking"]})
                if msg.get("content"):
                    content += msg["content"]
                    emit({"type": "delta", "stage": idx, "content": msg["content"]})
                if msg.get("tool_calls"):
                    raw_calls.extend(msg["tool_calls"])
                if chunk.get("done"):
                    stats = chunk_stats(chunk)
        except OllamaError as e:
            if think is not None and "think" in e.message.lower():
                think = None
                emit({"type": "note", "level": "info", "message": "Este modelo não aceita o modo de raciocínio; continuando sem ele."})
                continue
            if native and re.search(r"does not support tools|tools? (are )?not supported", e.message, re.I):
                native = False
                system += TEXT_PROTOCOL.replace("{sigs}", "; ".join(TOOL_SIGNATURES[t] for t in sorted(valid)))
                messages[0]["content"] = system
                emit({"type": "note", "level": "info", "message": "Modelo sem suporte nativo a ferramentas; usando o protocolo em texto."})
                continue
            raise
        if run.cancel.is_set():
            return final, "cancelled"
        run.tokens += stats.get("tokens", 0) + stats.get("prompt_tokens", 0)
        calls = _native_calls(raw_calls)
        shown = content
        if not calls:
            calls, shown = extract_text_tool_calls(content, valid)
        emit({"type": "assistant", "stage": idx, "content": shown, "thinking": thinking, "stats": stats})
        if not calls:
            final, status = shown or content, "done"
            break
        if raw_calls:
            messages.append({"role": "assistant", "content": content, "tool_calls": [{"function": {"name": c["name"], "arguments": c["arguments"]}} for c in calls]})
        else:
            messages.append({"role": "assistant", "content": content})
        results_text, finished = [], None
        for c in calls[:6]:
            cname, cargs = c["name"], c["arguments"]
            call_id = f"{idx}.{step}.{len(results_text)}"
            sig = cname + json.dumps(cargs, sort_keys=True, ensure_ascii=False)
            seen[sig] = seen.get(sig, 0) + 1
            emit({"type": "tool_call", "stage": idx, "call_id": call_id, "name": cname,
                  "args": {k: truncate(v, 800) if isinstance(v, str) else v for k, v in cargs.items()}})
            if cname == "finish":
                finished = str(cargs.get("summary") or shown or "Concluído.")
                emit({"type": "tool_result", "stage": idx, "call_id": call_id, "name": cname, "ok": True, "output": "Tarefa marcada como concluída."})
                continue
            if cname not in tools:
                ok, out = False, f"Ferramenta '{cname}' não está disponível neste agente. Disponíveis: {', '.join(tools)}."
            elif seen[sig] > 3:
                ok, out = False, "Você repetiu esta mesma chamada várias vezes sem progresso. Mude de abordagem ou chame finish."
            else:
                ok, out = execute_tool(run, emit, call_id, cname, cargs)
            emit({"type": "tool_result", "stage": idx, "call_id": call_id, "name": cname, "ok": ok, "output": truncate(out, 6000)})
            if native and raw_calls:
                messages.append({"role": "tool", "tool_name": cname, "content": out})
            else:
                results_text.append(f"Resultado de {cname}:\n```\n{out}\n```")
            if run.cancel.is_set():
                return final, "cancelled"
        if finished is not None:
            final, status = finished, "done"
            break
        if results_text:
            messages.append({"role": "user", "content": "\n\n".join(results_text) + "\n\nContinue. Chame finish quando terminar."})
        if any(v >= 6 for v in seen.values()):
            emit({"type": "note", "level": "warn", "message": "O agente entrou em loop e foi interrompido."})
            status = "loop"
            break
    else:
        emit({"type": "note", "level": "warn", "message": f"Limite de {stage['max_steps']} passos atingido nesta etapa."})
    emit({"type": "stage_end", "stage": idx, "final": final, "status": status})
    return final, status


def prepare_run(req: dict) -> tuple[AgentRun, list[dict], str]:
    ws = Workspace(req.get("workspace"))
    task = str(req.get("task") or "").strip()
    if not task:
        raise ValueError("Descreva a tarefa do agente.")
    mode = req.get("approval") if req.get("approval") in APPROVAL_MODES else "ask"
    stages = [_clean_stage(s) for s in (req.get("stages") or [])][:4]
    if not stages:
        raise ValueError("Nenhuma etapa de agente configurada.")
    run = AgentRun(ws, mode)
    run.revise_rounds = _clamp(req.get("revise_rounds"), 0, 2, 1)
    run.context_files = [str(p) for p in (req.get("context_files") or [])][:12]
    _register(run)
    return run, stages, task


def execute_run(run: AgentRun, stages: list[dict], task: str, emit) -> None:
    t0 = time.time()
    status = "done"
    try:
        emit({"type": "run_start", "run_id": run.id, "workspace": str(run.ws.root), "approval": run.mode,
              "stages": [{"role": s["role"], "model": s["model"]} for s in stages]})
        ctx = ""
        for p in run.context_files:
            try:
                ctx += f"\n### {p}\n" + truncate(run.ws.read_text(p, numbered=False), 12000)
            except Exception:
                continue
        base = task + (f"\n\nArquivos de contexto fornecidos:{ctx}" if ctx else "")
        outputs: list[str] = []
        i, rounds, feedback = 0, 0, ""
        while i < len(stages):
            st = stages[i]
            prompt = base
            if outputs:
                prior = "\n\n".join(f"## Resultado da etapa {k + 1} ({stages[k]['role']})\n{truncate(o, 6000)}" for k, o in enumerate(outputs) if o)
                prompt += "\n\n" + prior
            if st["role"] == "reviewer":
                prompt += "\n\n## Alterações feitas até agora\n" + changes_summary(run)
            if feedback and st["role"] == "engineer":
                prompt += "\n\n## Feedback do revisor (corrija estes pontos)\n" + feedback
            final, s_status = run_stage(run, emit, i, st, prompt)
            if s_status == "cancelled":
                status = "cancelled"
                break
            outputs = outputs[:i] + [final]
            if st["role"] == "reviewer" and re.search(r"VEREDITO:\s*REPROVADO", final, re.I) and rounds < run.revise_rounds:
                eng = next((k for k in range(i - 1, -1, -1) if stages[k]["role"] == "engineer"), None)
                if eng is not None:
                    rounds += 1
                    feedback = final
                    emit({"type": "note", "level": "info", "message": f"Revisor reprovou. Devolvendo ao engenheiro (rodada {rounds})."})
                    i = eng
                    continue
            i += 1
        if status != "cancelled" and outputs:
            emit({"type": "final", "content": outputs[-1]})
    except ClientGone:
        run.cancel.set()
        status = "cancelled"
    except OllamaError as e:
        status = "error"
        _safe_emit(emit, {"type": "error", "message": e.message})
    except Exception as e:  # noqa: BLE001
        status = "error"
        log("Falha no agente:\n" + traceback.format_exc())
        _safe_emit(emit, {"type": "error", "message": f"{type(e).__name__}: {e}"})
    finally:
        run.status = status
        _safe_emit(emit, {"type": "run_end", "status": status, "steps": run.steps, "tokens": run.tokens,
                          "seconds": round(time.time() - t0, 1), "changes": list(run.changes.values())})


def _safe_emit(emit, evt: dict) -> None:
    try:
        emit(evt)
    except ClientGone:
        pass


# ==============================================================================
# 7. SERVIDOR HTTP: segurança, rotas e arquivos estáticos
# ==============================================================================

ASSETS: dict[str, str] = {}  # preenchido pelo build (assets.py)
MIME = {".html": "text/html; charset=utf-8", ".css": "text/css; charset=utf-8",
        ".js": "text/javascript; charset=utf-8", ".svg": "image/svg+xml", ".json": "application/json; charset=utf-8"}


def allowed_hosts() -> set[str]:
    return {f"127.0.0.1:{PORT}", f"localhost:{PORT}", f"[::1]:{PORT}"}


def allowed_origins() -> set[str]:
    return {f"http://{h}" for h in allowed_hosts()}


class ApiError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status, self.message = status, message


GET_ROUTES: dict = {}
POST_ROUTES: dict = {}
STREAM_ROUTES: dict = {}


def route(method: str, path: str, stream: bool = False):
    def deco(fn):
        (STREAM_ROUTES if stream else (GET_ROUTES if method == "GET" else POST_ROUTES))[path] = fn
        return fn
    return deco


def need(body: dict, key: str, label: str = "") -> str:
    v = str(body.get(key) or "").strip()
    if not v:
        raise ApiError(400, f"{label or key} é obrigatório.")
    return v


# ---- Rotas de leitura -----------------------------------------------------------
@route("GET", "/api/bootstrap")
def r_bootstrap(h, q):
    cfg = cfg_load()
    return {"app": APP_NAME, "version": APP_VERSION, "ollama": ollama_status(), "hardware": detect_hardware(),
            "models_dir": str(ollama_models_dir()), "favorites": favorites_get(),
            "default_export_dir": str(Path.home() / "OllamaExports"), "settings": cfg.get("settings", {})}


@route("GET", "/api/health")
def r_health(h, q):
    ps_code, ps = ollama_request("GET", "/api/ps", timeout=3)
    return {"ollama": ollama_status(), "loaded": ps.get("models", []) if ps_code < 400 else [],
            "hardware": detect_hardware()}


@route("GET", "/api/models")
def r_models(h, q):
    return {"models": list_models()}


@route("GET", "/api/catalog")
def r_catalog(h, q):
    return library_catalog(force=q.get("refresh", [""])[0] == "1")


@route("GET", "/api/pulls")
def r_pulls(h, q):
    return {"jobs": pull_list()}


@route("GET", "/api/system")
def r_system(h, q):
    return {"audit": system_audit(), "hardware": detect_hardware(force=True), "ollama": ollama_status(),
            "models_dir": str(ollama_models_dir()), "data_dir": str(DATA_DIR)}


@route("GET", "/api/agent/presets")
def r_presets(h, q):
    return {"presets": AGENT_PRESETS, "tools": list(ALL_TOOLS), "approval_modes": list(APPROVAL_MODES)}


# ---- Modelos --------------------------------------------------------------------
@route("POST", "/api/models/show")
def r_show(h, b):
    return model_details(need(b, "name", "Modelo"))


@route("POST", "/api/models/load")
def r_load(h, b):
    return load_model(need(b, "name", "Modelo"), str(b.get("keep_alive") or "30m"))


@route("POST", "/api/models/unload")
def r_unload(h, b):
    return unload_model(need(b, "name", "Modelo"))


@route("POST", "/api/models/favorite")
def r_favorite(h, b):
    state, favs = favorites_set(need(b, "name", "Modelo"), b.get("favorite") if "favorite" in b else None)
    return {"ok": True, "is_favorite": state, "favorites": favs}


@route("POST", "/api/models/copy")
def r_copy(h, b):
    return {"ok": True, "name": copy_model(need(b, "source"), need(b, "destination"))}


@route("POST", "/api/models/rename")
def r_rename(h, b):
    return {"ok": True, "name": rename_model(need(b, "old_name"), need(b, "new_name"))}


@route("POST", "/api/models/delete")
def r_delete(h, b):
    names = b.get("names") if isinstance(b.get("names"), list) else [need(b, "name", "Modelo")]
    errors = []
    for n in names:
        try:
            delete_model(str(n))
        except Exception as e:
            errors.append(f"{n}: {e}")
    return {"ok": not errors, "errors": errors, "deleted": len(names) - len(errors)}


@route("POST", "/api/models/create")
def r_create(h, b):
    params = b.get("parameters") if isinstance(b.get("parameters"), dict) else {}
    return {"ok": True, "name": create_model(need(b, "name", "Nome"), str(b.get("base") or ""), str(b.get("system") or ""),
                                              params, str(b.get("template") or ""), str(b.get("modelfile") or ""))}


@route("POST", "/api/models/export")
def r_export(h, b):
    names = b.get("names") if isinstance(b.get("names"), list) else [need(b, "name", "Modelo")]
    dest = need(b, "dest_dir", "Pasta de destino")
    paths, errors = [], []
    for n in names:
        try:
            paths.append(export_model_zip(str(n), dest))
        except Exception as e:
            errors.append(f"{n}: {e}")
    return {"ok": not errors, "paths": paths, "errors": errors}


@route("POST", "/api/models/import")
def r_import(h, b):
    return {"ok": True, "name": import_model(need(b, "file_path", "Arquivo"), str(b.get("custom_name") or ""))}


@route("POST", "/api/pulls/start")
def r_pull_start(h, b):
    return {"ok": True, "job": pull_start(need(b, "name", "Modelo"))}


@route("POST", "/api/pulls/control")
def r_pull_control(h, b):
    return {"ok": True, "job": pull_control(need(b, "id", "Download"), need(b, "action", "Ação"))}


# ---- Sistema e armazenamento -----------------------------------------------------
@route("POST", "/api/config/models-dir")
def r_models_dir(h, b):
    return {"ok": True, "models_dir": set_models_directory(need(b, "models_dir", "Pasta"))}


@route("POST", "/api/ollama/start")
def r_start(h, b):
    return start_ollama()


@route("POST", "/api/ollama/restart")
def r_restart(h, b):
    return restart_ollama()


@route("POST", "/api/system/sync-continue")
def r_sync_continue(h, b):
    return sync_continue_config()


@route("POST", "/api/system/pip-download")
def r_pip(h, b):
    return pip_download(str(b.get("dest_dir") or ""), str(b.get("packages") or ""))


@route("POST", "/api/settings")
def r_settings(h, b):
    cur = cfg_load().get("settings", {})
    cur.update({k: v for k, v in (b.get("settings") or {}).items() if isinstance(k, str) and len(k) < 40})
    cfg_update(settings=cur)
    return {"ok": True, "settings": cur}


@route("POST", "/api/store/get")
def r_store_get(h, b):
    return {"value": store_get(need(b, "key"))}


@route("POST", "/api/store/set")
def r_store_set(h, b):
    store_set(need(b, "key"), b.get("value"))
    return {"ok": True}


@route("POST", "/api/store/delete")
def r_store_delete(h, b):
    return {"ok": store_delete(need(b, "key"))}


@route("POST", "/api/store/list")
def r_store_list(h, b):
    return {"keys": store_list(str(b.get("prefix") or ""))}


# ---- Agente: arquivos e controle ---------------------------------------------------
@route("POST", "/api/fs/browse")
def r_browse(h, b):
    return browse_directory(str(b.get("path") or ""))


@route("POST", "/api/agent/tree")
def r_tree(h, b):
    ws = Workspace(need(b, "workspace", "Pasta do projeto"))
    return {"ok": True, "root": str(ws.root), "files": ws.tree()}


@route("POST", "/api/agent/approve")
def r_approve(h, b):
    ok = get_run(need(b, "run_id")).resolve(need(b, "approval_id"), str(b.get("decision") or "deny"))
    return {"ok": ok}


@route("POST", "/api/agent/cancel")
def r_cancel(h, b):
    get_run(need(b, "run_id")).cancel.set()
    return {"ok": True}


@route("POST", "/api/agent/revert")
def r_revert(h, b):
    run = get_run(need(b, "run_id"))
    return {"ok": True, "reverted": run.ws.revert(run.changes)}


@route("POST", "/api/agent/launch-aider")
def r_aider(h, b):
    ws = Workspace(need(b, "workspace", "Pasta do projeto"))
    aider = find_tool("aider")
    if not aider:
        raise ApiError(400, "Aider não encontrado. Instale com: pip install aider-chat")
    model = normalize_model_name(str(b.get("model") or "qwen2.5-coder:7b")) or "qwen2.5-coder:7b"
    env = {**os.environ, "OLLAMA_API_BASE": OLLAMA_HOST}
    if os.name == "nt":
        subprocess.Popen(["cmd", "/k", aider, "--model", f"ollama_chat/{model}"], cwd=str(ws.root), env=env,
                         creationflags=getattr(subprocess, "CREATE_NEW_CONSOLE", 0))
    else:
        subprocess.Popen([aider, "--model", f"ollama_chat/{model}"], cwd=str(ws.root), env=env, start_new_session=True)
    return {"ok": True, "message": f"Aider aberto em {ws.root} com {model}."}


# ---- Streaming: chat e agente ---------------------------------------------------------
CHAT_OPTION_KEYS = {"temperature", "top_p", "top_k", "min_p", "repeat_penalty", "num_ctx", "num_predict", "seed", "stop",
                    "presence_penalty", "frequency_penalty", "num_gpu", "num_thread"}


@route("POST", "/api/chat/stream", stream=True)
def r_chat_stream(h, b, emit):
    model = need(b, "model", "Modelo")
    messages = b.get("messages")
    if not isinstance(messages, list) or not messages:
        raise ApiError(400, "Envie ao menos uma mensagem.")
    clean = []
    for m in messages:
        if isinstance(m, dict) and m.get("role") in ("system", "user", "assistant", "tool"):
            item = {"role": m["role"], "content": str(m.get("content") or "")}
            if isinstance(m.get("images"), list):
                item["images"] = [str(i) for i in m["images"]][:8]
            clean.append(item)
    options = {k: v for k, v in (b.get("options") or {}).items() if k in CHAT_OPTION_KEYS and v is not None}
    payload = {"model": model, "messages": clean, "stream": True, "keep_alive": str(b.get("keep_alive") or "30m")}
    if options:
        payload["options"] = options
    if b.get("think") not in (None, ""):
        payload["think"] = b["think"]
    if b.get("format") == "json":
        payload["format"] = "json"
    cancel = threading.Event()
    emit({"type": "start", "model": model})
    for attempt in range(2):
        try:
            for chunk in ollama_stream("/api/chat", payload, cancel=cancel):
                msg = chunk.get("message") or {}
                if msg.get("thinking"):
                    emit({"type": "thinking", "content": msg["thinking"]})
                if msg.get("content"):
                    emit({"type": "delta", "content": msg["content"]})
                if chunk.get("done"):
                    emit({"type": "done", "stats": chunk_stats(chunk)})
            return
        except ClientGone:
            cancel.set()
            return
        except OllamaError as e:
            if attempt == 0 and "think" in payload and "think" in e.message.lower():
                payload.pop("think", None)
                emit({"type": "note", "message": "O modelo não suporta modo de raciocínio; enviado sem ele."})
                continue
            emit({"type": "error", "message": e.message})
            return


@route("POST", "/api/agent/run", stream=True)
def r_agent_run(h, b, emit):
    try:
        run, stages, task = prepare_run(b)
    except (ValueError, FileNotFoundError, PermissionError, NotADirectoryError) as e:
        raise ApiError(400, str(e))
    execute_run(run, stages, task, emit)


# ---- Handler -----------------------------------------------------------------------------
SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff", "X-Frame-Options": "DENY", "Referrer-Policy": "no-referrer",
    "Cross-Origin-Opener-Policy": "same-origin", "Cross-Origin-Resource-Policy": "same-origin",
    "Content-Security-Policy": ("default-src 'none'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
                                "img-src 'self' data: blob:; connect-src 'self'; font-src 'self'; "
                                "base-uri 'none'; form-action 'none'; frame-ancestors 'none'"),
}


class ReusableServer(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True


class Handler(http.server.BaseHTTPRequestHandler):
    server_version = "OllamaStudio"
    sys_version = ""
    timeout = 120

    def log_message(self, fmt, *args):  # silencioso; erros são registrados à parte
        pass

    # -- respostas
    def _headers(self, code: int, ctype: str, length: int | None = None, extra: dict | None = None):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", "no-store")
        for k, v in SECURITY_HEADERS.items():
            self.send_header(k, v)
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        if length is not None:
            self.send_header("Content-Length", str(length))
        self.end_headers()

    def _send_bytes(self, code: int, ctype: str, raw: bytes) -> None:
        self._headers(code, ctype, len(raw))
        self.wfile.write(raw)

    def _json(self, code: int, payload) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self._headers(code, "application/json; charset=utf-8", len(raw))
        self.wfile.write(raw)

    def _error(self, code: int, message: str) -> None:
        try:
            self._json(code, {"error": message})
        except OSError:
            pass

    # -- verificações de segurança
    def _check_host(self) -> bool:
        return (self.headers.get("Host") or "").lower() in allowed_hosts()

    def _check_api(self) -> str | None:
        """Retorna uma mensagem de erro se a requisição /api/* não for confiável."""
        origin = self.headers.get("Origin")
        if origin and origin not in allowed_origins():
            return "Origem não permitida."
        site = self.headers.get("Sec-Fetch-Site")
        if site and site not in ("same-origin", "none"):
            return "Requisição entre sites bloqueada."
        token = self.headers.get("X-Studio-Token") or ""
        if not hmac.compare_digest(token.encode(), SESSION_TOKEN.encode()):
            return "Token de sessão ausente ou inválido. Recarregue a página."
        return None

    def _read_body(self) -> dict:
        ctype = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
        if ctype != "application/json":
            raise ApiError(415, "Use Content-Type: application/json.")
        try:
            length = int(self.headers.get("Content-Length") or "0")
        except ValueError:
            raise ApiError(400, "Content-Length inválido.")
        if length > MAX_BODY_BYTES:
            raise ApiError(413, "Requisição grande demais.")
        if length <= 0:
            return {}
        try:
            obj = json.loads(self.rfile.read(length).decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            raise ApiError(400, "JSON inválido.")
        if not isinstance(obj, dict):
            raise ApiError(400, "O corpo deve ser um objeto JSON.")
        return obj

    # -- despacho
    def do_GET(self):
        self._dispatch("GET")

    def do_POST(self):
        self._dispatch("POST")

    def do_OPTIONS(self):  # sem CORS: nenhuma origem externa é autorizada
        self._error(403, "CORS não permitido.")

    def _dispatch(self, method: str) -> None:
        try:
            if not self._check_host():
                return self._error(403, "Host não permitido.")
            url = urllib.parse.urlparse(self.path)
            path, query = url.path, urllib.parse.parse_qs(url.query)
            if method == "GET" and not path.startswith("/api/"):
                return self._static(path)
            if not path.startswith("/api/"):
                return self._error(404, "Rota não encontrada.")
            problem = self._check_api()
            if problem:
                return self._error(403, problem)
            if method == "GET":
                fn = GET_ROUTES.get(path)
                if not fn:
                    return self._error(404, "Rota não encontrada.")
                return self._json(200, fn(self, query))
            body = self._read_body()
            if path in STREAM_ROUTES:
                return self._stream(STREAM_ROUTES[path], body)
            fn = POST_ROUTES.get(path)
            if not fn:
                return self._error(404, "Rota não encontrada.")
            return self._json(200, fn(self, body))
        except ApiError as e:
            self._error(e.status, e.message)
        except OllamaError as e:
            self._error(e.status if 400 <= e.status < 600 else 502, e.message)
        except (ValueError, KeyError) as e:
            self._error(400, str(e.args[0]) if e.args else "Requisição inválida.")
        except (FileNotFoundError, NotADirectoryError) as e:
            self._error(404, str(e))
        except PermissionError as e:
            self._error(403, str(e))
        except RuntimeError as e:
            self._error(500, str(e))
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            pass
        except Exception as e:  # noqa: BLE001
            log("Erro interno:\n" + traceback.format_exc())
            self._error(500, f"Erro interno: {type(e).__name__}")

    def _stream(self, fn, body: dict) -> None:
        started = {"v": False}

        def emit(evt: dict) -> None:
            try:
                if not started["v"]:
                    self._headers(200, "application/x-ndjson; charset=utf-8", None, {"X-Accel-Buffering": "no", "Connection": "close"})
                    started["v"] = True
                self.wfile.write((json.dumps(evt, ensure_ascii=False) + "\n").encode("utf-8"))
                self.wfile.flush()
            except OSError:
                raise ClientGone()

        try:
            fn(self, body, emit)
        except ClientGone:
            pass
        except ApiError as e:
            if started["v"]:
                _safe_emit(emit, {"type": "error", "message": e.message})
            else:
                self._error(e.status, e.message)
        except OllamaError as e:
            if started["v"]:
                _safe_emit(emit, {"type": "error", "message": e.message})
            else:
                self._error(e.status if 400 <= e.status < 600 else 502, e.message)
        self.close_connection = True

    def _static(self, path: str) -> None:
        if path in ("/", "/index.html"):
            html = ASSETS["index.html"].replace("__STUDIO_TOKEN__", SESSION_TOKEN).replace("__APP_VERSION__", APP_VERSION)
            return self._send_bytes(200, MIME[".html"], html.encode("utf-8"))
        key = path.lstrip("/").removeprefix("assets/") if path.startswith("/assets/") else None
        if key and key in ASSETS:
            ctype = MIME.get(os.path.splitext(key)[1], "application/octet-stream")
            return self._send_bytes(200, ctype, ASSETS[key].encode("utf-8"))
        if path == "/favicon.ico":
            return self._headers(204, "image/x-icon", 0)
        self._error(404, "Arquivo não encontrado.")


def _autostart_ollama() -> None:
    if ollama_status()["online"]:
        return
    log("O Ollama não está em execução. Iniciando automaticamente...")
    log(start_ollama()["message"])


# ==============================================================================
# 8. INTERFACE WEB EMBUTIDA (HTML, CSS e JavaScript)
# ==============================================================================
ASSETS['css/style.css'] = r'''/* Ollama Studio: tokens, base e componentes */
:root {
  --font: "Segoe UI Variable Text", "Segoe UI", system-ui, -apple-system, "Helvetica Neue", Arial, sans-serif;
  --mono: ui-monospace, "Cascadia Code", "SF Mono", Consolas, "Liberation Mono", monospace;
  --bg: #f3f4f6; --panel: #ffffff; --panel-2: #f7f8fa; --hover: #eef0f4;
  --line: #e2e5ea; --line-strong: #cdd2db;
  --text: #1c2027; --text-2: #4a5260; --muted: #7b8493;
  --accent: #3550d8; --accent-ink: #ffffff; --accent-soft: #e9edfd; --accent-text: #2a40b0;
  --ok: #1d8658; --ok-soft: #e2f4ea; --warn: #a96a0b; --warn-soft: #fbf0d9; --danger: #c23a3a; --danger-soft: #fbe6e6;
  --add: #e3f5e8; --del: #fbe7e7;
  --shadow: 0 12px 40px rgba(20, 28, 45, .18);
  --r: 6px; --r-lg: 12px;
}
[data-theme="dark"] {
  --bg: #14171c; --panel: #1a1e25; --panel-2: #20252d; --hover: #272d37;
  --line: #2a303a; --line-strong: #3b4350;
  --text: #e6e9ef; --text-2: #b6bdc9; --muted: #868f9e;
  --accent: #8ea4ff; --accent-ink: #0f1530; --accent-soft: #232a47; --accent-text: #b2c0ff;
  --ok: #4cc58b; --ok-soft: #173326; --warn: #e0a64a; --warn-soft: #36291a; --danger: #ef7b7b; --danger-soft: #3a2024;
  --add: #16301f; --del: #3a1f23;
  --shadow: 0 12px 40px rgba(0, 0, 0, .5);
}
* { box-sizing: border-box; }
html, body { height: 100%; margin: 0; }
body { background: var(--bg); color: var(--text); font: 14px/1.5 var(--font); -webkit-font-smoothing: antialiased; }
button, input, select, textarea { font: inherit; color: inherit; }
[hidden] { display: none !important; }
:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
::selection { background: var(--accent-soft); }
.muted { color: var(--muted); } .small { font-size: 12.5px; } .num { font-variant-numeric: tabular-nums; }
.grow { flex: 1; min-width: 0; } .row { display: flex; align-items: center; gap: 8px; } .col { display: flex; flex-direction: column; gap: 8px; }
.wrap { flex-wrap: wrap; } .end { margin-left: auto; } .ellipsis { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
::-webkit-scrollbar { width: 10px; height: 10px; } ::-webkit-scrollbar-thumb { background: var(--line-strong); border-radius: 8px; border: 2px solid transparent; background-clip: content-box; }

/* Estrutura */
.app { display: grid; grid-template-columns: 216px minmax(0, 1fr); height: 100vh; }
.sidebar { display: flex; flex-direction: column; background: var(--panel); border-right: 1px solid var(--line); padding: 14px 10px; gap: 4px; min-height: 0; }
.brand { display: flex; align-items: center; gap: 10px; padding: 4px 8px 14px; font-weight: 600; font-size: 15px; letter-spacing: -.01em; }
.brand svg { width: 26px; height: 26px; flex: none; }
.nav-item { display: flex; align-items: center; gap: 10px; padding: 8px 10px; border-radius: var(--r); color: var(--text-2); text-decoration: none; border: 0; background: none; width: 100%; text-align: left; cursor: pointer; position: relative; }
.nav-item:hover { background: var(--hover); color: var(--text); }
.nav-item.active { color: var(--text); font-weight: 600; background: var(--hover); }
.nav-item.active::before { content: ""; position: absolute; left: -10px; top: 7px; bottom: 7px; width: 3px; border-radius: 0 3px 3px 0; background: var(--accent); }
.nav-item svg { flex: none; }
.nav-badge { margin-left: auto; font-size: 11.5px; color: var(--muted); }
.side-foot { margin-top: auto; display: flex; flex-direction: column; gap: 10px; padding: 10px 8px 2px; border-top: 1px solid var(--line); }
.status { display: flex; align-items: center; gap: 8px; font-size: 12.5px; color: var(--text-2); }
.dot { width: 8px; height: 8px; border-radius: 50%; background: var(--muted); flex: none; }
.dot.ok { background: var(--ok); } .dot.bad { background: var(--danger); } .dot.warn { background: var(--warn); }
.gauge { display: flex; flex-direction: column; gap: 5px; font-size: 12px; color: var(--muted); }
.gauge-bar { height: 5px; border-radius: 3px; background: var(--hover); overflow: hidden; display: flex; }
.gauge-bar i { display: block; height: 100%; background: var(--accent); min-width: 2px; }
.gauge-bar i + i { background: color-mix(in srgb, var(--accent) 55%, var(--panel)); }
.main { min-width: 0; min-height: 0; display: flex; flex-direction: column; }
.views { position: relative; flex: 1; min-height: 0; }
.banner { flex: none; padding: 8px 24px; background: var(--danger-soft); color: var(--danger); font-size: 13px; display: flex; align-items: center; gap: 10px; }
.view { position: absolute; inset: 0; display: flex; flex-direction: column; min-height: 0; }
.view-head { display: flex; align-items: center; gap: 12px; padding: 16px 24px 12px; flex: none; flex-wrap: wrap; }
.view-head h1 { margin: 0; font-size: 17px; font-weight: 600; letter-spacing: -.01em; }
.view-body { flex: 1; min-height: 0; overflow: auto; padding: 0 24px 24px; }
.section { margin-bottom: 26px; }
.section > h2 { margin: 0 0 4px; font-size: 14px; font-weight: 600; }
.section > p { margin: 0 0 12px; color: var(--muted); font-size: 13px; }
.panel { background: var(--panel); border: 1px solid var(--line); border-radius: var(--r-lg); }
.divide > * + * { border-top: 1px solid var(--line); }

/* Controles */
.btn { display: inline-flex; align-items: center; justify-content: center; gap: 6px; height: 32px; padding: 0 12px; border-radius: var(--r); border: 1px solid var(--line-strong); background: var(--panel); color: var(--text); cursor: pointer; white-space: nowrap; }
.btn:hover:not(:disabled) { background: var(--hover); }
.btn:disabled { opacity: .5; cursor: not-allowed; }
.btn.primary { background: var(--accent); border-color: var(--accent); color: var(--accent-ink); font-weight: 600; }
.btn.primary:hover:not(:disabled) { filter: brightness(1.08); background: var(--accent); }
.btn.danger { color: var(--danger); border-color: color-mix(in srgb, var(--danger) 45%, var(--line)); }
.btn.danger.solid { background: var(--danger); border-color: var(--danger); color: #fff; }
.btn.ghost { border-color: transparent; background: transparent; }
.btn.ghost:hover:not(:disabled) { background: var(--hover); }
.btn.sm { height: 26px; padding: 0 9px; font-size: 12.5px; }
.icon-btn { display: inline-grid; place-items: center; width: 30px; height: 30px; border-radius: var(--r); border: 0; background: transparent; color: var(--text-2); cursor: pointer; flex: none; }
.icon-btn:hover:not(:disabled) { background: var(--hover); color: var(--text); }
.icon-btn.sm { width: 24px; height: 24px; } .icon-btn.on { color: var(--accent); background: var(--accent-soft); }
.input, select.input, textarea.input { width: 100%; height: 32px; padding: 0 10px; background: var(--panel); border: 1px solid var(--line-strong); border-radius: var(--r); color: var(--text); }
textarea.input { height: auto; padding: 8px 10px; resize: vertical; line-height: 1.5; }
.input::placeholder { color: var(--muted); }
select.input { appearance: none; padding-right: 28px; background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='12' height='12' viewBox='0 0 24 24' fill='none' stroke='%23868f9e' stroke-width='2.5' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M6 9l6 6 6-6'/%3E%3C/svg%3E"); background-repeat: no-repeat; background-position: right 9px center; }
.input.mono, textarea.mono { font-family: var(--mono); font-size: 12.5px; }
.field { display: flex; flex-direction: column; gap: 4px; margin-bottom: 12px; }
.field > label, .field > .lab { font-size: 12.5px; color: var(--text-2); font-weight: 500; display: flex; justify-content: space-between; gap: 8px; }
.field .hint { font-size: 12px; color: var(--muted); }
input[type=range] { width: 100%; accent-color: var(--accent); }
input[type=checkbox], input[type=radio] { accent-color: var(--accent); }
.switch { display: flex; align-items: center; gap: 8px; cursor: pointer; font-size: 13px; }
.seg { display: inline-flex; border: 1px solid var(--line-strong); border-radius: var(--r); overflow: hidden; background: var(--panel); }
.seg { display: flex; } .seg button { flex: 1; border: 0; background: none; padding: 5px 8px; cursor: pointer; font-size: 13px; color: var(--text-2); }
.seg button + button { border-left: 1px solid var(--line); }
.seg button.on { background: var(--accent-soft); color: var(--accent-text); font-weight: 600; }
.seg.danger button.on { background: var(--danger-soft); color: var(--danger); }
.chip { display: inline-flex; align-items: center; gap: 4px; height: 20px; padding: 0 8px; border-radius: 999px; font-size: 11.5px; background: var(--hover); color: var(--text-2); white-space: nowrap; }
.chip.ok { background: var(--ok-soft); color: var(--ok); } .chip.warn { background: var(--warn-soft); color: var(--warn); }
.chip.bad { background: var(--danger-soft); color: var(--danger); } .chip.accent { background: var(--accent-soft); color: var(--accent-text); }
button.chip { border: 0; cursor: pointer; } button.chip.on { background: var(--accent); color: var(--accent-ink); }
.bar { height: 6px; border-radius: 3px; background: var(--hover); overflow: hidden; } .bar > i { display: block; height: 100%; background: var(--accent); transition: width .3s; }
.empty { padding: 48px 24px; text-align: center; color: var(--muted); }
.empty strong { display: block; color: var(--text); font-size: 15px; margin-bottom: 4px; }
.kbd { font: 11.5px var(--mono); padding: 1px 5px; border: 1px solid var(--line-strong); border-radius: 4px; background: var(--panel-2); }

/* Tabelas e listas */
.table { width: 100%; border-collapse: collapse; }
.table th { text-align: left; font-weight: 500; font-size: 12.5px; color: var(--muted); padding: 8px 10px; border-bottom: 1px solid var(--line); white-space: nowrap; }
.table td { padding: 9px 10px; border-bottom: 1px solid var(--line); vertical-align: middle; }
.table tr:hover td { background: var(--panel-2); }
.table td.actions { text-align: right; white-space: nowrap; }
.list-row { display: flex; align-items: center; gap: 12px; padding: 10px 14px; }
.kv { display: grid; grid-template-columns: 150px 1fr; gap: 6px 14px; font-size: 13px; }
.kv dt { color: var(--muted); } .kv dd { margin: 0; word-break: break-word; }

/* Diálogos, menus e avisos */
.overlay { position: fixed; inset: 0; background: rgba(10, 14, 22, .45); display: grid; place-items: center; z-index: 50; padding: 20px; }
.dialog { width: min(560px, 100%); max-height: calc(100vh - 40px); display: flex; flex-direction: column; background: var(--panel); border: 1px solid var(--line); border-radius: var(--r-lg); box-shadow: var(--shadow); }
.dialog.wide { width: min(820px, 100%); }
.dialog-head { display: flex; align-items: center; padding: 16px 20px 8px; gap: 8px; } .dialog-head h3 { margin: 0; font-size: 16px; font-weight: 600; flex: 1; }
.dialog-body { padding: 8px 20px 12px; overflow: auto; } .dialog-foot { padding: 12px 20px 16px; display: flex; justify-content: flex-end; gap: 8px; }
.menu { position: fixed; z-index: 60; min-width: 190px; background: var(--panel); border: 1px solid var(--line); border-radius: 10px; box-shadow: var(--shadow); padding: 4px; }
.menu button { display: flex; align-items: center; gap: 10px; width: 100%; padding: 7px 10px; border: 0; background: none; border-radius: 6px; cursor: pointer; text-align: left; }
.menu button:hover { background: var(--hover); } .menu button.danger { color: var(--danger); } .menu hr { border: 0; border-top: 1px solid var(--line); margin: 4px 0; }
.toasts { position: fixed; right: 18px; bottom: 18px; z-index: 80; display: flex; flex-direction: column; gap: 8px; align-items: flex-end; }
.toast { background: var(--text); color: var(--bg); padding: 9px 14px; border-radius: 8px; font-size: 13px; max-width: 420px; box-shadow: var(--shadow); }
.toast.error { background: var(--danger); color: #fff; }
.notice { display: flex; gap: 10px; padding: 10px 14px; border-radius: var(--r); background: var(--warn-soft); color: var(--warn); font-size: 13px; }
.notice.bad { background: var(--danger-soft); color: var(--danger); } .notice.info { background: var(--accent-soft); color: var(--accent-text); }

/* Markdown */
.md { overflow-wrap: anywhere; line-height: 1.62; }
.md > :first-child { margin-top: 0; } .md > :last-child { margin-bottom: 0; }
.md p, .md ul, .md ol, .md blockquote, .md table, .md .code { margin: 0 0 .8em; }
.md h1, .md h2, .md h3, .md h4 { margin: 1.1em 0 .4em; line-height: 1.3; letter-spacing: -.01em; } .md h1 { font-size: 1.35em; } .md h2 { font-size: 1.2em; } .md h3 { font-size: 1.07em; } .md h4, .md h5, .md h6 { font-size: 1em; }
.md ul, .md ol { padding-left: 1.4em; } .md li + li { margin-top: .2em; }
.md blockquote { padding: 2px 14px; border-left: 3px solid var(--line-strong); color: var(--text-2); }
.md a { color: var(--accent-text); } .md hr { border: 0; border-top: 1px solid var(--line); margin: 1em 0; }
.md code { font: .88em var(--mono); background: var(--hover); padding: .12em .38em; border-radius: 4px; }
.md .code { border: 1px solid var(--line); border-radius: 8px; overflow: hidden; background: var(--panel-2); }
.md .code-head { display: flex; align-items: center; justify-content: space-between; padding: 3px 6px 3px 12px; font-size: 12px; color: var(--muted); border-bottom: 1px solid var(--line); }
.md .code pre { margin: 0; padding: 10px 14px; overflow: auto; font: 12.8px/1.55 var(--mono); }
.md .code pre code { background: none; padding: 0; font: inherit; }
.md table { border-collapse: collapse; display: block; overflow: auto; } .md th, .md td { border: 1px solid var(--line); padding: 5px 10px; } .md th { background: var(--panel-2); text-align: left; }
.cursor > :last-child::after, .cursor:empty::after { content: ""; display: inline-block; width: 7px; height: 14px; margin-left: 2px; vertical-align: -2px; background: var(--accent); animation: blink 1s steps(2) infinite; }
@keyframes blink { 50% { opacity: 0; } }

/* Conversa */
.chat { display: grid; grid-template-columns: 252px minmax(0, 1fr) 0; height: 100%; min-height: 0; }
.chat.params-open { grid-template-columns: 252px minmax(0, 1fr) 310px; }
.chat-list { border-right: 1px solid var(--line); display: flex; flex-direction: column; min-height: 0; background: var(--panel); }
.chat-list-head { padding: 14px 12px 8px; display: flex; flex-direction: column; gap: 8px; }
.chat-items { overflow: auto; padding: 4px 8px 12px; flex: 1; }
.chat-item { display: flex; align-items: center; gap: 6px; padding: 7px 8px; border-radius: var(--r); cursor: pointer; }
.chat-item:hover { background: var(--hover); } .chat-item.active { background: var(--accent-soft); }
.chat-item .t { font-size: 13.5px; } .chat-item .s { font-size: 11.5px; color: var(--muted); }
.chat-item .icon-btn { opacity: 0; } .chat-item:hover .icon-btn { opacity: 1; }
.chat-main { display: flex; flex-direction: column; min-width: 0; min-height: 0; }
.chat-top { display: flex; align-items: center; gap: 8px; padding: 12px 20px; border-bottom: 1px solid var(--line); background: var(--panel); }
.chat-top select { max-width: 360px; }
.messages { flex: 1; overflow: auto; padding: 20px 0 8px; scroll-behavior: auto; }
.msg { max-width: 820px; margin: 0 auto; padding: 8px 24px; }
.msg.user { display: flex; justify-content: flex-end; }
.msg.user .bubble { background: var(--accent-soft); border-radius: 14px 14px 4px 14px; padding: 9px 14px; max-width: 86%; white-space: pre-wrap; overflow-wrap: anywhere; }
.msg.user .imgs { display: flex; gap: 6px; flex-wrap: wrap; margin-bottom: 6px; } .msg.user img, .thumbs img { max-height: 120px; border-radius: 8px; display: block; }
.msg-meta { display: flex; align-items: center; gap: 8px; font-size: 12px; color: var(--muted); margin-bottom: 4px; min-height: 22px; }
.msg-actions { display: flex; gap: 2px; opacity: 0; transition: opacity .15s; margin-top: 2px; } .msg:hover .msg-actions, .msg:focus-within .msg-actions { opacity: 1; }
.thinking { margin: 0 0 8px; font-size: 13px; color: var(--text-2); border-left: 2px solid var(--line-strong); padding: 2px 0 2px 12px; }
.thinking summary { cursor: pointer; color: var(--muted); } .thinking .md { margin-top: 6px; }
.err-box { margin-top: 6px; padding: 8px 12px; border-radius: var(--r); background: var(--danger-soft); color: var(--danger); font-size: 13px; }
.composer-wrap { padding: 8px 24px 16px; max-width: 868px; width: 100%; margin: 0 auto; }
.composer { border: 1px solid var(--line-strong); border-radius: 14px; background: var(--panel); padding: 8px 10px 6px; }
.composer:focus-within { border-color: var(--accent); box-shadow: 0 0 0 3px var(--accent-soft); }
.composer textarea { width: 100%; border: 0; outline: 0; resize: none; background: none; max-height: 220px; line-height: 1.5; padding: 4px 4px; }
.composer-bar { display: flex; align-items: center; gap: 4px; }
.thumbs { display: flex; gap: 8px; flex-wrap: wrap; padding: 2px 2px 6px; } .thumbs .th { position: relative; } .thumbs .th button { position: absolute; top: 2px; right: 2px; }
.ctx-note { font-size: 12px; color: var(--muted); padding: 4px 6px 0; text-align: center; }
.params { border-left: 1px solid var(--line); background: var(--panel); overflow: auto; padding: 16px; min-width: 0; }
.params h3 { margin: 0 0 12px; font-size: 14px; }
.welcome { max-width: 560px; margin: 12vh auto 0; text-align: center; padding: 0 24px; } .welcome h2 { font-size: 22px; margin: 0 0 6px; letter-spacing: -.02em; }
.suggest { display: flex; flex-wrap: wrap; gap: 8px; justify-content: center; margin-top: 18px; }

/* Comparar */
.compare-grid { display: grid; gap: 14px; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); align-items: start; }
.pane { display: flex; flex-direction: column; min-height: 260px; } .pane-head { display: flex; align-items: center; gap: 8px; padding: 10px 14px; border-bottom: 1px solid var(--line); } .pane-body { padding: 12px 14px; flex: 1; overflow: auto; max-height: 56vh; } .pane-foot { padding: 8px 14px; border-top: 1px solid var(--line); font-size: 12.5px; color: var(--muted); min-height: 36px; }

/* Modelos e biblioteca */
.toolbar { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; margin-bottom: 14px; }
.toolbar .input { width: 240px; }
.name-cell { display: flex; align-items: center; gap: 8px; min-width: 0; } .name-cell b { font-weight: 600; }
.star { color: var(--muted); } .star.on { color: #d79a1f; } .star.on svg { fill: currentColor; }
.lib-row { padding: 14px 16px; } .lib-row h4 { margin: 0; font-size: 14.5px; } .lib-tags { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 8px; }
.tag-btn { display: inline-flex; align-items: center; gap: 6px; height: 26px; padding: 0 10px; border-radius: 6px; border: 1px solid var(--line-strong); background: var(--panel); cursor: pointer; font-size: 12.5px; }
.tag-btn:hover { background: var(--hover); } .tag-btn.fit-ok { border-color: color-mix(in srgb, var(--ok) 55%, var(--line)); } .tag-btn.fit-no { opacity: .55; } .tag-btn.have { background: var(--ok-soft); color: var(--ok); border-color: transparent; cursor: default; }
.dl-row { padding: 10px 14px; display: grid; grid-template-columns: minmax(0, 1fr) auto; gap: 4px 10px; align-items: center; }
.sel-bar { display: flex; align-items: center; gap: 10px; padding: 8px 14px; background: var(--accent-soft); border-radius: var(--r); margin-bottom: 12px; color: var(--accent-text); }
.hw-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 12px; } .hw { padding: 14px 16px; } .hw .v { font-size: 18px; font-weight: 600; letter-spacing: -.01em; } .hw .l { font-size: 12.5px; color: var(--muted); }

/* Agentes */
.agents { display: grid; grid-template-columns: 372px minmax(0, 1fr); height: 100%; min-height: 0; }
.agent-config { border-right: 1px solid var(--line); background: var(--panel); overflow: auto; padding: 16px; display: flex; flex-direction: column; gap: 4px; }
.agent-config h3 { margin: 14px 0 8px; font-size: 13px; font-weight: 600; } .agent-config h3:first-child { margin-top: 0; }
.tree { max-height: 190px; overflow: auto; border: 1px solid var(--line); border-radius: var(--r); padding: 4px; font-size: 12.5px; }
.tree label { display: flex; align-items: center; gap: 6px; padding: 1px 4px; border-radius: 4px; cursor: pointer; } .tree label:hover { background: var(--hover); }
.stage-row { display: grid; grid-template-columns: 84px minmax(0, 1fr) auto; gap: 6px; align-items: center; margin-bottom: 6px; font-size: 12.5px; }
.agent-run { display: flex; flex-direction: column; min-width: 0; min-height: 0; }
.run-head { display: flex; align-items: center; gap: 10px; padding: 12px 24px; border-bottom: 1px solid var(--line); background: var(--panel); flex-wrap: wrap; }
.timeline { flex: 1; overflow: auto; padding: 20px 24px 40px; }
.tl { max-width: 860px; margin: 0 auto; position: relative; padding-left: 26px; }
.tl::before { content: ""; position: absolute; left: 7px; top: 4px; bottom: 4px; width: 1px; background: var(--line-strong); }
.tl-item { position: relative; margin-bottom: 14px; }
.tl-item::before { content: ""; position: absolute; left: -23px; top: 7px; width: 9px; height: 9px; border-radius: 50%; background: var(--panel); border: 2px solid var(--line-strong); }
.tl-item.tool::before { border-color: var(--accent); } .tl-item.ok::before { border-color: var(--ok); background: var(--ok); } .tl-item.bad::before { border-color: var(--danger); background: var(--danger); } .tl-item.wait::before { border-color: var(--warn); background: var(--warn); }
.tl-stage { font-weight: 600; margin: 22px 0 10px; } .tl-stage:first-child { margin-top: 0; }
.tool-card { border: 1px solid var(--line); border-radius: 10px; background: var(--panel); overflow: hidden; }
.tool-head { display: flex; align-items: center; gap: 8px; padding: 8px 12px; cursor: pointer; font-size: 13px; }
.tool-head .nm { font-weight: 600; } .tool-head .arg { font: 12.5px var(--mono); color: var(--text-2); }
.tool-out { margin: 0; padding: 10px 12px; border-top: 1px solid var(--line); background: var(--panel-2); font: 12.3px/1.5 var(--mono); max-height: 280px; overflow: auto; white-space: pre-wrap; overflow-wrap: anywhere; }
.approval { border-top: 1px solid var(--warn); background: var(--warn-soft); padding: 10px 12px; }
.approval .btns { display: flex; gap: 8px; margin-top: 10px; flex-wrap: wrap; }
.diff { margin: 8px 0 0; background: var(--panel); border: 1px solid var(--line); border-radius: 6px; font: 12.3px/1.5 var(--mono); max-height: 320px; overflow: auto; }
.diff div { padding: 0 10px; white-space: pre; } .diff .a { background: var(--add); } .diff .d { background: var(--del); } .diff .h { color: var(--muted); }
.final-box { border: 1px solid color-mix(in srgb, var(--ok) 50%, var(--line)); border-radius: 10px; padding: 14px 16px; background: var(--panel); }
.final-box > .t { font-weight: 600; color: var(--ok); margin-bottom: 6px; }
.note { font-size: 12.5px; color: var(--muted); } .note.warn { color: var(--warn); }

@media (max-width: 1080px) {
  .app { grid-template-columns: 58px minmax(0, 1fr); }
  .brand span, .nav-item span, .nav-badge, .status span, .gauge .gl { display: none; }
  .nav-item { justify-content: center; padding: 10px 0; } .brand { justify-content: center; padding-left: 0; padding-right: 0; }
  .chat, .chat.params-open { grid-template-columns: 0 minmax(0, 1fr) 0; } .chat.list-open { grid-template-columns: 252px minmax(0, 1fr) 0; }
  .chat-list { overflow: hidden; border: 0; } .chat.list-open .chat-list { border-right: 1px solid var(--line); }
  .chat.params-open .params { position: absolute; right: 0; top: 0; bottom: 0; width: 310px; z-index: 5; box-shadow: var(--shadow); }
  .agents { grid-template-columns: 1fr; overflow: auto; } .agent-config { border-right: 0; border-bottom: 1px solid var(--line); overflow: visible; }
}
@media (prefers-reduced-motion: reduce) { * { animation: none !important; transition: none !important; scroll-behavior: auto !important; } }
.narrow-only { display: none; }
@media (max-width: 1080px) { .narrow-only { display: inline-grid; } }
'''

ASSETS['favicon.svg'] = r'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32"><rect width="32" height="32" rx="8" fill="#3550d8"/><path d="M9 21V11l7 5 7-5v10" fill="none" stroke="#fff" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"/></svg>
'''

ASSETS['index.html'] = r'''<!doctype html>
<html lang="pt-BR">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light dark">
<meta name="studio-token" content="__STUDIO_TOKEN__">
<title>Ollama Studio</title>
<link rel="icon" type="image/svg+xml" href="/assets/favicon.svg">
<link rel="stylesheet" href="/assets/css/style.css">
<script src="/assets/js/theme.js"></script>
</head>
<body>
<div id="app" class="app"></div>
<div id="toasts" class="toasts" role="status" aria-live="polite"></div>
<noscript>O Ollama Studio precisa de JavaScript.</noscript>
<script type="module" src="/assets/js/main.js"></script>
</body>
</html>
'''

ASSETS['js/api.js'] = r'''// Cliente da API local: token de sessão em todas as chamadas, NDJSON para streams.
const token = document.querySelector('meta[name="studio-token"]')?.content || "";

export class ApiError extends Error {
  constructor(message, status) { super(message); this.status = status; }
}

async function request(method, path, body, signal) {
  const headers = { "X-Studio-Token": token };
  if (body !== undefined) headers["Content-Type"] = "application/json";
  let res;
  try {
    res = await fetch(path, { method, headers, body: body === undefined ? undefined : JSON.stringify(body), signal });
  } catch (e) {
    if (e.name === "AbortError") throw e;
    throw new ApiError("Sem conexão com o servidor do painel. Ele ainda está em execução?", 0);
  }
  const text = await res.text();
  let data = null;
  try { data = text ? JSON.parse(text) : null; } catch { data = { error: text.slice(0, 300) }; }
  if (!res.ok) throw new ApiError((data && data.error) || `Erro ${res.status}`, res.status);
  return data;
}

export const get = (path, signal) => request("GET", path, undefined, signal);
export const post = (path, body = {}, signal) => request("POST", path, body, signal);

/** Lê uma resposta NDJSON e chama onEvent para cada objeto. */
export async function stream(path, body, onEvent, signal) {
  let res;
  try {
    res = await fetch(path, { method: "POST", headers: { "X-Studio-Token": token, "Content-Type": "application/json" }, body: JSON.stringify(body), signal });
  } catch (e) {
    if (e.name === "AbortError") throw e;
    throw new ApiError("Sem conexão com o servidor do painel.", 0);
  }
  if (!res.ok) {
    let d = null; try { d = await res.json(); } catch { /* ignora */ }
    throw new ApiError((d && d.error) || `Erro ${res.status}`, res.status);
  }
  const reader = res.body.getReader();
  const dec = new TextDecoder();
  let buf = "";
  const flush = (line) => {
    line = line.trim();
    if (!line) return;
    let evt; try { evt = JSON.parse(line); } catch { return; }
    onEvent(evt);
  };
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    buf += dec.decode(value, { stream: true });
    let i;
    while ((i = buf.indexOf("\n")) >= 0) { flush(buf.slice(0, i)); buf = buf.slice(i + 1); }
  }
  flush(buf);
}
'''

ASSETS['js/dom.js'] = r'''// Utilitários de DOM: nada aqui usa innerHTML, então conteúdo de modelos nunca vira HTML.
const SVGNS = "http://www.w3.org/2000/svg";

export function h(tag, props, ...children) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(props || {})) {
    if (v === null || v === undefined || v === false) continue;
    if (k === "class") el.className = v;
    else if (k === "style" && typeof v === "object") Object.assign(el.style, v);
    else if (k.startsWith("on") && typeof v === "function") el.addEventListener(k.slice(2).toLowerCase(), v);
    else if (k === "value") el.value = v;
    else if (k === "checked" || k === "disabled" || k === "hidden" || k === "selected" || k === "open") el[k] = !!v;
    else el.setAttribute(k, v === true ? "" : v);
  }
  append(el, children);
  return el;
}

export function append(el, children) {
  for (const c of children.flat(Infinity)) {
    if (c === null || c === undefined || c === false) continue;
    el.append(c instanceof Node ? c : document.createTextNode(String(c)));
  }
  return el;
}

export function clear(el) { while (el.firstChild) el.removeChild(el.firstChild); return el; }
export const $ = (sel, root = document) => root.querySelector(sel);

const ICONS = {
  chat: "M21 12a8 8 0 0 1-11.5 7.2L4 20l1-4.5A8 8 0 1 1 21 12z",
  compare: "M3 5h7v14H3zM14 5h7v14h-7z",
  agent: "M12 3v3M6 8h12a2 2 0 0 1 2 2v7a2 2 0 0 1-2 2H6a2 2 0 0 1-2-2v-7a2 2 0 0 1 2-2zM9 13v1.5M15 13v1.5",
  models: "M12 3l9 4.5-9 4.5L3 7.5 12 3zM3 12l9 4.5 9-4.5M3 16.5L12 21l9-4.5",
  library: "M12 3v12m0 0l-4-4m4 4l4-4M4 19h16",
  system: "M4 7h10M18 7h2M4 17h2M10 17h10M14 5v4M6 15v4",
  send: "M22 2L11 13M22 2l-7 20-4-9-9-4 20-7z",
  stop: "M7 7h10v10H7z",
  plus: "M12 5v14M5 12h14",
  trash: "M4 7h16M10 11v6M14 11v6M6 7l1 13h10l1-13M9 7V4h6v3",
  copy: "M9 9h11v11H9zM5 15V4h11",
  clip: "M20 11l-8.5 8.5a5 5 0 0 1-7-7L13 4a3.5 3.5 0 0 1 5 5l-8.5 8.5a2 2 0 0 1-3-3L14 7",
  star: "M12 3l2.7 5.6 6.1.9-4.4 4.3 1 6.1L12 17l-5.4 2.9 1-6.1L3.2 9.5l6.1-.9L12 3z",
  check: "M5 12l5 5 9-10", x: "M6 6l12 12M18 6L6 18", play: "M7 5l12 7-12 7V5z", pause: "M8 5v14M16 5v14",
  refresh: "M20 11a8 8 0 1 0-2.3 5.7M20 4v7h-7",
  folder: "M3 7a2 2 0 0 1 2-2h4l2 2h8a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V7z",
  file: "M7 3h7l5 5v13H7zM14 3v5h5",
  down: "M6 9l6 6 6-6", right: "M9 6l6 6-6 6", up: "M6 15l6-6 6 6",
  more: "M5 12a1 1 0 1 0 2 0 1 1 0 1 0-2 0M11 12a1 1 0 1 0 2 0 1 1 0 1 0-2 0M17 12a1 1 0 1 0 2 0 1 1 0 1 0-2 0",
  monitor: "M3 5h18v11H3zM8 20h8M12 16v4",
  eye: "M2 12s4-7 10-7 10 7 10 7-4 7-10 7S2 12 2 12zM12 9a3 3 0 1 0 0 6 3 3 0 0 0 0-6z",
  tools: "M14.7 6.3a4 4 0 0 0-5.4 5.4L3 18v3h3l6.3-6.3a4 4 0 0 0 5.4-5.4l-2.5 2.5-2.4-.6-.6-2.4 2.5-2.5z",
  bulb: "M9 18h6M10 21h4M12 3a6 6 0 0 0-4 10.5c.7.7 1 1.5 1 2.5h6c0-1 .3-1.8 1-2.5A6 6 0 0 0 12 3z",
  sun: "M12 8a4 4 0 1 0 0 8 4 4 0 0 0 0-8zM12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4",
  moon: "M21 13A9 9 0 1 1 11 3a7 7 0 0 0 10 10z",
  terminal: "M4 6l6 6-6 6M12 18h8", shield: "M12 3l8 3v6c0 5-3.5 8-8 9-4.5-1-8-4-8-9V6l8-3z",
  undo: "M9 14L4 9l5-5M4 9h10a6 6 0 0 1 0 12h-3", edit: "M4 20h4L19 9l-4-4L4 16v4zM13.5 6.5l4 4",
  search: "M11 4a7 7 0 1 0 0 14 7 7 0 0 0 0-14zM21 21l-5-5",
  info: "M12 8h.01M11 12h1v5h1M12 3a9 9 0 1 0 0 18 9 9 0 0 0 0-18z",
  warn: "M12 3l10 18H2L12 3zM12 10v5M12 18h.01", upload: "M12 21V9m0 0l-4 4m4-4l4 4M4 5h16",
  cpu: "M7 7h10v10H7zM9 3v4M15 3v4M9 17v4M15 17v4M3 9h4M3 15h4M17 9h4M17 15h4",
  bolt: "M13 2L4 14h7l-1 8 9-12h-7l1-8z", eject: "M5 17h14M12 5l7 9H5l7-9z", panel: "M4 5h16v14H4zM15 5v14",
  list: "M4 6h16M4 12h16M4 18h16", download: "M12 3v12m0 0l-4-4m4 4l4-4M4 19h16",
};

export function icon(name, size = 16) {
  const svg = document.createElementNS(SVGNS, "svg");
  svg.setAttribute("viewBox", "0 0 24 24"); svg.setAttribute("width", size); svg.setAttribute("height", size);
  svg.setAttribute("fill", "none"); svg.setAttribute("stroke", "currentColor"); svg.setAttribute("stroke-width", "1.8");
  svg.setAttribute("stroke-linecap", "round"); svg.setAttribute("stroke-linejoin", "round"); svg.setAttribute("aria-hidden", "true");
  const p = document.createElementNS(SVGNS, "path");
  p.setAttribute("d", ICONS[name] || ICONS.info);
  svg.append(p);
  return svg;
}

export const iconBtn = (name, label, onClick, cls = "", size = 16) =>
  h("button", { class: `icon-btn ${cls}`, type: "button", title: label, "aria-label": label, onClick }, icon(name, size));

// ---- Formatação (pt-BR) ----
const nf1 = new Intl.NumberFormat("pt-BR", { maximumFractionDigits: 1 });
export const fmtNum = (n) => new Intl.NumberFormat("pt-BR").format(Math.round(n));
export function fmtBytes(b) {
  if (!b) return "0 B";
  const u = ["B", "KB", "MB", "GB", "TB"]; let i = 0, v = b;
  while (v >= 1024 && i < u.length - 1) { v /= 1024; i++; }
  return `${nf1.format(v)} ${u[i]}`;
}
export const fmtGB = (g) => `${nf1.format(g)} GB`;
export function fmtDuration(s) {
  s = Math.round(s);
  if (s < 60) return `${s} s`;
  if (s < 3600) return `${Math.floor(s / 60)} min ${s % 60} s`;
  return `${Math.floor(s / 3600)} h ${Math.floor((s % 3600) / 60)} min`;
}
export function fmtCtx(n) { return n >= 1000 ? `${nf1.format(n / 1024)}k` : String(n); }
export function relTime(ts) {
  const d = (Date.now() - ts) / 1000;
  if (d < 60) return "agora";
  if (d < 3600) return `há ${Math.floor(d / 60)} min`;
  if (d < 86400) return `há ${Math.floor(d / 3600)} h`;
  if (d < 604800) return `há ${Math.floor(d / 86400)} d`;
  return new Date(ts).toLocaleDateString("pt-BR");
}
export const uid = () => Math.random().toString(36).slice(2, 10) + Date.now().toString(36).slice(-4);
export const debounce = (fn, ms) => { let t; return (...a) => { clearTimeout(t); t = setTimeout(() => fn(...a), ms); }; };
export const estimateTokens = (text) => Math.ceil((text || "").length / 3.6);

// ---- Toasts, diálogos e menus ----
export function toast(message, kind = "info", ms = 3800) {
  const el = h("div", { class: `toast ${kind === "error" ? "error" : ""}` }, message);
  $("#toasts").append(el);
  setTimeout(() => el.remove(), kind === "error" ? Math.max(ms, 6000) : ms);
}

export function dialog({ title, body, actions = [], wide = false, onClose }) {
  return new Promise((resolve) => {
    const prevFocus = document.activeElement;
    let overlay;
    const close = (value) => { overlay.remove(); document.removeEventListener("keydown", onKey, true); prevFocus?.focus?.(); onClose?.(); resolve(value); };
    const onKey = (e) => { if (e.key === "Escape") { e.stopPropagation(); close(undefined); } };
    const foot = h("div", { class: "dialog-foot" }, actions.map((a) =>
      h("button", { type: "button", class: `btn ${a.kind || ""}`, onClick: async () => {
        if (a.onClick) { const r = await a.onClick(close); if (r === false) return; }
        if (!a.keepOpen) close(a.value);
      } }, a.label)));
    overlay = h("div", { class: "overlay", onMousedown: (e) => { if (e.target === overlay) close(undefined); } },
      h("div", { class: `dialog ${wide ? "wide" : ""}`, role: "dialog", "aria-modal": "true", "aria-label": title },
        h("div", { class: "dialog-head" }, h("h3", {}, title), iconBtn("x", "Fechar", () => close(undefined))),
        h("div", { class: "dialog-body" }, body), actions.length ? foot : null));
    document.body.append(overlay);
    document.addEventListener("keydown", onKey, true);
    (overlay.querySelector("input:not([type=checkbox]), textarea, select") || overlay.querySelector(".dialog-foot .btn.primary"))?.focus();
  });
}

export function confirmDialog(title, message, { confirm = "Confirmar", danger = false } = {}) {
  return dialog({ title, body: h("p", { style: { margin: "4px 0" } }, message),
    actions: [{ label: "Cancelar", value: false }, { label: confirm, kind: danger ? "danger solid" : "primary", value: true }] }).then((v) => !!v);
}

export function promptDialog(title, label, value = "", { placeholder = "", confirm = "Salvar" } = {}) {
  const input = h("input", { class: "input", value, placeholder });
  return dialog({ title, body: h("div", { class: "field" }, h("label", {}, label), input),
    actions: [{ label: "Cancelar", value: null }, { label: confirm, kind: "primary", onClick: (close) => { close(input.value.trim()); return false; } }] })
    .then((v) => (v === undefined ? null : v));
}

export function menu(anchor, items) {
  document.querySelectorAll(".menu").forEach((m) => m.remove());
  const m = h("div", { class: "menu", role: "menu" }, items.map((it) => it === "-" ? h("hr") :
    h("button", { type: "button", class: it.danger ? "danger" : "", role: "menuitem", onClick: () => { m.remove(); it.onClick(); } }, it.icon ? icon(it.icon, 15) : null, it.label)));
  document.body.append(m);
  const r = anchor.getBoundingClientRect();
  const mw = m.offsetWidth, mh = m.offsetHeight;
  m.style.left = `${Math.max(8, Math.min(window.innerWidth - mw - 8, r.right - mw))}px`;
  m.style.top = `${r.bottom + mh + 8 > window.innerHeight ? Math.max(8, r.top - mh - 4) : r.bottom + 4}px`;
  const off = (e) => { if (!m.contains(e.target)) { m.remove(); document.removeEventListener("mousedown", off, true); } };
  setTimeout(() => document.addEventListener("mousedown", off, true));
}

export function field(label, control, hint) {
  return h("div", { class: "field" }, h("label", {}, label), control, hint ? h("div", { class: "hint" }, hint) : null);
}

export function download(filename, text, type = "text/plain") {
  const url = URL.createObjectURL(new Blob([text], { type: `${type};charset=utf-8` }));
  const a = h("a", { href: url, download: filename });
  document.body.append(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 2000);
}

export async function copyText(text) {
  try { await navigator.clipboard.writeText(text); toast("Copiado."); }
  catch {
    const ta = h("textarea", { style: { position: "fixed", opacity: "0" } }); ta.value = text; document.body.append(ta); ta.select();
    try { document.execCommand("copy"); toast("Copiado."); } catch { toast("Não foi possível copiar.", "error"); }
    ta.remove();
  }
}
'''

ASSETS['js/main.js'] = r'''import { h, icon, clear, toast, fmtGB } from "./dom.js";
import { post } from "./api.js";
import { state, subscribe, bootstrap, refreshModels, refreshHealth } from "./state.js";
import { register, startRouter, go } from "./router.js";

const VIEWS = [
  { id: "chat", label: "Conversa", icon: "chat", loader: () => import("./views/chat.js") },
  { id: "compare", label: "Comparar", icon: "compare", loader: () => import("./views/compare.js") },
  { id: "agents", label: "Agentes", icon: "agent", loader: () => import("./views/agents.js") },
  { id: "models", label: "Modelos", icon: "models", loader: () => import("./views/models.js") },
  { id: "library", label: "Biblioteca", icon: "library", loader: () => import("./views/library.js") },
  { id: "system", label: "Sistema", icon: "system", loader: () => import("./views/system.js") },
];

function themeIcon() {
  const pref = localStorage.getItem("studio.theme") || "auto";
  return pref === "dark" ? "moon" : pref === "light" ? "sun" : "monitor";
}
function cycleTheme(btn) {
  const order = ["auto", "light", "dark"];
  const cur = localStorage.getItem("studio.theme") || "auto";
  const next = order[(order.indexOf(cur) + 1) % 3];
  localStorage.setItem("studio.theme", next);
  const dark = next === "dark" || (next === "auto" && matchMedia("(prefers-color-scheme: dark)").matches);
  document.documentElement.dataset.theme = dark ? "dark" : "light";
  clear(btn).append(icon(themeIcon(), 15), h("span", {}, { auto: "Tema automático", light: "Tema claro", dark: "Tema escuro" }[next]));
}

function buildShell() {
  const app = document.getElementById("app");
  const navButtons = new Map();
  const nav = h("nav", { class: "col", style: { gap: "2px" }, "aria-label": "Principal" }, VIEWS.map((v) => {
    const badge = h("span", { class: "nav-badge" });
    const b = h("button", { class: "nav-item", type: "button", title: v.label, onClick: () => go(v.id) }, icon(v.icon, 17), h("span", {}, v.label), badge);
    navButtons.set(v.id, { b, badge });
    return b;
  }));
  const statusDot = h("i", { class: "dot" }), statusText = h("span", {}, "Conectando...");
  const gaugeBar = h("div", { class: "gauge-bar" }), gaugeLabel = h("span", { class: "gl" });
  const themeLabel = { auto: "Tema automático", light: "Tema claro", dark: "Tema escuro" };
  const themeBtn = h("button", { class: "nav-item", type: "button", onClick: (e) => cycleTheme(e.currentTarget), title: "Alternar tema" }, icon(themeIcon(), 15), h("span", {}, themeLabel[localStorage.getItem("studio.theme") || "auto"]));
  const sidebar = h("aside", { class: "sidebar" },
    h("div", { class: "brand" }, h("img", { src: "/assets/favicon.svg", width: 26, height: 26, alt: "" }), h("span", {}, "Ollama Studio")),
    nav,
    h("div", { class: "side-foot" },
      h("div", { class: "status" }, statusDot, statusText),
      h("div", { class: "gauge", title: "Memória usada pelos modelos carregados" }, gaugeBar, gaugeLabel),
      themeBtn));
  const bannerText = h("span", { class: "grow" });
  const startBtn = h("button", { class: "btn sm primary", type: "button", onClick: async () => {
    startBtn.disabled = true; bannerText.textContent = "Iniciando o Ollama...";
    try { const r = await post("/api/ollama/start"); toast(r.message, r.ok ? "info" : "error"); } catch (e) { toast(e.message, "error"); }
    startBtn.disabled = false; await refreshHealth();
  } }, "Iniciar Ollama");
  const banner = h("div", { class: "banner", role: "alert", hidden: true }, icon("warn", 16), bannerText, startBtn, h("button", { class: "btn sm", type: "button", onClick: () => refreshHealth() }, "Verificar de novo"));
  const views = h("div", { class: "views" });
  const main = h("main", { class: "main" }, banner, views);
  app.append(sidebar, main);

  for (const v of VIEWS) {
    const container = h("section", { class: "view", id: `view-${v.id}`, hidden: true, "aria-label": v.label });
    views.append(container);
    register(v.id, v.loader, container);
  }
  document.addEventListener("studio:view", (e) => {
    for (const [id, { b }] of navButtons) { b.classList.toggle("active", id === e.detail); b.toggleAttribute("aria-current", id === e.detail); }
  });

  subscribe(() => {
    const on = state.ollama.online;
    statusDot.className = `dot ${on ? "ok" : "bad"}`;
    statusText.textContent = on ? `Ollama ${state.ollama.version || ""}`.trim() : "Ollama offline";
    banner.hidden = on;
    const starting = !!state.ollama.starting;
    statusText.textContent = on ? statusText.textContent : starting ? "Iniciando Ollama..." : "Ollama offline";
    startBtn.hidden = starting || state.ollama.local === false;
    if (!startBtn.disabled) bannerText.textContent = starting ? "Iniciando o Ollama, aguarde alguns segundos..." : state.ollama.local === false
      ? `Não foi possível conectar ao Ollama em ${state.ollama.host}. Ele fica em outro computador: inicie-o por lá.`
      : `O Ollama não está em execução (${state.ollama.host || "http://127.0.0.1:11434"}).`;
    navButtons.get("models").badge.textContent = state.models.length || "";
    // medidor de memória: GPU quando existir, senão RAM
    const hw = state.hardware, useGpu = hw && hw.has_gpu;
    const total = useGpu ? hw.vram_total_gb : hw?.ram_total_gb || 0;
    clear(gaugeBar);
    let used = 0;
    for (const m of state.loaded) {
      const gb = (useGpu ? m.loaded.size_vram : m.loaded.size) / 1024 ** 3; used += gb;
      if (total) gaugeBar.append(h("i", { style: { width: `${Math.min(100, (gb / total) * 100)}%` }, title: `${m.name}: ${fmtGB(gb)}` }));
    }
    gaugeLabel.textContent = total ? `${useGpu ? "GPU" : "RAM"}: ${fmtGB(used)} de ${fmtGB(total)} em uso` : "";
  });
}

async function init() {
  buildShell();
  try { await bootstrap(); } catch (e) { toast(e.message, "error"); }
  await refreshModels();
  startRouter("chat");
  const tick = async () => { if (document.visibilityState === "visible") await refreshHealth(); setTimeout(tick, state.ollama.online ? 6000 : 1500); };
  setTimeout(tick, 1500);
  document.addEventListener("visibilitychange", () => { if (document.visibilityState === "visible") refreshHealth(); });
}
init();
'''

ASSETS['js/markdown.js'] = r'''// Renderizador de Markdown seguro: gera nós DOM (sem innerHTML), então saída de modelos não executa HTML.
import { h, icon, copyText } from "./dom.js";

const INLINE = /`([^`\n]+)`|\*\*([^\n]+?)\*\*|__([^\n]+?)__|~~([^\n]+?)~~|\*(?!\s)([^*\n]+?)(?<!\s)\*|\[([^\]\n]+)\]\(((?:https?:\/\/|mailto:)[^\s)]+)\)|(https?:\/\/[^\s<)]+[^\s<).,;:!?])/g;

function inline(text, parent) {
  let last = 0, m;
  INLINE.lastIndex = 0;
  while ((m = INLINE.exec(text))) {
    if (m.index > last) parent.append(text.slice(last, m.index));
    if (m[1] !== undefined) parent.append(h("code", {}, m[1]));
    else if (m[2] !== undefined || m[3] !== undefined) { const e = h("strong"); inline(m[2] ?? m[3], e); parent.append(e); }
    else if (m[4] !== undefined) { const e = h("del"); inline(m[4], e); parent.append(e); }
    else if (m[5] !== undefined) { const e = h("em"); inline(m[5], e); parent.append(e); }
    else if (m[6] !== undefined) { const a = h("a", { href: m[7], target: "_blank", rel: "noopener noreferrer" }); inline(m[6], a); parent.append(a); }
    else parent.append(h("a", { href: m[8], target: "_blank", rel: "noopener noreferrer" }, m[8]));
    last = m.index + m[0].length;
  }
  if (last < text.length) parent.append(text.slice(last));
}

function inlineLines(lines, parent) {
  lines.forEach((ln, i) => { if (i) parent.append(h("br")); inline(ln, parent); });
}

function codeBlock(lang, code) {
  const btn = h("button", { class: "icon-btn sm", type: "button", title: "Copiar código", "aria-label": "Copiar código", onClick: () => copyText(code) }, icon("copy", 14));
  return h("div", { class: "code" }, h("div", { class: "code-head" }, h("span", {}, lang || "código"), btn), h("pre", {}, h("code", {}, code)));
}

const isTableSep = (l) => /^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$/.test(l || "");
const cells = (l) => l.trim().replace(/^\|/, "").replace(/\|$/, "").split("|").map((c) => c.trim());
const listMatch = (l) => /^(\s*)([-*+]|\d+[.)])\s+(.*)$/.exec(l);

export function renderMarkdown(src, target) {
  const root = target || h("div", { class: "md" });
  while (root.firstChild) root.removeChild(root.firstChild);
  const lines = String(src || "").replace(/\r\n?/g, "\n").split("\n");
  let i = 0;
  while (i < lines.length) {
    const line = lines[i];
    if (!line.trim()) { i++; continue; }
    const fence = /^\s*(```|~~~)\s*([\w+#.-]*)/.exec(line);
    if (fence) {
      const buf = []; i++;
      while (i < lines.length && !lines[i].trim().startsWith(fence[1])) buf.push(lines[i++]);
      i++;
      root.append(codeBlock(fence[2], buf.join("\n")));
      continue;
    }
    const hd = /^(#{1,6})\s+(.*)$/.exec(line);
    if (hd) { const e = h("h" + Math.min(hd[1].length + 1, 6)); inline(hd[2], e); root.append(e); i++; continue; }
    if (/^\s*([-*_])(\s*\1){2,}\s*$/.test(line)) { root.append(h("hr")); i++; continue; }
    if (/^\s*>/.test(line)) {
      const buf = [];
      while (i < lines.length && /^\s*>/.test(lines[i])) buf.push(lines[i++].replace(/^\s*>\s?/, ""));
      const q = h("blockquote"); renderMarkdown(buf.join("\n"), q); root.append(q); continue;
    }
    if (line.includes("|") && isTableSep(lines[i + 1])) {
      const head = cells(line); i += 2;
      const rows = [];
      while (i < lines.length && lines[i].includes("|") && lines[i].trim()) rows.push(cells(lines[i++]));
      const tr = (arr, tag) => h("tr", {}, arr.map((c) => { const e = h(tag); inline(c, e); return e; }));
      root.append(h("table", {}, h("thead", {}, tr(head, "th")), h("tbody", {}, rows.map((r) => tr(r, "td")))));
      continue;
    }
    if (listMatch(line)) {
      const stack = []; // {indent, el}
      while (i < lines.length) {
        const m = listMatch(lines[i]);
        if (!m) { if (lines[i].trim() === "" && listMatch(lines[i + 1] || "")) { i++; continue; } break; }
        const indent = m[1].replace(/\t/g, "  ").length, ordered = /\d/.test(m[2]);
        while (stack.length && indent < stack[stack.length - 1].indent) stack.pop();
        if (!stack.length || indent > stack[stack.length - 1].indent) {
          const list = h(ordered ? "ol" : "ul");
          if (stack.length) { const parentLi = stack[stack.length - 1].el.lastElementChild; (parentLi || stack[stack.length - 1].el).append(list); } else root.append(list);
          stack.push({ indent, el: list });
        }
        const li = h("li"); inline(m[3], li); stack[stack.length - 1].el.append(li);
        i++;
      }
      continue;
    }
    const buf = [];
    while (i < lines.length && lines[i].trim() && !/^\s*(```|~~~|#{1,6}\s|>)/.test(lines[i]) && !listMatch(lines[i]) && !/^\s*([-*_])(\s*\1){2,}\s*$/.test(lines[i])) buf.push(lines[i++]);
    if (!buf.length) { buf.push(lines[i++]); }
    const p = h("p"); inlineLines(buf, p); root.append(p);
  }
  return root;
}
'''

ASSETS['js/router.js'] = r'''// Roteador por hash. Cada tela é montada uma única vez e apenas escondida, preservando streams em andamento.
const views = new Map();
let current = "";
const params = new Map();

export function register(id, loader, container) { views.set(id, { loader, container, api: null, loading: null }); }

export async function show(id) {
  const v = views.get(id);
  if (!v) return;
  if (!v.api) {
    v.loading ||= v.loader().then((mod) => { v.api = mod.mount(v.container) || {}; });
    await v.loading;
  }
  for (const [vid, other] of views) other.container.hidden = vid !== id;
  current = id;
  document.dispatchEvent(new CustomEvent("studio:view", { detail: id }));
  const p = params.get(id); params.delete(id);
  v.api.onShow?.(p);
}

export function go(id, p) {
  if (p !== undefined) params.set(id, p);
  if (location.hash !== `#/${id}`) location.hash = `#/${id}`; else show(id);
}

export const currentView = () => current;
export function startRouter(defaultId) {
  const route = () => { const id = location.hash.replace(/^#\//, ""); show(views.has(id) ? id : defaultId); };
  window.addEventListener("hashchange", route);
  route();
}
'''

ASSETS['js/state.js'] = r'''// Estado global compartilhado entre as telas.
import { get, post } from "./api.js";

export const state = {
  version: "", ollama: { online: false, version: "", host: "" }, hardware: null, modelsDir: "", exportDir: "",
  models: [], loaded: [], favorites: new Set(), presets: null, settings: {},
};
const subs = new Set();
export const subscribe = (fn) => { subs.add(fn); return () => subs.delete(fn); };
export const notify = () => subs.forEach((fn) => { try { fn(state); } catch (e) { console.error(e); } });

export async function bootstrap() {
  const b = await get("/api/bootstrap");
  Object.assign(state, { version: b.version, ollama: b.ollama, hardware: b.hardware, modelsDir: b.models_dir, exportDir: b.default_export_dir, settings: b.settings || {} });
  state.favorites = new Set(b.favorites);
  notify();
}

export async function refreshModels() {
  try {
    const r = await get("/api/models");
    state.models = r.models; state.loaded = r.models.filter((m) => m.loaded);
    state.favorites = new Set(r.models.filter((m) => m.favorite).map((m) => m.name));
    state.modelsError = "";
  } catch (e) { state.modelsError = e.message; }
  notify();
}

export async function refreshHealth() {
  try {
    const r = await get("/api/health");
    const was = state.ollama.online;
    state.ollama = r.ollama; state.hardware = r.hardware;
    const byName = new Map(r.loaded.map((m) => [m.name || m.model, m]));
    for (const m of state.models) {
      const x = byName.get(m.name);
      m.loaded = x ? { size: x.size, size_vram: x.size_vram, expires_at: x.expires_at } : null;
    }
    state.loaded = state.models.filter((m) => m.loaded);
    if (r.ollama.online && !was) await refreshModels();
  } catch { state.ollama = { ...state.ollama, online: false }; }
  notify();
}

export const chatModels = () => state.models.filter((m) => !m.capabilities.includes("embedding"));
export const findModel = (name) => state.models.find((m) => m.name === name);
export const hasCap = (name, cap) => !!findModel(name)?.capabilities.includes(cap);

export async function saveSetting(key, value) {
  state.settings[key] = value;
  try { await post("/api/settings", { settings: { [key]: value } }); } catch { /* preferência local não é crítica */ }
}

export async function loadPresets() {
  if (!state.presets) state.presets = await get("/api/agent/presets");
  return state.presets;
}

export async function kvGet(key, fallback = null) {
  try { const r = await post("/api/store/get", { key }); return r.value ?? fallback; } catch { return fallback; }
}
export const kvSet = (key, value) => post("/api/store/set", { key, value });
export const kvDelete = (key) => post("/api/store/delete", { key });

export function parseParamsB(sizeStr) {
  const m = /([\d.]+)\s*([MBT])/i.exec(sizeStr || "");
  if (!m) return 0;
  const v = parseFloat(m[1]);
  return m[2].toUpperCase() === "M" ? v / 1000 : m[2].toUpperCase() === "T" ? v * 1000 : v;
}
/** Estimativa de memória: pesos + cache KV (aproximação por raiz do tamanho). */
export function estimateMemory(model, numCtx) {
  const weights = (model?.size || 0) / 1024 ** 3;
  const b = parseParamsB(model?.parameter_size) || Math.max(1, weights / 0.62);
  const kv = (numCtx / 1024) * 0.125 * Math.sqrt(b / 8);
  return { weights, kv, total: weights + kv + 0.3 };
}
export function fitLabel(totalGB, hw) {
  if (!hw) return { kind: "", text: "" };
  const vram = hw.safe_vram_model_gb || 0, hybrid = hw.safe_hybrid_gb || 0;
  if (vram > 0 && totalGB <= vram) return { kind: "ok", text: "Cabe na GPU" };
  if (totalGB <= hybrid) return { kind: "warn", text: vram > 0 ? "GPU e RAM (mais lento)" : "Roda na CPU" };
  return { kind: "bad", text: "Pesado demais" };
}
'''

ASSETS['js/theme.js'] = r'''// Aplica o tema antes da primeira pintura para evitar flash.
(function () {
  var pref = "auto";
  try { pref = localStorage.getItem("studio.theme") || "auto"; } catch (e) {}
  var dark = pref === "dark" || (pref === "auto" && window.matchMedia("(prefers-color-scheme: dark)").matches);
  document.documentElement.dataset.theme = dark ? "dark" : "light";
})();
'''

ASSETS['js/views/agents.js'] = r'''import { h, icon, iconBtn, clear, toast, dialog, confirmDialog, promptDialog, field, fmtBytes, fmtNum, fmtDuration, estimateTokens, uid } from "../dom.js";
import { post, stream } from "../api.js";
import { renderMarkdown } from "../markdown.js";
import { state, loadPresets, kvGet, kvSet, hasCap } from "../state.js";
import { modelSelect, slider, ctxOptions } from "./shared.js";

const ROLE_LABEL = { planner: "Planejador", engineer: "Engenheiro", reviewer: "Revisor" };
const TOOL_LABEL = { list_files: "Listar arquivos", read_file: "Ler arquivo", search_files: "Buscar no código", write_file: "Escrever arquivo", edit_file: "Editar arquivo", run_command: "Executar comando", finish: "Concluir" };
const TOOL_ICON = { list_files: "folder", read_file: "file", search_files: "search", write_file: "edit", edit_file: "edit", run_command: "terminal", finish: "check" };
const APPROVAL = [["ask", "Perguntar", "Você aprova cada escrita e cada comando."], ["auto_edits", "Edições livres", "Arquivos são alterados sozinhos; comandos ainda pedem aprovação."], ["auto_all", "Automático", "Nada pede aprovação, exceto comandos com avisos. Os bloqueios de segurança continuam valendo."]];

export function mount(root) {
  let presets = null, userPresets = [], preset = null, stages = [];
  let workspace = localStorage.getItem("studio.workspace") || "", tree = [], ctxFiles = new Set(), approval = localStorage.getItem("studio.approval") || "ask";
  let run = null;   // {ctrl, id, status, changes}
  let tl, cur = {}; // elementos da linha do tempo e estado de renderização

  // ---------- configuração (coluna esquerda) ----------
  const wsInput = h("input", { class: "input", placeholder: "Pasta do projeto, ex.: C:\\projetos\\meu-app", value: workspace, "aria-label": "Pasta do projeto", onKeydown: (e) => { if (e.key === "Enter") loadTree(); } });
  const treeBox = h("div", { class: "tree", hidden: true }), treeInfo = h("div", { class: "small muted" });
  const presetSel = h("select", { class: "input", onChange: (e) => choosePreset(e.target.value), "aria-label": "Perfil do agente" });
  const presetDesc = h("div", { class: "small muted", style: { margin: "4px 0 8px" } }), stageBox = h("div");
  const approvalSeg = h("div", { class: "seg" }), approvalNote = h("div", { class: "small muted", style: { marginTop: "6px" } });
  const task = h("textarea", { class: "input", rows: 5, placeholder: "Descreva o que o agente deve fazer. Ex.: Adicione validação de e-mail em signup.py e escreva testes.", "aria-label": "Tarefa" });
  const runBtn = h("button", { class: "btn primary", type: "button", style: { flex: 1 }, onClick: () => (run?.status === "running" ? stop() : start()) }, icon("play", 14), "Executar");
  const config = h("aside", { class: "agent-config" },
    h("h3", {}, "Projeto"), h("div", { class: "row" }, wsInput, h("button", { class: "btn", type: "button", onClick: browse }, "Escolher"), iconBtn("refresh", "Carregar arquivos", () => loadTree())), treeInfo, treeBox,
    h("h3", {}, "Agente"), presetSel, presetDesc, stageBox,
    h("div", { class: "row", style: { marginBottom: "4px" } }, h("button", { class: "btn sm", type: "button", onClick: savePreset }, "Salvar como perfil"), h("button", { class: "btn sm ghost", type: "button", onClick: deletePreset, id: "delPreset" }, "Excluir perfil"), h("span", { class: "grow" }), h("button", { class: "btn sm ghost", type: "button", title: "Abrir o Aider em um terminal nesta pasta", onClick: openAider }, "Abrir no Aider")),
    h("h3", {}, "Aprovações"), approvalSeg, approvalNote,
    h("h3", {}, "Tarefa"), task, h("div", { class: "row", style: { marginTop: "8px" } }, runBtn));

  // ---------- execução (coluna direita) ----------
  const statusChip = h("span", { class: "chip" }, "Pronto"), stats = h("span", { class: "small muted num" });
  const undoBtn = h("button", { class: "btn sm", type: "button", hidden: true, onClick: revert }, icon("undo", 13), "Desfazer alterações");
  const clearBtn = h("button", { class: "btn sm ghost", type: "button", onClick: resetTimeline }, "Limpar");
  const timeline = h("div", { class: "timeline" });
  const runPane = h("section", { class: "agent-run" }, h("div", { class: "run-head" }, h("b", {}, "Execução"), statusChip, stats, h("span", { class: "grow" }), undoBtn, clearBtn), timeline);
  root.append(h("div", { class: "agents" }, config, runPane));

  // ---------- perfis ----------
  async function init() {
    presets = await loadPresets();
    userPresets = (await kvGet("agent-profiles", [])) || [];
    drawPresets(); choosePreset(localStorage.getItem("studio.preset") || "dev");
    drawApproval(); resetTimeline();
  }
  const allPresets = () => [...presets.presets, ...userPresets.map((p) => ({ ...p, user: true }))];
  function drawPresets() {
    clear(presetSel).append(h("optgroup", { label: "Perfis prontos" }, presets.presets.map((p) => h("option", { value: p.id }, p.name))),
      userPresets.length ? h("optgroup", { label: "Meus perfis" }, userPresets.map((p) => h("option", { value: p.id }, p.name))) : null);
  }
  function choosePreset(id) {
    preset = allPresets().find((p) => p.id === id) || allPresets()[0];
    presetSel.value = preset.id; localStorage.setItem("studio.preset", preset.id);
    presetDesc.textContent = preset.description || ""; document.getElementById("delPreset")?.toggleAttribute("hidden", !preset.user);
    const prev = stages;
    stages = preset.stages.map((s, i) => ({ ...JSON.parse(JSON.stringify(s)), model: s.model || prev[i]?.model || prev[0]?.model || guessModel(s.role) }));
    drawStages();
  }
  const guessModel = (role) => { const ms = state.models.filter((m) => m.capabilities.includes("tools") && !m.capabilities.includes("embedding")); return (ms[0] || state.models.find((m) => !m.capabilities.includes("embedding")))?.name || ""; };
  function drawStages() {
    clear(stageBox);
    stages.forEach((s, i) => {
      const p = modelSelect({ value: s.model, onChange: (v) => { s.model = v; warnTools(); }, filter: () => state.models.filter((m) => !m.capabilities.includes("embedding")) });
      stageBox.append(h("div", { class: "stage-row" }, h("span", { title: s.role }, ROLE_LABEL[s.role] || s.role), p.el, iconBtn("system", "Ajustar agente", () => stageDialog(s, i), "sm", 15)));
    });
    stageBox.append(h("div", { class: "small", id: "toolsWarn", style: { color: "var(--warn)" } }));
    warnTools();
  }
  function warnTools() {
    const w = document.getElementById("toolsWarn"); if (!w) return;
    const bad = stages.filter((s) => s.model && !hasCap(s.model, "tools")).map((s) => s.model);
    w.textContent = bad.length ? `${[...new Set(bad)].join(", ")} não tem chamada nativa de ferramentas. O painel usará um protocolo em texto, menos confiável. Prefira modelos com o recurso Ferramentas.` : "";
  }
  async function stageDialog(s) {
    const sys = h("textarea", { class: "input", rows: 8 }); sys.value = s.system;
    const toolBoxes = (presets.tools || []).map((t) => h("label", { class: "switch" }, h("input", { type: "checkbox", checked: s.tools.includes(t), "data-tool": t }), TOOL_LABEL[t]));
    const steps = h("input", { class: "input", type: "number", min: 1, max: 60, value: s.max_steps });
    const ctx = h("select", { class: "input" }, ctxOptions(s.num_ctx));
    const mode = h("select", { class: "input" }, [["auto", "Automático"], ["native", "Chamada nativa"], ["text", "Protocolo em texto"]].map(([v, l]) => h("option", { value: v, selected: (s.tool_mode || "auto") === v }, l)));
    const think = h("select", { class: "input" }, [["", "Automático"], ["true", "Ligado"], ["false", "Desligado"]].map(([v, l]) => h("option", { value: v, selected: String(s.think ?? "") === v }, l)));
    let temp = s.temperature;
    const r = await dialog({ title: `Ajustar: ${ROLE_LABEL[s.role] || s.role}`, wide: true, body: [field("Instruções do agente", sys, "Define o método de trabalho. O painel acrescenta a pasta do projeto e as ferramentas automaticamente."),
      field("Ferramentas permitidas", h("div", { class: "row wrap", style: { gap: "14px" } }, toolBoxes), "Sem escrita e sem comandos, o agente só lê (modo seguro)."),
      h("div", { class: "row wrap", style: { alignItems: "flex-start" } }, h("div", { style: { width: "150px" } }, field("Passos máximos", steps)), h("div", { style: { width: "170px" } }, field("Contexto", ctx)), h("div", { style: { width: "190px" } }, field("Ferramentas", mode)), h("div", { style: { width: "150px" } }, field("Raciocínio", think))),
      slider({ label: "Temperatura", value: temp, min: 0, max: 1.5, step: 0.05, onInput: (v) => { temp = v; }, format: (v) => v.toFixed(2) })],
      actions: [{ label: "Cancelar", value: null }, { label: "Aplicar", kind: "primary", value: "ok" }] });
    if (r !== "ok") return;
    Object.assign(s, { system: sys.value, tools: toolBoxes.map((b) => b.querySelector("input")).filter((i) => i.checked).map((i) => i.dataset.tool), max_steps: +steps.value || 20, num_ctx: +ctx.value, temperature: temp, tool_mode: mode.value, think: think.value === "" ? null : think.value === "true" });
  }
  async function savePreset() {
    const name = await promptDialog("Salvar perfil", "Nome do perfil", `${preset.name} (meu)`); if (!name) return;
    userPresets.push({ id: `u-${uid()}`, name, description: `Baseado em ${preset.name}.`, stages: JSON.parse(JSON.stringify(stages)) });
    await kvSet("agent-profiles", userPresets); drawPresets(); choosePreset(userPresets[userPresets.length - 1].id); toast("Perfil salvo.");
  }
  async function deletePreset() {
    if (!preset.user || !(await confirmDialog("Excluir perfil", `Excluir o perfil "${preset.name}"?`, { confirm: "Excluir", danger: true }))) return;
    userPresets = userPresets.filter((p) => p.id !== preset.id); await kvSet("agent-profiles", userPresets); drawPresets(); choosePreset("dev");
  }

  // ---------- projeto ----------
  async function browse() {
    let path = wsInput.value.trim(), picked = null;
    const crumb = h("div", { class: "small muted", style: { marginBottom: "8px", wordBreak: "break-all" } }), listEl = h("div", { class: "tree", style: { maxHeight: "300px" } });
    async function nav(p) {
      try {
        const r = await post("/api/fs/browse", { path: p }); picked = r.path; crumb.textContent = r.path || "Este computador"; clear(listEl);
        if (r.parent !== null && r.parent !== undefined) listEl.append(h("label", { onClick: () => nav(r.parent), style: { cursor: "pointer" } }, icon("up", 14), "Pasta acima"));
        r.dirs.forEach((d) => listEl.append(h("label", { onClick: () => nav(d.path), style: { cursor: "pointer" } }, icon("folder", 14), d.name)));
        if (!r.dirs.length) listEl.append(h("div", { class: "muted small", style: { padding: "6px" } }, "Sem subpastas."));
      } catch (e) { toast(e.message, "error"); if (p) nav(""); }
    }
    nav(path);
    const r = await dialog({ title: "Escolher pasta do projeto", body: [crumb, listEl], actions: [{ label: "Cancelar", value: null }, { label: "Usar esta pasta", kind: "primary", value: "ok" }] });
    if (r === "ok" && picked) { wsInput.value = picked; loadTree(); }
  }
  async function loadTree() {
    const p = wsInput.value.trim(); if (!p) return;
    try {
      const r = await post("/api/agent/tree", { workspace: p });
      workspace = r.root; wsInput.value = r.root; localStorage.setItem("studio.workspace", r.root); tree = r.files; ctxFiles.clear(); drawTree();
    } catch (e) { tree = []; treeBox.hidden = true; treeInfo.textContent = ""; toast(e.message, "error"); }
  }
  function drawTree() {
    clear(treeBox); treeBox.hidden = !tree.length;
    const filter = h("input", { class: "input", placeholder: "Filtrar arquivos", style: { marginBottom: "4px", height: "26px" }, onInput: () => paint() }); const listEl = h("div");
    const paint = () => { clear(listEl); tree.filter((f) => f.path.toLowerCase().includes(filter.value.toLowerCase())).slice(0, 200).forEach((f) => listEl.append(h("label", { title: f.path }, h("input", { type: "checkbox", checked: ctxFiles.has(f.path), onChange: (e) => { e.target.checked ? ctxFiles.add(f.path) : ctxFiles.delete(f.path); updInfo(); } }), h("span", { class: "ellipsis grow" }, f.path), h("span", { class: "muted" }, fmtBytes(f.size))))); };
    treeBox.append(filter, listEl); paint(); updInfo();
  }
  function updInfo() { const bytes = tree.filter((f) => ctxFiles.has(f.path)).reduce((a, f) => a + Math.min(f.size, 12000), 0); treeInfo.textContent = `${tree.length} arquivos. ${ctxFiles.size ? `${ctxFiles.size} no contexto inicial (~${fmtNum(bytes / 3.6)} tokens)` : "Marque arquivos para o agente já começar lendo-os (opcional)."}`; }

  function drawApproval() {
    clear(approvalSeg).append(...APPROVAL.map(([k, l]) => h("button", { type: "button", class: approval === k ? "on" : "", onClick: async () => {
      if (k === "auto_all" && approval !== k && !(await confirmDialog("Modo automático", "O agente poderá criar, alterar arquivos e rodar comandos sem perguntar. Comandos perigosos continuam bloqueados e há como desfazer as alterações de arquivos, mas efeitos de comandos não são desfeitos. Ativar?", { confirm: "Ativar automático", danger: true }))) return;
      approval = k; localStorage.setItem("studio.approval", k); drawApproval(); } }, l)));
    approvalSeg.className = `seg ${approval === "auto_all" ? "danger" : ""}`; approvalNote.textContent = APPROVAL.find((a) => a[0] === approval)[2];
  }

  // ---------- linha do tempo ----------
  function resetTimeline() {
    if (run?.status === "running") return;
    clear(timeline); tl = h("div", { class: "tl" }); timeline.append(tl); cur = {}; undoBtn.hidden = true; stats.textContent = ""; setStatus("Pronto", "");
    tl.append(h("div", { class: "note", style: { padding: "20px 0" } }, "Escolha a pasta do projeto, descreva a tarefa e clique em Executar. Cada passo do agente aparece aqui, e você aprova o que for alterado."));
  }
  const setStatus = (t, kind) => { statusChip.textContent = t; statusChip.className = `chip ${kind}`; };
  const item = (cls, ...kids) => { const el = h("div", { class: `tl-item ${cls}` }, ...kids); tl.append(el); scroll(); return el; };
  let stick = true; timeline.addEventListener("scroll", () => { stick = timeline.scrollHeight - timeline.scrollTop - timeline.clientHeight < 90; });
  const scroll = () => { if (stick) timeline.scrollTop = timeline.scrollHeight; };

  function argSummary(name, a) { return name === "run_command" ? a.command : name === "search_files" ? `${a.pattern}${a.glob ? ` em ${a.glob}` : ""}` : name === "list_files" ? a.path || "." : name === "finish" ? "" : a.path || ""; }

  function onEvent(e) {
    switch (e.type) {
      case "run_start": run.id = e.run_id; break;
      case "stage_start": cur = { stage: e.stage }; tl.append(h("div", { class: "tl-stage" }, `Etapa ${e.stage + 1}: ${ROLE_LABEL[e.role] || e.role}, modelo ${e.model}`, e.native_tools ? "" : h("span", { class: "chip warn", style: { marginLeft: "8px" }, title: "Este modelo não tem chamada nativa de ferramentas" }, "protocolo em texto"))); break;
      case "step": cur.bubble = null; cur.think = null; stats.textContent = `Passo ${e.step} de ${e.max}`; break;
      case "thinking": thinkChunk(e.content); break;
      case "delta": deltaChunk(e.content); break;
      case "assistant": finishBubble(e); break;
      case "tool_call": toolCall(e); break;
      case "approval": approvalCard(e); break;
      case "approval_result": cur.cards?.[e.approval_id]?.remove(); break;
      case "tool_result": toolResult(e); break;
      case "change": undoBtn.hidden = false; break;
      case "note": item("note", h("div", { class: `note ${e.level === "warn" ? "warn" : ""}` }, e.message)); break;
      case "final": item("ok", h("div", { class: "final-box" }, h("div", { class: "t" }, "Resumo final"), renderMarkdown(e.content))); break;
      case "error": item("bad", h("div", { class: "err-box" }, e.message)); break;
      case "run_end": endRun(e); break;
    }
  }
  function thinkChunk(t) {
    if (!cur.think) { const body = h("div", { class: "md" }); const d = h("details", { class: "thinking", open: true }, h("summary", {}, "Raciocínio"), body); cur.think = { d, body, text: "" }; item("", d); }
    cur.think.text += t; renderMarkdown(cur.think.text, cur.think.body); scroll();
  }
  function deltaChunk(t) {
    if (!cur.bubble) { const body = h("div", { class: "md cursor" }); cur.bubble = { body, text: "", el: item("", body) }; }
    cur.bubble.text += t; if (!cur.raf) cur.raf = requestAnimationFrame(() => { cur.raf = 0; if (cur.bubble) { renderMarkdown(cur.bubble.text, cur.bubble.body); cur.bubble.body.classList.add("cursor"); scroll(); } });
  }
  function finishBubble(e) {
    if (cur.think) { cur.think.d.open = false; }
    cancelAnimationFrame(cur.raf); cur.raf = 0;
    if (cur.bubble) { if (e.content.trim()) { renderMarkdown(e.content, cur.bubble.body); cur.bubble.body.classList.remove("cursor"); } else cur.bubble.el.remove(); cur.bubble = null; }
    if (e.stats?.tps) stats.textContent += `, ${e.stats.tps} tokens/s`;
  }
  function toolCall(e) {
    const out = h("pre", { class: "tool-out", hidden: true }), badge = h("span", { class: "chip" }, "executando");
    const head = h("div", { class: "tool-head", onClick: () => { out.hidden = !out.hidden; } }, icon(TOOL_ICON[e.name] || "tools", 15), h("span", { class: "nm" }, TOOL_LABEL[e.name] || e.name), h("span", { class: "arg ellipsis grow" }, argSummary(e.name, e.args)), badge);
    const approvalSlot = h("div"), card = h("div", { class: "tool-card" }, head, approvalSlot, out);
    const el = item("tool", card); (cur.calls ||= {})[e.call_id] = { el, out, badge, approvalSlot, name: e.name };
  }
  function approvalCard(e) {
    const c = cur.calls?.[e.call_id]; if (!c) return;
    c.el.className = "tl-item wait"; c.badge.textContent = "aguardando você"; c.badge.className = "chip warn";
    const decide = (decision) => { post("/api/agent/approve", { run_id: run.id, approval_id: e.approval_id, decision }).catch((err) => toast(err.message, "error")); };
    const diff = e.diff ? h("div", { class: "diff" }, e.diff.split("\n").map((l) => h("div", { class: l.startsWith("+") && !l.startsWith("+++") ? "a" : l.startsWith("-") && !l.startsWith("---") ? "d" : l.startsWith("@@") || l.startsWith("---") || l.startsWith("+++") ? "h" : "" }, l || " "))) : null;
    const isCmd = e.name === "run_command";
    const card = h("div", { class: "approval" }, h("b", {}, isCmd ? "Executar este comando?" : `Aplicar esta alteração em ${e.args.path}?`),
      isCmd ? h("pre", { class: "tool-out", style: { margin: "8px 0 0", border: "1px solid var(--line)", borderRadius: "6px" } }, e.args.command) : diff,
      e.warnings?.length ? h("div", { class: "notice", style: { marginTop: "8px" } }, icon("warn", 16), h("div", {}, e.warnings.map((w) => h("div", {}, w)))) : null,
      h("div", { class: "btns" }, h("button", { class: "btn primary sm", type: "button", onClick: () => decide("allow") }, "Permitir"),
        !e.warnings?.length ? h("button", { class: "btn sm", type: "button", onClick: () => decide("allow_always") }, `Permitir sempre (${TOOL_LABEL[e.name].toLowerCase()})`) : null,
        h("button", { class: "btn danger sm", type: "button", onClick: () => decide("deny") }, "Negar")));
    c.approvalSlot.append(card); (cur.cards ||= {})[e.approval_id] = card; scroll();
    if (document.visibilityState === "hidden" && "Notification" in window && Notification.permission === "granted") new Notification("Ollama Studio", { body: "O agente aguarda sua aprovação." });
  }
  function toolResult(e) {
    const c = cur.calls?.[e.call_id]; if (!c) { if (e.name === "finish") return; return; }
    c.el.className = `tl-item ${e.ok ? "ok" : "bad"}`; c.badge.textContent = e.ok ? "ok" : "falhou"; c.badge.className = `chip ${e.ok ? "ok" : "bad"}`;
    c.out.textContent = e.output; c.out.hidden = e.ok && e.name !== "run_command" && e.name !== "search_files"; if (!e.ok) c.out.hidden = false; scroll();
  }
  function endRun(e) {
    run.status = e.status; run.changes = e.changes;
    const label = { done: "Concluído", cancelled: "Interrompido", error: "Erro", limit: "Limite de passos", loop: "Em loop" }[e.status] || e.status;
    setStatus(label, e.status === "done" ? "ok" : e.status === "cancelled" ? "warn" : "bad");
    stats.textContent = `${e.steps} passos, ${fmtNum(e.tokens)} tokens, ${fmtDuration(e.seconds)}`;
    clear(runBtn).append(icon("play", 14), "Executar"); runBtn.classList.replace("danger", "primary");
    if (e.changes?.length) {
      undoBtn.hidden = false;
      item("ok", h("div", { class: "final-box" }, h("div", { class: "t" }, `${e.changes.length} arquivo${e.changes.length > 1 ? "s" : ""} alterado${e.changes.length > 1 ? "s" : ""}`),
        h("div", { class: "col", style: { gap: "4px" } }, e.changes.map((c) => h("div", { class: "row small" }, icon("file", 14), h("span", { class: "mono" }, c.path), h("span", { class: `chip ${c.created ? "ok" : ""}` }, c.created ? "novo" : "editado")))),
        h("div", { class: "small muted", style: { marginTop: "8px" } }, "Cópias dos arquivos originais ficam em .ollama_bak dentro do projeto.")));
    }
  }

  // ---------- ações ----------
  async function start() {
    if (!wsInput.value.trim()) return toast("Informe a pasta do projeto.", "error");
    if (!task.value.trim()) return toast("Descreva a tarefa.", "error");
    if (stages.some((s) => !s.model)) return toast("Escolha um modelo para cada etapa.", "error");
    if (!tree.length || workspace !== wsInput.value.trim()) await loadTree();
    if (!workspace) return;
    clear(timeline); tl = h("div", { class: "tl" }); timeline.append(tl); cur = {}; stick = true; undoBtn.hidden = true;
    tl.append(h("div", { class: "tl-item" }, h("div", { class: "md" }, h("p", {}, h("b", {}, "Tarefa: "), task.value.trim()))));
    const ctrl = new AbortController(); run = { ctrl, id: null, status: "running", changes: [] };
    clear(runBtn).append(icon("stop", 14), "Parar"); runBtn.classList.replace("primary", "danger"); setStatus("Em execução", "accent");
    if ("Notification" in window && Notification.permission === "default") Notification.requestPermission();
    const payload = { workspace, task: task.value.trim(), approval, context_files: [...ctxFiles], revise_rounds: 1, stages };
    try { await stream("/api/agent/run", payload, onEvent, ctrl.signal); }
    catch (e) { if (e.name !== "AbortError") { item("bad", h("div", { class: "err-box" }, e.message)); endRun({ status: "error", steps: 0, tokens: 0, seconds: 0, changes: [] }); } }
    if (run.status === "running") endRun({ status: "cancelled", steps: 0, tokens: 0, seconds: 0, changes: [] });
  }
  async function openAider() {
    if (!wsInput.value.trim()) return toast("Informe a pasta do projeto.", "error");
    try { const r = await post("/api/agent/launch-aider", { workspace: wsInput.value.trim(), model: stages[0]?.model }); toast(r.message); } catch (e) { toast(e.message, "error"); }
  }
  async function stop() { if (!run?.id) return run?.ctrl.abort(); try { await post("/api/agent/cancel", { run_id: run.id }); setStatus("Parando...", "warn"); } catch (e) { toast(e.message, "error"); } }
  async function revert() {
    if (!run?.id || !(await confirmDialog("Desfazer alterações", "Os arquivos alterados voltam ao estado anterior e os criados pelo agente são removidos.", { confirm: "Desfazer", danger: true }))) return;
    try { const r = await post("/api/agent/revert", { run_id: run.id }); toast(`${r.reverted.length} arquivo(s) restaurado(s).`); undoBtn.hidden = true; item("note", h("div", { class: "note" }, "Alterações desfeitas: " + r.reverted.map((x) => `${x.path} (${x.action})`).join(", "))); loadTree(); } catch (e) { toast(e.message, "error"); }
  }

  init().catch((e) => toast(e.message, "error"));
  if (workspace) loadTree();
  return { onShow() { if (!stages.some((s) => s.model)) stages.forEach((s) => { s.model ||= guessModel(s.role); }), drawStages(); } };
}
'''

ASSETS['js/views/chat.js'] = r'''import { h, icon, iconBtn, clear, toast, dialog, confirmDialog, promptDialog, menu, field, uid, relTime, fmtNum, estimateTokens, copyText, download, debounce } from "../dom.js";
import { post, stream } from "../api.js";
import { renderMarkdown } from "../markdown.js";
import { state, subscribe, hasCap, findModel, kvGet, kvSet, kvDelete } from "../state.js";
import { go } from "../router.js";
import { modelSelect, slider, ctxOptions, SYSTEM_PRESETS, capChips } from "./shared.js";

const DEFAULT_PARAMS = { temperature: 0.7, top_p: 0.9, top_k: 40, repeat_penalty: 1.1, num_ctx: 8192, num_predict: -1, seed: "", stop: "", think: "auto", json: false, keep_alive: "30m" };
const SUGGESTIONS = ["Explique como funciona um transformer em poucas linhas", "Escreva uma função em Python que valida um CPF", "Resuma as vantagens de rodar modelos localmente"];
const loadDefaults = () => { try { return { ...DEFAULT_PARAMS, ...JSON.parse(localStorage.getItem("studio.chatDefaults") || "{}") }; } catch { return { ...DEFAULT_PARAMS }; } };

export function mount(root) {
  let index = [];            // [{id,title,model,updated}]
  let chat = null;           // conversa aberta
  let running = null;        // {ctrl, msg}
  let images = [];           // anexos pendentes (dataURL)
  let stick = true;
  const refs = new Map();    // msg.id -> elementos
  const saveIndex = debounce(() => kvSet("chats-index", index).catch(() => {}), 300);
  const saveChat = debounce(() => { if (chat) { kvSet(`chat-${chat.id}`, chat).catch((e) => toast(`Não foi possível salvar a conversa: ${e.message}`, "error")); } }, 400);

  // ---------- estrutura ----------
  const search = h("input", { class: "input", placeholder: "Buscar conversas", "aria-label": "Buscar conversas", onInput: () => renderList() });
  const items = h("div", { class: "chat-items" });
  const list = h("aside", { class: "chat-list" }, h("div", { class: "chat-list-head" }, h("button", { class: "btn primary", type: "button", onClick: () => newChat() }, icon("plus", 15), "Nova conversa"), search), items);

  const picker = modelSelect({ onChange: (v) => { if (chat) { chat.model = v; touch(); updateCaps(); } } });
  const ctxChip = h("span", { class: "chip", title: "Janela de contexto do modelo" });
  const listToggle = iconBtn("list", "Conversas", () => root.firstElementChild.classList.toggle("list-open"), "narrow-only");
  const paramsBtn = iconBtn("system", "Parâmetros", () => toggleParams(), "", 17);
  const moreBtn = iconBtn("more", "Mais ações", (e) => menu(e.currentTarget, [
    { label: "Renomear", icon: "edit", onClick: renameChat }, { label: "Exportar em Markdown", icon: "download", onClick: exportChat },
    { label: "Limpar mensagens", icon: "trash", onClick: clearMessages }, "-", { label: "Excluir conversa", icon: "trash", danger: true, onClick: () => removeChat(chat.id) }]));
  const top = h("div", { class: "chat-top" }, listToggle, h("div", { style: { width: "300px", maxWidth: "46vw" } }, picker.el), ctxChip, h("span", { class: "grow" }), paramsBtn, moreBtn);

  const messages = h("div", { class: "messages", onScroll: () => { stick = messages.scrollHeight - messages.scrollTop - messages.clientHeight < 80; } });
  const input = h("textarea", { rows: 1, placeholder: "Escreva uma mensagem. Enter envia, Shift+Enter quebra a linha.", "aria-label": "Mensagem", onInput: () => { autosize(); updateCtx(); },
    onKeydown: (e) => { if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); send(); } }, onPaste: onPaste });
  const thumbs = h("div", { class: "thumbs", hidden: true });
  const fileInput = h("input", { type: "file", accept: "image/*", multiple: true, hidden: true, onChange: () => { [...fileInput.files].forEach(attach); fileInput.value = ""; } });
  const attachBtn = iconBtn("clip", "Anexar imagem", () => (hasCap(chat?.model, "vision") ? fileInput.click() : toast("Este modelo não aceita imagens. Escolha um com o recurso Visão.", "error")));
  const sendBtn = h("button", { class: "btn primary", type: "button", onClick: () => send(), style: { marginLeft: "auto" } }, icon("send", 15), "Enviar");
  const composer = h("div", { class: "composer" }, thumbs, input, h("div", { class: "composer-bar" }, attachBtn, fileInput, sendBtn));
  composer.addEventListener("dragover", (e) => e.preventDefault());
  composer.addEventListener("drop", (e) => { e.preventDefault(); [...(e.dataTransfer?.files || [])].filter((f) => f.type.startsWith("image/")).forEach(attach); });
  const ctxNote = h("div", { class: "ctx-note" });
  const main = h("div", { class: "chat-main" }, top, messages, h("div", { class: "composer-wrap" }, composer, ctxNote));

  const params = h("aside", { class: "params", hidden: true });
  const wrap = h("div", { class: "chat" }, list, main, params);
  root.append(wrap);

  // ---------- dados ----------
  async function loadIndex() { index = (await kvGet("chats-index", [])) || []; renderList(); }
  const touch = () => { if (!chat) return; chat.updated = Date.now(); const e = index.find((x) => x.id === chat.id); if (e) Object.assign(e, { title: chat.title, model: chat.model, updated: chat.updated }); saveIndex(); saveChat(); renderList(); };

  async function newChat(model) {
    const c = { id: uid(), title: "Nova conversa", model: model || chat?.model || state.models.find((m) => !m.capabilities.includes("embedding"))?.name || "", system: chat?.system || "", params: loadDefaults(), messages: [], created: Date.now(), updated: Date.now() };
    index.unshift({ id: c.id, title: c.title, model: c.model, updated: c.updated });
    chat = c; await kvSet(`chat-${c.id}`, c).catch(() => {}); saveIndex(); openLoaded();
  }
  async function openChat(id) {
    if (running) return toast("Aguarde ou interrompa a resposta em andamento.");
    const c = await kvGet(`chat-${id}`);
    if (!c) { index = index.filter((x) => x.id !== id); saveIndex(); renderList(); return; }
    chat = { ...c, params: { ...DEFAULT_PARAMS, ...(c.params || {}) } }; openLoaded();
  }
  function openLoaded() { picker.set(chat.model); buildParams(); renderMessages(); renderList(); updateCaps(); updateCtx(); wrap.classList.remove("list-open"); input.focus(); }
  async function removeChat(id) {
    if (!(await confirmDialog("Excluir conversa", "Esta conversa será apagada definitivamente.", { confirm: "Excluir", danger: true }))) return;
    await kvDelete(`chat-${id}`).catch(() => {}); index = index.filter((x) => x.id !== id); saveIndex();
    if (chat?.id === id) { chat = null; index.length ? await openChat(index[0].id) : await newChat(); } else renderList();
  }
  async function renameChat() { const t = await promptDialog("Renomear conversa", "Título", chat.title); if (t) { chat.title = t; touch(); } }
  async function clearMessages() { if (running) return; if (await confirmDialog("Limpar mensagens", "Remover todas as mensagens desta conversa?", { confirm: "Limpar", danger: true })) { chat.messages = []; chat.title = "Nova conversa"; touch(); renderMessages(); updateCtx(); } }
  function exportChat() {
    const md = `# ${chat.title}\n\nModelo: ${chat.model}\n\n` + chat.messages.map((m) => `## ${m.role === "user" ? "Você" : m.model || "Assistente"}\n\n${m.content}\n`).join("\n");
    download(`${chat.title.replace(/[^\w\-]+/g, "_").slice(0, 40) || "conversa"}.md`, md, "text/markdown");
  }

  // ---------- lista ----------
  function renderList() {
    clear(items);
    const q = search.value.trim().toLowerCase();
    const shown = index.filter((c) => !q || c.title.toLowerCase().includes(q) || (c.model || "").toLowerCase().includes(q));
    if (!shown.length) items.append(h("div", { class: "empty small" }, q ? "Nada encontrado." : "Nenhuma conversa ainda."));
    for (const c of shown) {
      items.append(h("div", { class: `chat-item ${chat?.id === c.id ? "active" : ""}`, role: "button", tabindex: 0, onClick: () => openChat(c.id), onKeydown: (e) => { if (e.key === "Enter") openChat(c.id); } },
        h("div", { class: "grow" }, h("div", { class: "t ellipsis" }, c.title), h("div", { class: "s ellipsis" }, `${c.model || "sem modelo"}, ${relTime(c.updated)}`)),
        iconBtn("trash", "Excluir conversa", (e) => { e.stopPropagation(); removeChat(c.id); }, "sm", 14)));
    }
  }

  // ---------- parâmetros ----------
  function toggleParams(force) {
    const open = force ?? params.hidden; params.hidden = !open; wrap.classList.toggle("params-open", open); paramsBtn.classList.toggle("on", open);
  }
  function setParam(k, v) { chat.params[k] = v; localStorage.setItem("studio.chatDefaults", JSON.stringify(chat.params)); touch(); updateCtx(); }
  let thinkField;
  function buildParams() {
    clear(params);
    const p = chat.params;
    const presetSel = h("select", { class: "input", onChange: (e) => { if (SYSTEM_PRESETS[e.target.value] !== undefined && e.target.value) { sys.value = SYSTEM_PRESETS[e.target.value]; chat.system = sys.value; touch(); updateCtx(); } } },
      h("option", { value: "" }, "Modelos de instrução..."), Object.keys(SYSTEM_PRESETS).filter(Boolean).map((k) => h("option", { value: k }, k)));
    const sys = h("textarea", { class: "input", rows: 5, placeholder: "Instruções permanentes para o modelo (opcional)", onInput: (e) => { chat.system = e.target.value; touch(); updateCtx(); } }); sys.value = chat.system || "";
    const seed = h("input", { class: "input", type: "number", placeholder: "Aleatória", value: p.seed, onInput: (e) => setParam("seed", e.target.value) });
    const stop = h("textarea", { class: "input mono", rows: 2, placeholder: "Uma sequência por linha", onInput: (e) => setParam("stop", e.target.value) }); stop.value = p.stop || "";
    const think = h("select", { class: "input", onChange: (e) => setParam("think", e.target.value) }, [["auto", "Automático"], ["on", "Ligado"], ["off", "Desligado"]].map(([v, l]) => h("option", { value: v, selected: p.think === v }, l)));
    thinkField = field("Modo de raciocínio", think, "Disponível em modelos com o recurso Raciocínio."); thinkField.dataset.think = "1";
    const ctx = h("select", { class: "input", onChange: (e) => setParam("num_ctx", +e.target.value) }, ctxOptions(p.num_ctx));
    const keep = h("select", { class: "input", onChange: (e) => setParam("keep_alive", e.target.value) }, [["5m", "5 minutos"], ["30m", "30 minutos"], ["2h", "2 horas"], ["-1", "Sempre carregado"]].map(([v, l]) => h("option", { value: v, selected: p.keep_alive === v }, l)));
    const json = h("input", { type: "checkbox", checked: p.json, onChange: (e) => setParam("json", e.target.checked) });
    params.append(h("h3", {}, "Parâmetros da conversa"),
      field("Instruções do sistema", h("div", { class: "col", style: { gap: "6px" } }, presetSel, sys)),
      slider({ label: "Temperatura", value: p.temperature, min: 0, max: 2, step: 0.05, onInput: (v) => setParam("temperature", v), format: (v) => v.toFixed(2), hint: "Menor é mais previsível, maior é mais criativo." }),
      slider({ label: "Top P", value: p.top_p, min: 0.05, max: 1, step: 0.05, onInput: (v) => setParam("top_p", v), format: (v) => v.toFixed(2) }),
      slider({ label: "Top K", value: p.top_k, min: 1, max: 200, step: 1, onInput: (v) => setParam("top_k", v) }),
      slider({ label: "Penalidade de repetição", value: p.repeat_penalty, min: 1, max: 2, step: 0.05, onInput: (v) => setParam("repeat_penalty", v), format: (v) => v.toFixed(2) }),
      field("Janela de contexto", ctx, "Mais contexto usa mais memória."),
      slider({ label: "Limite de resposta (tokens)", value: p.num_predict, min: -1, max: 8192, step: 64, onInput: (v) => setParam("num_predict", v), format: (v) => (v < 0 ? "sem limite" : fmtNum(v)) }),
      field("Seed", seed), field("Sequências de parada", stop), thinkField, field("Manter na memória", keep),
      h("label", { class: "switch", style: { marginBottom: "12px" } }, json, "Forçar resposta em JSON"),
      h("button", { class: "btn", type: "button", onClick: () => { chat.params = { ...DEFAULT_PARAMS }; chat.system = ""; localStorage.removeItem("studio.chatDefaults"); touch(); buildParams(); updateCaps(); updateCtx(); } }, "Restaurar padrões"));
  }

  function updateCaps() {
    const m = findModel(chat?.model);
    const think = thinkField?.querySelector("select"); if (think) { think.disabled = !m?.capabilities.includes("thinking"); }
    attachBtn.style.opacity = m?.capabilities.includes("vision") ? 1 : 0.4;
    clear(ctxChip); ctxChip.hidden = !m;
    if (m) ctxChip.append(...capChips(m.capabilities.filter((c) => c !== "embedding")).map((c) => c), m.context_length ? `contexto máx. ${fmtNum(m.context_length / 1024)}k` : "");
    ctxChip.style.display = m ? "inline-flex" : "none";
  }
  function updateCtx() {
    if (!chat) return;
    const used = estimateTokens(chat.system) + chat.messages.reduce((a, m) => a + estimateTokens(m.content), 0) + estimateTokens(input.value);
    const cap = chat.params.num_ctx, pct = used / cap;
    ctxNote.textContent = chat.messages.length || input.value ? `Aproximadamente ${fmtNum(used)} de ${fmtNum(cap)} tokens de contexto${pct > 0.85 ? ". Perto do limite: mensagens antigas podem ser descartadas." : "."}` : "";
    ctxNote.style.color = pct > 0.85 ? "var(--warn)" : "";
  }
  const autosize = () => { input.style.height = "auto"; input.style.height = `${Math.min(input.scrollHeight, 220)}px`; };

  // ---------- imagens ----------
  async function attach(file) {
    if (!hasCap(chat?.model, "vision")) return toast("Este modelo não aceita imagens.", "error");
    if (images.length >= 6) return toast("Máximo de 6 imagens por mensagem.", "error");
    try { images.push(await downscale(file)); renderThumbs(); } catch { toast("Não foi possível ler a imagem.", "error"); }
  }
  function onPaste(e) { const fs = [...(e.clipboardData?.files || [])].filter((f) => f.type.startsWith("image/")); if (fs.length) { e.preventDefault(); fs.forEach(attach); } }
  function renderThumbs() {
    clear(thumbs); thumbs.hidden = !images.length;
    images.forEach((src, i) => thumbs.append(h("div", { class: "th" }, h("img", { src, alt: "Anexo", style: { maxHeight: "72px" } }), iconBtn("x", "Remover imagem", () => { images.splice(i, 1); renderThumbs(); }, "sm", 12))));
  }
  function downscale(file, max = 1280) {
    return new Promise((resolve, reject) => {
      const url = URL.createObjectURL(file), img = new Image();
      img.onload = () => { const k = Math.min(1, max / Math.max(img.width, img.height)); const c = document.createElement("canvas"); c.width = Math.round(img.width * k); c.height = Math.round(img.height * k); c.getContext("2d").drawImage(img, 0, 0, c.width, c.height); URL.revokeObjectURL(url); resolve(c.toDataURL("image/jpeg", 0.86)); };
      img.onerror = () => { URL.revokeObjectURL(url); reject(new Error("imagem")); }; img.src = url;
    });
  }

  // ---------- mensagens ----------
  function renderMessages() {
    clear(messages); refs.clear();
    if (!chat || !chat.messages.length) {
      messages.append(h("div", { class: "welcome" }, h("h2", {}, "Converse com um modelo local"), h("div", { class: "muted" }, state.models.length ? "Tudo roda no seu computador. Escolha um modelo acima e comece." : "Você ainda não tem modelos instalados."),
        state.models.length ? h("div", { class: "suggest" }, SUGGESTIONS.map((s) => h("button", { class: "btn", type: "button", onClick: () => { input.value = s; autosize(); input.focus(); updateCtx(); } }, s)))
          : h("div", { class: "suggest" }, h("button", { class: "btn primary", type: "button", onClick: () => go("library") }, "Baixar um modelo"))));
      return;
    }
    chat.messages.forEach((m, i) => messages.append(messageEl(m, i)));
    stick = true; scrollEnd();
  }
  const scrollEnd = () => { if (stick) messages.scrollTop = messages.scrollHeight; };

  function messageEl(m, i) {
    if (m.role === "user") {
      const bubble = h("div", { class: "bubble" }, m.images?.length ? h("div", { class: "imgs" }, m.images.map((s) => h("img", { src: s, alt: "Imagem enviada" }))) : null, m.content);
      const actions = h("div", { class: "msg-actions" }, iconBtn("edit", "Editar e reenviar", () => editUser(m, i), "sm", 14), iconBtn("copy", "Copiar", () => copyText(m.content), "sm", 14), iconBtn("trash", "Excluir", () => { if (!running) { chat.messages.splice(i, 1); touch(); renderMessages(); updateCtx(); } }, "sm", 14));
      const el = h("div", { class: "msg user" }, h("div", { class: "col", style: { alignItems: "flex-end", gap: "0" } }, bubble, actions));
      refs.set(m.id, { el, bubble }); return el;
    }
    const meta = h("div", { class: "msg-meta" }), think = h("details", { class: "thinking", hidden: !m.thinking }, h("summary", {}, "Raciocínio"), h("div", { class: "md" }));
    const body = h("div", { class: "md" }), err = h("div", { class: "err-box", hidden: true });
    const last = i === chat.messages.length - 1;
    const actions = h("div", { class: "msg-actions" }, iconBtn("copy", "Copiar resposta", () => copyText(m.content), "sm", 14),
      last ? iconBtn("refresh", "Gerar de novo", () => regenerate(), "sm", 14) : null, iconBtn("trash", "Excluir", () => { if (!running) { chat.messages.splice(i, 1); touch(); renderMessages(); updateCtx(); } }, "sm", 14));
    const el = h("div", { class: "msg assistant" }, meta, think, body, err, actions);
    refs.set(m.id, { el, meta, think, body, err, thinkBody: think.lastChild }); paint(m); return el;
  }

  function paint(m) {
    const r = refs.get(m.id); if (!r || m.role !== "assistant") return;
    const live = running?.msg === m;
    r.meta.textContent = ""; r.meta.append(h("span", {}, m.model || ""));
    if (live && !m.content && !m.thinking) r.meta.append(h("span", { class: "chip accent" }, "Carregando e pensando..."));
    if (m.stats) r.meta.append(h("span", { class: "num" }, `${m.stats.tps} tokens/s, ${fmtNum(m.stats.tokens)} tokens, ${m.stats.total_s} s`));
    if (m.stopped) r.meta.append(h("span", { class: "chip" }, "Interrompida"));
    if (m.thinking) { r.think.hidden = false; if (live && !m.content) r.think.open = true; renderMarkdown(m.thinking, r.thinkBody); }
    renderMarkdown(m.content, r.body); r.body.classList.toggle("cursor", !!live && !!m.content);
    r.err.hidden = !m.error; r.err.textContent = m.error || "";
  }
  let raf = 0; const schedulePaint = (m) => { if (!raf) raf = requestAnimationFrame(() => { raf = 0; paint(m); scrollEnd(); updateCtx(); }); };

  function editUser(m, i) {
    if (running) return toast("Interrompa a resposta antes de editar.");
    const r = refs.get(m.id); const ta = h("textarea", { class: "input", rows: 3, style: { minWidth: "min(560px, 80vw)" } }); ta.value = m.content;
    clear(r.el).append(h("div", { class: "col", style: { flex: 1 } }, ta, h("div", { class: "row", style: { justifyContent: "flex-end" } },
      h("button", { class: "btn", type: "button", onClick: renderMessages }, "Cancelar"),
      h("button", { class: "btn primary", type: "button", onClick: () => { const t = ta.value.trim(); if (!t) return; m.content = t; chat.messages.length = i + 1; touch(); renderMessages(); generate(); } }, "Salvar e reenviar"))));
    ta.focus();
  }

  // ---------- geração ----------
  function setBusy(b) {
    clear(sendBtn).append(icon(b ? "stop" : "send", 15), b ? "Parar" : "Enviar"); sendBtn.classList.toggle("danger", b); sendBtn.classList.toggle("primary", !b);
  }
  function send() {
    if (running) { running.ctrl.abort(); return; }
    const text = input.value.trim();
    if (!text && !images.length) return;
    if (!chat.model) return toast("Escolha um modelo para conversar.", "error");
    chat.messages.push({ id: uid(), role: "user", content: text, images: images.length ? [...images] : undefined });
    if (chat.title === "Nova conversa" && text) chat.title = text.replace(/\s+/g, " ").slice(0, 48);
    input.value = ""; images = []; renderThumbs(); autosize(); touch(); renderMessages(); generate();
  }
  function regenerate() {
    if (running) return;
    while (chat.messages.length && chat.messages[chat.messages.length - 1].role === "assistant") chat.messages.pop();
    renderMessages(); generate();
  }
  async function generate() {
    const p = chat.params, model = chat.model;
    const msgs = [];
    if (chat.system.trim()) msgs.push({ role: "system", content: chat.system });
    for (const m of chat.messages) if (m.role === "user" || m.content) msgs.push({ role: m.role, content: m.content, images: m.images?.map((s) => s.split(",")[1]) });
    const asst = { id: uid(), role: "assistant", content: "", thinking: "", model };
    chat.messages.push(asst); messages.append(messageEl(asst, chat.messages.length - 1)); stick = true; scrollEnd();
    const ctrl = new AbortController(); running = { ctrl, msg: asst }; setBusy(true); paint(asst);
    const options = { temperature: p.temperature, top_p: p.top_p, top_k: p.top_k, repeat_penalty: p.repeat_penalty, num_ctx: p.num_ctx };
    if (p.num_predict > 0) options.num_predict = p.num_predict;
    if (p.seed !== "" && !Number.isNaN(+p.seed)) options.seed = +p.seed;
    const stops = (p.stop || "").split("\n").map((s) => s.replace(/\\n/g, "\n")).filter(Boolean); if (stops.length) options.stop = stops;
    const body = { model, messages: msgs, options, keep_alive: p.keep_alive };
    if (hasCap(model, "thinking") && p.think !== "auto") body.think = p.think === "on";
    if (p.json) body.format = "json";
    try {
      await stream("/api/chat/stream", body, (e) => {
        if (e.type === "delta") asst.content += e.content;
        else if (e.type === "thinking") asst.thinking += e.content;
        else if (e.type === "done") asst.stats = e.stats;
        else if (e.type === "error") asst.error = e.message;
        schedulePaint(asst);
      }, ctrl.signal);
    } catch (e) { if (e.name !== "AbortError") asst.error = e.message; }
    asst.stopped = ctrl.signal.aborted; running = null; setBusy(false);
    if (!asst.content && !asst.thinking && !asst.error) chat.messages.splice(chat.messages.indexOf(asst), 1);
    renderMessages(); touch(); updateCtx(); refreshLoaded();
  }
  const refreshLoaded = () => import("../state.js").then((s) => s.refreshHealth());

  // ---------- ciclo de vida ----------
  subscribe(() => { if (chat) { if (!chat.model) { const m = state.models.find((x) => !x.capabilities.includes("embedding")); if (m) { chat.model = m.name; picker.set(m.name); } } updateCaps(); } });
  setBusy(false);
  (async () => { await loadIndex(); if (index.length) await openChat(index[0].id); else await newChat(); })();
  return {
    async onShow(p) {
      if (p?.model) await newChat(p.model);
      else if (!chat && index.length === 0) await newChat();
      input.focus();
    },
  };
}
'''

ASSETS['js/views/compare.js'] = r'''import { h, icon, clear, toast, field, fmtNum } from "../dom.js";
import { stream } from "../api.js";
import { renderMarkdown } from "../markdown.js";
import { state, findModel, hasCap } from "../state.js";
import { modelSelect, slider } from "./shared.js";

export function mount(root) {
  const slots = [{ model: "" }, { model: "" }];
  let ctrls = [], running = false;
  const grid = h("div", { class: "compare-grid" });
  const summary = h("div", { class: "section", hidden: true });
  const prompt = h("textarea", { class: "input", rows: 4, placeholder: "Escreva o mesmo pedido para todos os modelos." });
  const system = h("textarea", { class: "input", rows: 2, placeholder: "Instruções do sistema (opcional)" });
  const mode = h("select", { class: "input", style: { width: "190px" } }, h("option", { value: "seq" }, "Um de cada vez (menos memória)"), h("option", { value: "par" }, "Todos juntos (mais rápido)"));
  let temperature = 0.7;
  const pickers = h("div", { class: "row wrap" });
  const runBtn = h("button", { class: "btn primary", type: "button", onClick: () => (running ? stop() : run()) }, icon("play", 14), "Comparar");

  function drawPickers() {
    clear(pickers);
    slots.forEach((s, i) => {
      const p = modelSelect({ value: s.model, onChange: (v) => { s.model = v; } });
      pickers.append(h("div", { class: "row", style: { width: "300px" } }, p.el, slots.length > 2 ? h("button", { class: "icon-btn", type: "button", title: "Remover", "aria-label": "Remover modelo", onClick: () => { slots.splice(i, 1); drawPickers(); } }, icon("x", 14)) : null));
    });
    if (slots.length < 4) pickers.append(h("button", { class: "btn", type: "button", onClick: () => { slots.push({ model: "" }); drawPickers(); } }, icon("plus", 14), "Adicionar modelo"));
  }
  drawPickers();

  root.append(
    h("div", { class: "view-head" }, h("h1", {}, "Comparar modelos"), h("span", { class: "muted small" }, "Envie o mesmo pedido a vários modelos e compare qualidade e velocidade.")),
    h("div", { class: "view-body" },
      h("div", { class: "panel", style: { padding: "16px", marginBottom: "18px" } }, pickers,
        h("div", { style: { marginTop: "14px" } }, field("Pedido", prompt), field("Instruções do sistema", system)),
        h("div", { class: "row wrap", style: { gap: "20px", alignItems: "flex-end" } },
          h("div", { style: { width: "220px" } }, slider({ label: "Temperatura", value: temperature, min: 0, max: 2, step: 0.05, onInput: (v) => { temperature = v; }, format: (v) => v.toFixed(2) })),
          h("div", { class: "field" }, h("label", {}, "Execução"), mode), h("span", { class: "grow" }), runBtn)),
      grid, summary));

  function stop() { ctrls.forEach((c) => c.abort()); }
  async function run() {
    const chosen = slots.filter((s) => s.model);
    if (chosen.length < 2) return toast("Escolha ao menos dois modelos.", "error");
    if (new Set(chosen.map((s) => s.model)).size < chosen.length) return toast("Escolha modelos diferentes.", "error");
    if (!prompt.value.trim()) return toast("Escreva o pedido.", "error");
    running = true; clear(runBtn).append(icon("stop", 14), "Parar"); runBtn.classList.replace("primary", "danger");
    clear(grid); summary.hidden = true; clear(summary);
    const panes = chosen.map((s) => {
      const body = h("div", { class: "md" }), foot = h("div", { class: "pane-foot" }, "Na fila"), status = h("span", { class: "chip" }, "Na fila");
      grid.append(h("div", { class: "panel pane" }, h("div", { class: "pane-head" }, h("b", { class: "grow ellipsis" }, s.model), status), h("div", { class: "pane-body" }, body), foot));
      return { s, body, foot, status, res: { content: "", stats: null, error: "" } };
    });
    ctrls = panes.map(() => new AbortController());
    const one = async (pn, i) => {
      pn.status.textContent = "Gerando"; pn.status.className = "chip accent"; pn.foot.textContent = "Carregando o modelo...";
      const msgs = []; if (system.value.trim()) msgs.push({ role: "system", content: system.value }); msgs.push({ role: "user", content: prompt.value });
      let raf = 0;
      try {
        await stream("/api/chat/stream", { model: pn.s.model, messages: msgs, options: { temperature, num_ctx: 8192 } }, (e) => {
          if (e.type === "delta") { pn.res.content += e.content; if (!raf) raf = requestAnimationFrame(() => { raf = 0; renderMarkdown(pn.res.content, pn.body); }); }
          else if (e.type === "done") pn.res.stats = e.stats; else if (e.type === "error") pn.res.error = e.message;
        }, ctrls[i].signal);
      } catch (e) { if (e.name !== "AbortError") pn.res.error = e.message; }
      renderMarkdown(pn.res.content, pn.body);
      const st = pn.res.stats;
      pn.status.textContent = pn.res.error ? "Erro" : ctrls[i].signal.aborted ? "Interrompido" : "Concluído"; pn.status.className = `chip ${pn.res.error ? "bad" : ctrls[i].signal.aborted ? "" : "ok"}`;
      pn.foot.textContent = pn.res.error || (st ? `${st.tps} tokens/s, ${fmtNum(st.tokens)} tokens, ${st.total_s} s no total` : "");
    };
    if (mode.value === "par") await Promise.all(panes.map(one)); else for (let i = 0; i < panes.length; i++) { if (ctrls[i].signal.aborted) break; await one(panes[i], i); }
    running = false; clear(runBtn).append(icon("play", 14), "Comparar"); runBtn.classList.replace("danger", "primary");
    const done = panes.filter((p) => p.res.stats);
    if (done.length > 1) {
      const fastest = Math.max(...done.map((p) => p.res.stats.tps));
      summary.hidden = false;
      summary.append(h("div", { class: "section" }, h("h2", {}, "Resumo de desempenho"), h("div", { class: "panel" }, h("table", { class: "table" },
        h("thead", {}, h("tr", {}, ["Modelo", "Tokens por segundo", "Tokens gerados", "Tempo total", "Carregamento"].map((t) => h("th", {}, t)))),
        h("tbody", {}, done.map((p) => h("tr", {}, h("td", {}, p.s.model), h("td", { class: "num" }, `${p.res.stats.tps}`, p.res.stats.tps === fastest ? h("span", { class: "chip ok", style: { marginLeft: "8px" } }, "Mais rápido") : null),
          h("td", { class: "num" }, fmtNum(p.res.stats.tokens)), h("td", { class: "num" }, `${p.res.stats.total_s} s`), h("td", { class: "num" }, `${p.res.stats.load_s} s`))))))));
    }
  }
  return {};
}
'''

ASSETS['js/views/library.js'] = r'''import { h, icon, iconBtn, clear, toast, confirmDialog, fmtBytes, fmtGB, fmtDuration, relTime } from "../dom.js";
import { post, get } from "../api.js";
import { state, subscribe, refreshModels } from "../state.js";
import { capChips, emptyState } from "./shared.js";
import { fitLabel } from "../state.js";

const CATS = [["all", "Todas"], ["general", "Geral"], ["code", "Código"], ["vision", "Visão"], ["reasoning", "Raciocínio"], ["embedding", "Embedding"]];

export function mount(root) {
  let catalog = { items: [], online: true, updated_at: 0 }, jobs = [], cat = "all", onlyFit = false, loaded = false, polling = 0;
  const search = h("input", { class: "input", placeholder: "Buscar na biblioteca", "aria-label": "Buscar na biblioteca", onInput: draw });
  const chips = h("div", { class: "row wrap", style: { gap: "6px" } });
  const fitBox = h("input", { type: "checkbox", onChange: (e) => { onlyFit = e.target.checked; draw(); } });
  const manual = h("input", { class: "input", placeholder: "Baixar por nome, ex.: qwen2.5-coder:7b ou hf.co/usuario/repo:Q4_K_M", style: { width: "min(520px, 100%)" }, onKeydown: (e) => { if (e.key === "Enter") startPull(manual.value); } });
  const dlBox = h("div", { class: "section", hidden: true }), source = h("div", { class: "small muted" }), listBox = h("div", { class: "col", style: { gap: "10px" } });
  root.append(h("div", { class: "view-head" }, h("h1", {}, "Biblioteca de modelos"), h("span", { class: "grow" }), iconBtn("refresh", "Atualizar catálogo", () => loadCatalog(true))),
    h("div", { class: "view-body" }, dlBox,
      h("div", { class: "row wrap", style: { marginBottom: "14px" } }, manual, h("button", { class: "btn primary", type: "button", onClick: () => startPull(manual.value) }, icon("download", 14), "Baixar")),
      h("div", { class: "toolbar" }, search, chips, h("label", { class: "switch" }, fitBox, "Somente os que cabem no meu hardware"), h("span", { class: "grow" }), source), listBox));

  async function loadCatalog(force) {
    try { catalog = await get(`/api/catalog${force ? "?refresh=1" : ""}`); loaded = true; if (force) toast(catalog.online ? "Catálogo atualizado." : "Sem conexão: usando catálogo salvo."); } catch (e) { toast(e.message, "error"); }
    draw();
  }
  const installed = () => new Set(state.models.map((m) => m.name));

  async function startPull(name) {
    name = (name || "").trim(); if (!name) return;
    try { await post("/api/pulls/start", { name }); manual.value = ""; toast(`Baixando ${name}`); await pollJobs(); } catch (e) { toast(e.message, "error"); }
  }
  async function control(id, action) { try { await post("/api/pulls/control", { id, action }); await pollJobs(); } catch (e) { toast(e.message, "error"); } }

  async function pollJobs() {
    try {
      const prev = jobs; jobs = (await get("/api/pulls")).jobs;
      if (jobs.some((j) => j.status === "done" && !prev.find((p) => p.id === j.id && p.status === "done"))) { await refreshModels(); }
      drawJobs(); draw();
    } catch { /* ignora falha momentânea */ }
    const active = jobs.some((j) => ["downloading", "queued"].includes(j.status));
    clearTimeout(polling); if (!root.hidden || active) polling = setTimeout(pollJobs, active ? 1000 : 5000);
  }

  function drawJobs() {
    clear(dlBox); dlBox.hidden = !jobs.length; if (!jobs.length) return;
    dlBox.append(h("h2", {}, "Downloads"), h("div", { class: "panel divide" }, jobs.map((j) => {
      const act = ["downloading", "queued"].includes(j.status);
      return h("div", { class: "dl-row" },
        h("div", { style: { minWidth: 0 } }, h("div", { class: "row" }, h("b", {}, j.model), j.status === "done" ? h("span", { class: "chip ok" }, "Concluído") : j.status === "error" ? h("span", { class: "chip bad" }, "Erro") : j.status === "paused" ? h("span", { class: "chip warn" }, "Pausado") : null),
          h("div", { class: "small muted ellipsis" }, j.status === "error" ? j.error : j.text, j.total ? `, ${fmtBytes(j.completed)} de ${fmtBytes(j.total)}` : "", act && j.speed ? `, ${fmtBytes(j.speed)}/s` : "", act && j.eta ? `, faltam ${fmtDuration(j.eta)}` : "")),
        h("div", { class: "row" }, h("span", { class: "num small" }, `${j.percent}%`),
          act ? iconBtn("pause", "Pausar", () => control(j.id, "pause")) : ["paused", "error"].includes(j.status) ? iconBtn("play", "Continuar", () => control(j.id, "resume")) : null,
          iconBtn("x", j.status === "done" ? "Dispensar" : "Cancelar e remover", () => control(j.id, "remove"))),
        h("div", { class: "bar", style: { gridColumn: "1 / -1" } }, h("i", { style: { width: `${j.percent}%` } })));
    })));
  }

  function draw() {
    clear(chips).append(...CATS.map(([k, l]) => h("button", { class: `chip ${cat === k ? "on" : ""}`, type: "button", style: { height: "26px" }, onClick: () => { cat = k; draw(); } }, l)));
    source.textContent = !loaded ? "Carregando catálogo..." : catalog.online ? `Catálogo de ollama.com${catalog.updated_at ? `, atualizado ${relTime(catalog.updated_at * 1000)}` : ""}` : "Sem conexão: mostrando catálogo salvo ou embutido (tamanhos estimados)";
    clear(listBox);
    if (!loaded) return;
    const q = search.value.trim().toLowerCase(), have = installed(), hw = state.hardware;
    const groups = new Map();
    for (const it of catalog.items) {
      if (cat !== "all" && it.category !== cat && !(cat === "vision" && it.caps.includes("vision")) && !(cat === "reasoning" && it.caps.includes("thinking"))) continue;
      if (q && !it.name.toLowerCase().includes(q) && !(it.desc || "").toLowerCase().includes(q)) continue;
      const g = groups.get(it.slug) || { slug: it.slug, desc: it.desc, caps: it.caps, category: it.category, tags: [] }; g.tags.push(it); groups.set(it.slug, g);
    }
    let shown = 0;
    for (const g of [...groups.values()].sort((a, b) => a.slug.localeCompare(b.slug))) {
      const tags = g.tags.sort((a, b) => a.size_gb - b.size_gb).filter((t) => !onlyFit || fitLabel(t.size_gb * 1.15, hw).kind !== "bad");
      if (!tags.length) continue; shown++;
      listBox.append(h("div", { class: "panel lib-row" }, h("div", { class: "row wrap" }, h("h4", {}, g.slug), ...capChips(g.caps)), h("div", { class: "muted small", style: { marginTop: "2px" } }, g.desc),
        h("div", { class: "lib-tags" }, tags.map((t) => {
          const f = fitLabel(t.size_gb * 1.15, hw), job = jobs.find((j) => j.model === t.name && ["downloading", "queued"].includes(j.status));
          const isHave = have.has(t.name) || (t.tag === "latest" && have.has(`${t.slug}:latest`));
          return h("button", { type: "button", class: `tag-btn ${isHave ? "have" : f.kind === "ok" ? "fit-ok" : f.kind === "bad" ? "fit-no" : ""}`, disabled: isHave || !!job,
            title: isHave ? "Já instalado" : `${f.text}. Tamanho estimado.`, onClick: () => confirmPull(t, f) }, isHave ? icon("check", 12) : null, t.tag, h("span", { class: "muted", style: isHave ? { color: "inherit" } : {} }, `~${fmtGB(t.size_gb)}`));
        }))));
    }
    if (!shown) listBox.append(emptyState("Nenhum modelo encontrado", "Tente outra busca ou desmarque o filtro de hardware."));
  }

  async function confirmPull(t, f) {
    if (f.kind === "bad" && !(await confirmDialog("Modelo pesado para este computador", `${t.name} (cerca de ${fmtGB(t.size_gb)}) provavelmente não roda bem no seu hardware. Baixar mesmo assim?`, { confirm: "Baixar mesmo assim" }))) return;
    startPull(t.name);
  }

  subscribe(() => { if (loaded && !root.hidden) draw(); });
  drawJobs(); draw();
  return { onShow() { if (!loaded) loadCatalog(false); pollJobs(); } };
}
'''

ASSETS['js/views/models.js'] = r'''import { h, icon, iconBtn, clear, toast, dialog, confirmDialog, promptDialog, menu, field, fmtBytes, fmtNum, fmtGB, relTime } from "../dom.js";
import { post } from "../api.js";
import { state, subscribe, refreshModels, refreshHealth, estimateMemory, fitLabel, findModel } from "../state.js";
import { go } from "../router.js";
import { capChips, emptyState, slider, ctxOptions } from "./shared.js";

const FILTERS = [["all", "Todos"], ["fav", "Favoritos"], ["code", "Código"], ["vision", "Visão"], ["reasoning", "Raciocínio"], ["embedding", "Embedding"]];

export function mount(root) {
  let filter = "all", sort = "name", selected = new Set();
  const search = h("input", { class: "input", placeholder: "Buscar modelo", "aria-label": "Buscar modelo", onInput: draw });
  const chips = h("div", { class: "row wrap", style: { gap: "6px" } });
  const sortSel = h("select", { class: "input", style: { width: "175px" }, onChange: (e) => { sort = e.target.value; draw(); } }, [["name", "Ordenar por nome"], ["size", "Maior primeiro"], ["recent", "Mais recentes"]].map(([v, l]) => h("option", { value: v }, l)));
  const selBar = h("div", { class: "sel-bar", hidden: true });
  const body = h("div", { class: "panel" });
  const head = h("div", { class: "view-head" }, h("h1", {}, "Modelos instalados"), h("span", { class: "grow" }),
    h("button", { class: "btn", type: "button", onClick: () => importDialog() }, icon("upload", 14), "Importar"),
    h("button", { class: "btn", type: "button", onClick: () => modelfileDialog() }, icon("plus", 14), "Criar com Modelfile"),
    iconBtn("refresh", "Atualizar lista", async () => { await refreshModels(); toast("Lista atualizada."); }));
  root.append(head, h("div", { class: "view-body" }, h("div", { class: "toolbar" }, search, chips, h("span", { class: "grow" }), sortSel), selBar, body));

  const matches = (m) => {
    if (filter === "fav" && !m.favorite) return false;
    if (["code", "vision", "reasoning", "embedding"].includes(filter) && m.category !== filter && !(filter === "vision" && m.capabilities.includes("vision")) && !(filter === "reasoning" && m.capabilities.includes("thinking"))) return false;
    const q = search.value.trim().toLowerCase();
    return !q || m.name.toLowerCase().includes(q) || (m.family || "").toLowerCase().includes(q);
  };

  function draw() {
    clear(chips).append(...FILTERS.map(([k, l]) => h("button", { class: `chip ${filter === k ? "on" : ""}`, type: "button", style: { height: "26px" }, onClick: () => { filter = k; draw(); } }, l)));
    let list = state.models.filter(matches);
    list.sort((a, b) => sort === "size" ? b.size - a.size : sort === "recent" ? Date.parse(b.modified_at) - Date.parse(a.modified_at) : a.name.localeCompare(b.name));
    selected = new Set([...selected].filter((n) => state.models.some((m) => m.name === n)));
    selBar.hidden = !selected.size; clear(selBar);
    if (selected.size) selBar.append(h("b", {}, `${selected.size} selecionado${selected.size > 1 ? "s" : ""}`), h("span", { class: "grow" }),
      h("button", { class: "btn sm", type: "button", onClick: () => exportDialog([...selected]) }, "Exportar"), h("button", { class: "btn sm danger", type: "button", onClick: () => deleteDialog([...selected]) }, "Excluir"),
      h("button", { class: "btn sm ghost", type: "button", onClick: () => { selected.clear(); draw(); } }, "Limpar seleção"));
    clear(body);
    if (state.modelsError) return body.append(emptyState("Não foi possível listar os modelos", state.modelsError, h("button", { class: "btn", type: "button", onClick: () => refreshModels() }, "Tentar de novo")));
    if (!state.models.length) return body.append(emptyState("Nenhum modelo instalado", "Baixe um modelo da biblioteca ou importe um arquivo GGUF.", h("button", { class: "btn primary", type: "button", onClick: () => go("library") }, "Abrir biblioteca")));
    if (!list.length) return body.append(emptyState("Nada encontrado", "Ajuste a busca ou o filtro."));
    const all = h("input", { type: "checkbox", "aria-label": "Selecionar todos", checked: list.every((m) => selected.has(m.name)), onChange: (e) => { list.forEach((m) => (e.target.checked ? selected.add(m.name) : selected.delete(m.name))); draw(); } });
    body.append(h("div", { style: { overflow: "auto" } }, h("table", { class: "table" },
      h("thead", {}, h("tr", {}, h("th", { style: { width: "34px" } }, all), h("th", { style: { width: "34px" } }), ["Modelo", "Tamanho", "Contexto", "Estado", ""].map((t) => h("th", {}, t)))),
      h("tbody", {}, list.map(row)))));
  }

  function row(m) {
    const loaded = m.loaded;
    return h("tr", {},
      h("td", {}, h("input", { type: "checkbox", "aria-label": `Selecionar ${m.name}`, checked: selected.has(m.name), onChange: (e) => { e.target.checked ? selected.add(m.name) : selected.delete(m.name); draw(); } })),
      h("td", {}, h("button", { class: `icon-btn sm star ${m.favorite ? "on" : ""}`, type: "button", title: m.favorite ? "Remover dos favoritos" : "Favoritar", "aria-label": "Favoritar", onClick: async () => { try { await post("/api/models/favorite", { name: m.name }); await refreshModels(); } catch (e) { toast(e.message, "error"); } } }, icon("star", 15))),
      h("td", {}, h("div", { class: "name-cell" }, h("div", { style: { minWidth: 0 } }, h("div", { class: "row wrap", style: { gap: "6px" } }, h("b", {}, m.name), ...capChips(m.capabilities)),
        h("div", { class: "muted small" }, [m.family, m.parameter_size, m.quantization].filter(Boolean).join(", ") || "sem detalhes")))),
      h("td", { class: "num" }, fmtBytes(m.size)),
      h("td", { class: "num" }, m.context_length ? `${fmtNum(m.context_length / 1024)}k` : "n/d"),
      h("td", {}, loaded ? h("span", { class: "chip ok", title: loaded.size_vram ? `${fmtBytes(loaded.size_vram)} na GPU` : "" }, "Na memória, ", fmtBytes(loaded.size)) : h("span", { class: "muted small" }, "Em disco")),
      h("td", { class: "actions" },
        !m.capabilities.includes("embedding") ? h("button", { class: "btn sm", type: "button", onClick: () => go("chat", { model: m.name }) }, "Conversar") : null, " ",
        iconBtn("more", "Mais ações", (e) => menu(e.currentTarget, [
          loaded ? { label: "Descarregar da memória", icon: "eject", onClick: () => act(() => post("/api/models/unload", { name: m.name }), "Modelo descarregado.") } : { label: "Carregar na memória", icon: "bolt", onClick: () => act(() => post("/api/models/load", { name: m.name }), "Modelo carregado.") },
          { label: "Detalhes", icon: "info", onClick: () => detailsDialog(m) }, { label: "Criar variante ajustada", icon: "system", onClick: () => tuneDialog(m) }, "-",
          { label: "Duplicar", icon: "copy", onClick: () => nameDialog("Duplicar modelo", "Novo nome", `${m.name.split(":")[0]}-copia`, (n) => post("/api/models/copy", { source: m.name, destination: n })) },
          { label: "Renomear", icon: "edit", onClick: () => nameDialog("Renomear modelo", "Novo nome", m.name, (n) => post("/api/models/rename", { old_name: m.name, new_name: n })) },
          { label: "Exportar em ZIP", icon: "download", onClick: () => exportDialog([m.name]) }, "-", { label: "Excluir", icon: "trash", danger: true, onClick: () => deleteDialog([m.name]) }]))));
  }

  async function act(fn, okMsg) { try { await fn(); if (okMsg) toast(okMsg); await refreshModels(); await refreshHealth(); } catch (e) { toast(e.message, "error"); } }
  async function nameDialog(title, label, value, fn) {
    const n = await promptDialog(title, label, value); if (!n) return;
    await act(() => fn(n), "Pronto.");
  }
  async function deleteDialog(names) {
    const ok = await confirmDialog(names.length > 1 ? `Excluir ${names.length} modelos` : "Excluir modelo", names.length > 1 ? `Os arquivos de ${names.join(", ")} serão apagados do disco.` : `${names[0]} será apagado do disco. Você poderá baixá-lo de novo depois.`, { confirm: "Excluir", danger: true });
    if (!ok) return;
    try { const r = await post("/api/models/delete", { names }); if (r.errors?.length) toast(r.errors.join("; "), "error"); else toast("Excluído."); selected.clear(); await refreshModels(); } catch (e) { toast(e.message, "error"); }
  }
  async function exportDialog(names) {
    const dir = h("input", { class: "input", value: state.exportDir });
    const r = await dialog({ title: names.length > 1 ? `Exportar ${names.length} modelos` : `Exportar ${names[0]}`,
      body: [field("Pasta de destino", dir, "Cada modelo vira um arquivo ZIP que pode ser importado em outro computador."), h("p", { class: "muted small" }, "Modelos grandes levam alguns minutos para copiar.")],
      actions: [{ label: "Cancelar", value: null }, { label: "Exportar", kind: "primary", value: "go" }] });
    if (r !== "go") return;
    try { toast("Exportando..."); const res = await post("/api/models/export", { names, dest_dir: dir.value }); res.errors?.length ? toast(res.errors.join("; "), "error") : toast(`Exportado em ${res.paths[0]}${res.paths.length > 1 ? " e outros" : ""}.`); } catch (e) { toast(e.message, "error"); }
  }
  async function importDialog() {
    const path = h("input", { class: "input", placeholder: "C:\\modelos\\arquivo.gguf ou .zip exportado" }), name = h("input", { class: "input", placeholder: "Opcional" });
    const r = await dialog({ title: "Importar modelo", body: [field("Caminho do arquivo", path, "Aceita .gguf ou um .zip exportado por este painel."), field("Nome do modelo", name)], actions: [{ label: "Cancelar", value: null }, { label: "Importar", kind: "primary", value: "go" }] });
    if (r !== "go") return;
    try { toast("Importando, isso pode demorar..."); const res = await post("/api/models/import", { file_path: path.value, custom_name: name.value }); toast(`Importado: ${res.name}`); await refreshModels(); } catch (e) { toast(e.message, "error"); }
  }
  async function modelfileDialog() {
    const name = h("input", { class: "input", placeholder: "meu-assistente" });
    const mf = h("textarea", { class: "input mono", rows: 10 }); mf.value = 'FROM llama3.2\nPARAMETER temperature 0.4\nPARAMETER num_ctx 8192\nSYSTEM """\nVocê é um assistente técnico e objetivo.\n"""';
    const r = await dialog({ title: "Criar modelo com Modelfile", wide: true, body: [field("Nome", name), field("Modelfile", mf, "Suporta FROM, SYSTEM, TEMPLATE e PARAMETER.")], actions: [{ label: "Cancelar", value: null }, { label: "Criar", kind: "primary", value: "go" }] });
    if (r !== "go") return;
    try { toast("Criando..."); const res = await post("/api/models/create", { name: name.value, modelfile: mf.value }); toast(`Criado: ${res.name}`); await refreshModels(); } catch (e) { toast(e.message, "error"); }
  }
  async function detailsDialog(m) {
    let d; try { d = await post("/api/models/show", { name: m.name }); } catch (e) { return toast(e.message, "error"); }
    const kv = [["Família", d.details.family], ["Parâmetros", d.details.parameter_size], ["Quantização", d.details.quantization_level], ["Formato", d.details.format], ["Tamanho em disco", fmtBytes(m.size)], ["Modificado", m.modified_at ? relTime(Date.parse(m.modified_at)) : ""], ["Digest", m.digest]].filter(([, v]) => v);
    const pre = (t) => h("pre", { class: "tool-out", style: { border: "1px solid var(--line)", borderRadius: "6px", maxHeight: "180px" } }, t);
    dialog({ title: m.name, wide: true, body: [h("div", { class: "row wrap", style: { marginBottom: "10px" } }, ...capChips(d.capabilities)),
      h("dl", { class: "kv" }, kv.flatMap(([k, v]) => [h("dt", {}, k), h("dd", {}, v)])),
      d.parameters ? [h("h4", {}, "Parâmetros padrão"), pre(d.parameters)] : null, d.system ? [h("h4", {}, "Instrução do sistema"), pre(d.system)] : null,
      d.template ? [h("h4", {}, "Template"), pre(d.template)] : null, d.modelfile ? [h("h4", {}, "Modelfile"), pre(d.modelfile)] : null], actions: [{ label: "Fechar", value: true }] });
  }
  async function tuneDialog(m) {
    const name = h("input", { class: "input", value: `${m.name.split(":")[0]}-custom` });
    let ctx = 8192, temp = null;
    const ctxSel = h("select", { class: "input", onChange: (e) => { ctx = +e.target.value; upd(); } }, ctxOptions(ctx));
    const gpu = h("select", { class: "input" }, [["", "Automático (recomendado)"], ["99", "Tudo na GPU"], ["0", "Somente CPU"]].map(([v, l]) => h("option", { value: v }, l)));
    const sys = h("textarea", { class: "input", rows: 3, placeholder: "Instrução do sistema embutida no modelo (opcional)" });
    const mem = h("div", { class: "notice info" });
    function upd() {
      const e = estimateMemory(m, ctx), f = fitLabel(e.total, state.hardware);
      clear(mem).append(icon("info", 16), h("div", {}, h("b", {}, `Memória estimada: ${fmtGB(e.total)}`), h("div", { class: "small" }, `Pesos ${fmtGB(e.weights)} mais contexto ${fmtGB(e.kv)}. ${f.text ? "Para o seu hardware: " + f.text.toLowerCase() + "." : ""}`)));
    }
    upd();
    const r = await dialog({ title: `Criar variante de ${m.name}`, body: [field("Nome da variante", name), field("Janela de contexto", ctxSel), field("Uso da GPU", gpu, "No modo automático o Ollama decide quantas camadas vão para a GPU."), field("Instrução do sistema", sys), slider({ label: "Temperatura padrão", value: 0.7, min: 0, max: 2, step: 0.05, onInput: (v) => { temp = v; }, format: (v) => v.toFixed(2) }), mem], actions: [{ label: "Cancelar", value: null }, { label: "Criar variante", kind: "primary", value: "go" }] });
    if (r !== "go") return;
    const parameters = { num_ctx: ctx }; if (gpu.value !== "") parameters.num_gpu = +gpu.value; if (temp !== null) parameters.temperature = temp;
    try { toast("Criando variante..."); const res = await post("/api/models/create", { name: name.value, base: m.name, system: sys.value, parameters }); toast(`Criado: ${res.name}`); await refreshModels(); } catch (e) { toast(e.message, "error"); }
  }

  let sig = "";
  subscribe(() => { const s = JSON.stringify(state.models.map((m) => [m.name, !!m.loaded, m.favorite, m.size])) + (state.modelsError || ""); if (s !== sig) { sig = s; draw(); } });
  draw();
  return { onShow() { refreshModels(); } };
}
'''

ASSETS['js/views/shared.js'] = r'''// Componentes reutilizados entre telas.
import { h, icon, fmtBytes } from "../dom.js";
import { state, subscribe, chatModels } from "../state.js";

const CAP_META = { vision: ["eye", "Visão"], tools: ["tools", "Ferramentas"], thinking: ["bulb", "Raciocínio"], embedding: ["cpu", "Embedding"] };

export function capChips(caps = []) {
  return caps.filter((c) => CAP_META[c]).map((c) => h("span", { class: "chip", title: CAP_META[c][1] }, icon(CAP_META[c][0], 12), CAP_META[c][1]));
}

/** Seletor de modelo que se atualiza sozinho quando a lista de modelos muda. */
export function modelSelect({ value = "", onChange, filter = chatModels, placeholder = "Escolha um modelo", cls = "" } = {}) {
  const el = h("select", { class: `input ${cls}`, "aria-label": "Modelo" });
  let current = value, sig = "", seen = false, unsub = () => {};
  const fill = (force = false) => {
    const list = filter();
    const s2 = JSON.stringify(list.map((m) => [m.name, m.favorite, m.size])) + current;
    if (!force && s2 === sig) return;
    sig = s2;
    while (el.firstChild) el.removeChild(el.firstChild);
    if (!list.length) { el.append(h("option", { value: "" }, "Nenhum modelo disponível")); el.value = ""; return; }
    if (!current || !list.some((m) => m.name === current)) el.append(h("option", { value: "" }, placeholder));
    const opt = (m) => h("option", { value: m.name }, `${m.name} (${fmtBytes(m.size)})`);
    const favs = list.filter((m) => m.favorite), rest = list.filter((m) => !m.favorite);
    if (favs.length) el.append(h("optgroup", { label: "Favoritos" }, favs.map(opt)));
    el.append(h("optgroup", { label: favs.length ? "Outros modelos" : "Modelos instalados" }, rest.map(opt)));
    el.value = list.some((m) => m.name === current) ? current : "";
  };
  fill();
  el.addEventListener("change", () => { current = el.value; sig = ""; onChange?.(current); });
  unsub = subscribe(() => {
    if (!el.isConnected && seen) { unsub(); return; }
    seen = seen || el.isConnected;
    const was = el.value; fill(); if (was !== el.value && !current) onChange?.(el.value);
  });
  return { el, set(v) { current = v; fill(true); }, get: () => current };
}

export function emptyState(title, text, ...actions) {
  return h("div", { class: "empty" }, h("strong", {}, title), h("div", {}, text), actions.length ? h("div", { class: "row", style: { justifyContent: "center", marginTop: "14px" } }, actions) : null);
}

export function slider({ label, value, min, max, step, onInput, format = (v) => v, hint }) {
  const out = h("span", { class: "muted num" }, format(value));
  const input = h("input", { type: "range", min, max, step, value });
  input.addEventListener("input", () => { const v = parseFloat(input.value); out.textContent = format(v); onInput(v); });
  return h("div", { class: "field" }, h("div", { class: "lab" }, h("span", {}, label), out), input, hint ? h("div", { class: "hint" }, hint) : null);
}

export function ctxOptions(selected) {
  return [2048, 4096, 8192, 16384, 32768, 65536, 131072].map((n) => h("option", { value: n, selected: n === Number(selected) }, `${n >= 1024 ? n / 1024 + "k" : n} tokens`));
}

export const SYSTEM_PRESETS = {
  "": "",
  "Assistente objetivo": "Você é um assistente direto e preciso. Responda no idioma do usuário, vá ao ponto e só detalhe quando for pedido.",
  "Programador sênior": "Você é um engenheiro de software sênior. Dê soluções corretas e testáveis, explique decisões de forma breve, aponte riscos e prefira código simples e legível.",
  "Professor paciente": "Você é um professor paciente. Explique passo a passo com exemplos simples, confira se o conceito ficou claro e adapte o nível ao aluno.",
  "Tradutor": "Você é um tradutor profissional. Traduza preservando tom e sentido. Se houver ambiguidade, ofereça a alternativa mais provável e comente em uma linha.",
  "Revisor de texto": "Você é um revisor de texto. Corrija gramática, clareza e estilo mantendo a voz do autor. Mostre a versão revisada e liste as principais mudanças.",
  "Analista de dados": "Você é um analista de dados. Estruture o raciocínio, mostre cálculos relevantes, explicite premissas e limitações e sugira como validar os resultados.",
};
'''

ASSETS['js/views/system.js'] = r'''import { h, icon, clear, toast, confirmDialog, field, fmtGB } from "../dom.js";
import { post, get } from "../api.js";
import { state, refreshHealth, bootstrap } from "./../state.js";

export function mount(root) {
  const body = h("div", { class: "view-body" });
  root.append(h("div", { class: "view-head" }, h("h1", {}, "Sistema"), h("span", { class: "grow" }), h("button", { class: "btn", type: "button", onClick: () => load() }, icon("refresh", 14), "Atualizar")), body);

  async function load() {
    let s; try { s = await get("/api/system"); } catch (e) { return toast(e.message, "error"); }
    const hw = s.hardware;
    clear(body);
    const card = (l, v, sub) => h("div", { class: "panel hw" }, h("div", { class: "l" }, l), h("div", { class: "v" }, v), sub ? h("div", { class: "muted small" }, sub) : null);
    body.append(
      h("div", { class: "section" }, h("h2", {}, "Hardware"), h("p", {}, "Usado para estimar quais modelos cabem no seu computador."),
        h("div", { class: "hw-grid" }, card("Processador", hw.cpu_name, `${hw.cpu_cores} threads`), card("Placa de vídeo", hw.gpu_name, hw.has_gpu ? `${fmtGB(hw.vram_total_gb)} de VRAM, ${fmtGB(hw.vram_free_gb)} livres` : "Nenhuma GPU detectada"),
          card("Memória RAM", fmtGB(hw.ram_total_gb), `${fmtGB(hw.ram_free_gb)} livres`), ...s.audit.disks.map((d) => card(`Disco dos modelos`, `${fmtGB(d.free_gb)} livres`, `de ${fmtGB(d.total_gb)}, ${d.path}`)))),
      ollamaSection(s), toolsSection(s), devSection(s), offlineSection(), securitySection(s));
  }

  function ollamaSection(s) {
    const dir = h("input", { class: "input", value: s.models_dir });
    return h("div", { class: "section" }, h("h2", {}, "Ollama"), h("p", {}, "Servidor local que executa os modelos."),
      h("div", { class: "panel", style: { padding: "16px" } },
        h("dl", { class: "kv", style: { marginBottom: "14px" } }, h("dt", {}, "Estado"), h("dd", {}, h("span", { class: `chip ${s.ollama.online ? "ok" : "bad"}` }, s.ollama.online ? `Conectado, versão ${s.ollama.version}` : "Offline")), h("dt", {}, "Endereço"), h("dd", {}, s.ollama.host)),
        field("Pasta dos modelos", h("div", { class: "row" }, dir, h("button", { class: "btn", type: "button", onClick: async () => { try { const r = await post("/api/config/models-dir", { models_dir: dir.value }); toast("Pasta salva. Reinicie o Ollama para aplicar."); dir.value = r.models_dir; } catch (e) { toast(e.message, "error"); } } }, "Salvar")), "A alteração só vale depois de reiniciar o Ollama. Modelos já baixados não são movidos."),
        h("button", { class: "btn", type: "button", onClick: async () => { if (!(await confirmDialog("Reiniciar o Ollama", "Modelos carregados serão descarregados e downloads em andamento serão interrompidos.", { confirm: "Reiniciar" }))) return; toast("Reiniciando..."); try { const r = await post("/api/ollama/restart"); toast(r.message, r.ok ? "info" : "error"); await refreshHealth(); } catch (e) { toast(e.message, "error"); } } }, icon("refresh", 14), "Reiniciar Ollama")));
  }
  function toolsSection(s) {
    const names = { ollama: "Ollama", git: "Git", python: "Python", node: "Node.js", vscode: "VS Code", aider: "Aider", nvidia_smi: "nvidia-smi" };
    return h("div", { class: "section" }, h("h2", {}, "Ferramentas instaladas"), h("p", {}, "Os agentes usam estas ferramentas para executar e testar código."),
      h("div", { class: "panel divide" }, Object.entries(s.audit.tools).map(([k, v]) => h("div", { class: "list-row" }, h("b", { style: { width: "110px" } }, names[k] || k), h("span", { class: `chip ${v.installed ? "ok" : ""}` }, v.installed ? "Instalado" : "Não encontrado"), h("span", { class: "muted small ellipsis grow" }, v.path)))));
  }
  function devSection(s) {
    return h("div", { class: "section" }, h("h2", {}, "Integração com editores"), h("p", {}, "Gera a configuração do Continue.dev com os modelos instalados."),
      h("div", { class: "panel", style: { padding: "16px" } }, h("div", { class: "row wrap" }, h("button", { class: "btn", type: "button", onClick: async () => { try { const r = await post("/api/system/sync-continue"); toast(`Continue.dev configurado com ${r.count} modelos (autocompletar: ${r.autocomplete}).`); } catch (e) { toast(e.message, "error"); } } }, "Sincronizar Continue.dev"),
        h("span", { class: "muted small" }, s.audit.continue_configured ? `Já existe ${s.audit.continue_path}. Será substituído.` : s.audit.continue_path))));
  }
  function offlineSection() {
    const dest = h("input", { class: "input", placeholder: "Pasta de destino dos pacotes" }), pk = h("input", { class: "input", placeholder: "requests pytest fastapi" }), out = h("pre", { class: "tool-out", hidden: true, style: { borderRadius: "6px", border: "1px solid var(--line)" } });
    return h("div", { class: "section" }, h("h2", {}, "Kit offline para Python"), h("p", {}, "Baixe pacotes enquanto houver internet para instalar depois sem conexão."),
      h("div", { class: "panel", style: { padding: "16px" } }, field("Pasta de destino", dest), field("Pacotes", pk, "Separe por espaço. Aceita versões, como requests==2.32.3."),
        h("button", { class: "btn", type: "button", onClick: async (e) => { e.currentTarget.disabled = true; out.hidden = true; try { const r = await post("/api/system/pip-download", { dest_dir: dest.value, packages: pk.value }); out.hidden = false; out.textContent = r.output; toast(r.ok ? `Pacotes salvos em ${r.dest_dir}` : "O pip terminou com erro.", r.ok ? "info" : "error"); } catch (err) { toast(err.message, "error"); } e.currentTarget.disabled = false; } }, icon("download", 14), "Baixar pacotes"), out));
  }
  function securitySection(s) {
    const items = ["O painel só aceita conexões deste computador e exige um token novo a cada inicialização.", "Páginas de outros sites não conseguem controlar o painel (Host, Origin e tipo de conteúdo são verificados).",
      "Agentes ficam presos à pasta do projeto. Escritas e comandos pedem sua aprovação, e comandos perigosos são bloqueados sempre.", "O conteúdo gerado pelos modelos é exibido como texto, nunca executado como HTML."];
    return h("div", { class: "section" }, h("h2", {}, "Segurança e dados"), h("div", { class: "panel", style: { padding: "16px" } }, h("ul", { style: { margin: "0 0 12px", paddingLeft: "18px" } }, items.map((t) => h("li", {}, t))), h("div", { class: "muted small" }, `Conversas e configurações ficam em ${s.data_dir}`)));
  }
  return { onShow() { load(); } };
}
'''


def main() -> None:
    global PORT, OLLAMA_HOST
    ap = argparse.ArgumentParser(description=APP_NAME)
    ap.add_argument("--port", type=int, default=PORT)
    ap.add_argument("--ollama", default="", help="URL do Ollama (padrão: OLLAMA_HOST ou http://127.0.0.1:11434)")
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--no-start-ollama", action="store_true", help="não iniciar o Ollama automaticamente")
    args = ap.parse_args()
    PORT = args.port
    if args.ollama:
        OLLAMA_HOST = _normalize_host(args.ollama)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    (DATA_DIR / "store").mkdir(parents=True, exist_ok=True)
    apply_persisted_models_dir()
    url = f"http://127.0.0.1:{PORT}"
    try:
        server = ReusableServer(("127.0.0.1", PORT), Handler)
    except OSError as e:
        log(f"Não foi possível abrir a porta {PORT}: {e}. Use --port para escolher outra.")
        sys.exit(1)
    log(f"{APP_NAME} {APP_VERSION} em {url}  (Ollama: {OLLAMA_HOST})")
    log("Acesso restrito a este computador, com token de sessão por execução. Ctrl+C para sair.")
    if not args.no_start_ollama:
        threading.Thread(target=_autostart_ollama, daemon=True).start()
    if not args.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        log("Encerrando...")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()

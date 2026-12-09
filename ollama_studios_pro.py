import http.server
import json
import os
import platform
import re
import secrets
import shutil
import socketserver
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import webbrowser
import zipfile
from pathlib import Path

OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")
PORT = int(os.environ.get("OLLAMA_STUDIO_PORT", "8765"))
MAX_JSON_BODY_BYTES = 32 * 1024 * 1024  # 32 MB (suporta imagens base64 no chat)

# Token CSRF por sessão para proteger rotas mutantes contra requisições de origens externas
SESSION_TOKEN = secrets.token_urlsafe(32)

# Estado global em memória para acompanhar downloads em tempo real (com suporte a pausar/continuar/remover)
PULL_JOBS: dict[str, dict] = {}
PULL_LOCK = threading.Lock()
CONFIG_FILE = Path(__file__).resolve().parent / "ollama_studio_config.json"
LIBRARY_CACHE_FILE = Path(__file__).resolve().parent / "ollama_library_cache.json"
LIBRARY_CACHE_TTL_SECONDS = 3600
LIBRARY_SYNC_LOCK = threading.Lock()

MODEL_NAME_RE = re.compile(r"^[a-zA-Z0-9._:/-]+$")


def normalize_backslashes(path_str: str) -> str:
    """Normaliza sequências de barras invertidas duplicadas para uma única barra invertida."""
    if not path_str:
        return ""
    return re.sub(r"\\{2,}", r"\\", path_str.strip())


def format_clean_path(path_like: str | Path) -> str:
    """Resolve caminhos de forma segura e remove barras invertidas duplicadas."""
    raw = str(path_like or "").strip().strip('"')
    if not raw:
        return ""
    normalized_raw = normalize_backslashes(raw)
    try:
        target = Path(normalized_raw).expanduser()
        resolved = os.path.normpath(str(target.resolve()))
    except Exception:
        resolved = os.path.normpath(normalized_raw)
    return normalize_backslashes(resolved)


def validate_model_name(name: str) -> str:
    """Valida e normaliza um nome de modelo Ollama, prevenindo caracteres inseguros ou path traversal."""
    clean = normalize_model_name(name)
    if not clean or len(clean) > 160:
        raise ValueError("Nome de modelo inválido.")
    if ".." in clean or clean.startswith("/") or clean.startswith(":"):
        raise ValueError("Nome de modelo contém sequência inválida.")
    if not MODEL_NAME_RE.match(clean):
        raise ValueError("Nome de modelo contém caracteres não permitidos.")
    return clean


def load_studio_config() -> dict:
    """Carrega configurações persistidas do Ollama Studio."""
    if CONFIG_FILE.exists():
        try:
            data = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except Exception:
            pass
    return {}


def save_studio_config(cfg: dict) -> None:
    """Salva configurações persistidas do Ollama Studio em disco de forma atômica."""
    tmp_path = CONFIG_FILE.with_suffix(".tmp")
    tmp_path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp_path.replace(CONFIG_FILE)


def get_favorites_list() -> list[str]:
    """Retorna a lista de modelos marcados como favoritos."""
    cfg = load_studio_config()
    favs = cfg.get("favorites", [])
    if not isinstance(favs, list):
        return []
    seen = set()
    clean = []
    for item in favs:
        norm = normalize_model_name(str(item))
        if norm and norm not in seen:
            seen.add(norm)
            clean.append(norm)
    return clean


def save_favorites_list(favs: list[str]) -> list[str]:
    """Salva e retorna a lista normalizada de favoritos."""
    seen = set()
    clean = []
    for item in favs:
        norm = normalize_model_name(str(item))
        if norm and norm not in seen:
            seen.add(norm)
            clean.append(norm)
    cfg = load_studio_config()
    cfg["favorites"] = clean
    save_studio_config(cfg)
    return clean


def toggle_favorite_model(name: str, force_state: bool | None = None) -> tuple[bool, list[str]]:
    """Alterna ou define o status de favorito de um modelo."""
    norm = normalize_model_name(name)
    if not norm:
        return False, get_favorites_list()
    favs = get_favorites_list()
    exists = norm in favs
    target_state = (not exists) if force_state is None else bool(force_state)
    if target_state and not exists:
        favs.append(norm)
    elif not target_state and exists:
        favs = [f for f in favs if f != norm]
    saved = save_favorites_list(favs)
    return (norm in saved), saved


def sync_favorite_on_model_change(old_name: str, new_name: str, keep_old: bool = False) -> list[str]:
    """Mantém o modelo nos favoritos quando ele é renomeado ou ajustado/editado."""
    old_norm = normalize_model_name(old_name)
    new_norm = normalize_model_name(new_name)
    favs = get_favorites_list()
    if old_norm in favs:
        updated = []
        for f in favs:
            if f == old_norm:
                if keep_old:
                    updated.append(old_norm)
                if new_norm and new_norm not in updated:
                    updated.append(new_norm)
            else:
                if f not in updated:
                    updated.append(f)
        return save_favorites_list(updated)
    return favs


def apply_persisted_models_dir() -> None:
    """Aplica o diretório de modelos salvo na configuração ao ambiente."""
    cfg = load_studio_config()
    custom_dir = format_clean_path(cfg.get("models_dir") or "")
    if custom_dir:
        os.environ["OLLAMA_MODELS"] = custom_dir


def set_models_directory(new_dir: str) -> str:
    """Define e persiste o diretório de modelos do Ollama com barras normalizadas."""
    cleaned = normalize_backslashes(str(new_dir or "").strip().strip('"'))
    if not cleaned:
        raise ValueError("Caminho inválido.")
    target = Path(cleaned).expanduser()
    target.mkdir(parents=True, exist_ok=True)
    resolved = format_clean_path(target)

    os.environ["OLLAMA_MODELS"] = resolved
    if os.name == "nt":
        try:
            subprocess.run(
                ["setx", "OLLAMA_MODELS", resolved],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=5,
            )
        except Exception:
            pass

    cfg = load_studio_config()
    cfg["models_dir"] = resolved
    save_studio_config(cfg)
    return resolved


def restart_ollama_service() -> dict:
    """Reinicia apenas o processo do Ollama de forma segura (sem matar este servidor)."""
    env = os.environ.copy()
    models_dir = format_clean_path(os.environ.get("OLLAMA_MODELS", ""))
    if models_dir:
        env["OLLAMA_MODELS"] = models_dir

    if os.name == "nt":
        kill_cmd = (
            "Get-Process -Name 'ollama' -ErrorAction SilentlyContinue | "
            "Stop-Process -Force -ErrorAction SilentlyContinue"
        )
        subprocess.run(
            ["powershell", "-NoProfile", "-Command", kill_cmd],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=10,
        )
        creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(subprocess, "DETACHED_PROCESS", 0)
        subprocess.Popen(
            ["ollama", "serve"],
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            stdin=subprocess.DEVNULL,
            creationflags=creation_flags,
        )
    else:
        # Usa -x para encerrar apenas o binário 'ollama' e não scripts Python com 'ollama' no nome
        subprocess.run(["pkill", "-x", "ollama"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=8)
        subprocess.Popen(
            ["ollama", "serve"],
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
        )

    for _ in range(15):
        time.sleep(0.5)
        code, _ = ollama_request("GET", "/api/tags", timeout=5)
        if code < 400:
            return {
                "ok": True,
                "message": "Ollama reiniciado.",
                "models_dir": format_clean_path(get_ollama_models_dir()),
            }

    return {
        "ok": True,
        "message": "Reinício iniciado.",
        "models_dir": format_clean_path(get_ollama_models_dir()),
    }


def detect_hardware_specs() -> dict:
    """Detecta automaticamente GPU, VRAM e RAM do sistema sem dependências externas."""
    gpu_name = "CPU"
    vram_total_gb = 0.0
    vram_free_gb = 0.0
    has_nvidia = False

    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.free", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=3,
        ).strip()
        if out:
            lines = [line.strip() for line in out.splitlines() if line.strip()]
            first = lines[0].split(",")
            if len(first) >= 3:
                gpu_name = first[0].strip()
                vram_total_gb = round(float(first[1].strip()) / 1024.0, 2)
                vram_free_gb = round(float(first[2].strip()) / 1024.0, 2)
                has_nvidia = True
    except Exception:
        pass

    if not has_nvidia and os.name == "nt":
        try:
            ps_cmd = (
                "Get-CimInstance Win32_VideoController | "
                "Select-Object Name, AdapterRAM | ConvertTo-Json -Compress"
            )
            out = subprocess.check_output(
                ["powershell", "-NoProfile", "-Command", ps_cmd],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=4,
            ).strip()
            if out:
                gpus = json.loads(out)
                if isinstance(gpus, dict):
                    gpus = [gpus]
                if isinstance(gpus, list) and gpus:
                    best = max(gpus, key=lambda g: int(g.get("AdapterRAM") or 0))
                    if best.get("Name"):
                        gpu_name = str(best["Name"]).strip()
                    adapter_ram = int(best.get("AdapterRAM") or 0)
                    if adapter_ram > 0:
                        vram_total_gb = round(adapter_ram / (1024 ** 3), 2)
                        vram_free_gb = round(vram_total_gb * 0.85, 2)
        except Exception:
            pass

    ram_total_gb = 8.0
    ram_free_gb = 4.0
    try:
        if os.name == "nt":
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
            ram_total_gb = round(stat.ullTotalPhys / (1024 ** 3), 2)
            ram_free_gb = round(stat.ullAvailPhys / (1024 ** 3), 2)
        elif hasattr(os, "sysconf"):
            page_size = os.sysconf("SC_PAGE_SIZE")
            total_pages = os.sysconf("SC_PHYS_PAGES")
            avail_pages = os.sysconf("SC_AVPHYS_PAGES")
            ram_total_gb = round((page_size * total_pages) / (1024 ** 3), 2)
            ram_free_gb = round((page_size * avail_pages) / (1024 ** 3), 2)
    except Exception:
        pass

    safe_vram_model_gb = round(max(0.0, vram_total_gb - 0.55), 2)
    safe_total_hybrid_gb = round(safe_vram_model_gb + max(0.0, ram_free_gb - 1.5), 2)
    suggested_max_gb = round(
        safe_vram_model_gb if safe_vram_model_gb >= 0.5 else max(1.0, ram_free_gb - 1.5),
        1,
    )

    cpu_name = ""
    if os.name == "nt":
        try:
            ps_cpu = (
                "Get-CimInstance Win32_Processor | "
                "Select-Object -First 1 -ExpandProperty Name"
            )
            out_cpu = subprocess.check_output(
                ["powershell", "-NoProfile", "-Command", ps_cpu],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=4,
            ).strip()
            if out_cpu:
                cpu_name = re.sub(r"\s+", " ", out_cpu.splitlines()[0]).strip()
        except Exception:
            pass

        if not cpu_name:
            try:
                import winreg

                with winreg.OpenKey(
                    winreg.HKEY_LOCAL_MACHINE,
                    r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
                ) as key:
                    reg_name, _ = winreg.QueryValueEx(key, "ProcessorNameString")
                    if reg_name:
                        cpu_name = re.sub(r"\s+", " ", str(reg_name)).strip()
            except Exception:
                pass
    elif platform.system() == "Darwin":
        try:
            out_mac = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=3,
            ).strip()
            if out_mac:
                cpu_name = re.sub(r"\s+", " ", out_mac).strip()
        except Exception:
            pass
    elif platform.system() == "Linux":
        try:
            cpuinfo_path = Path("/proc/cpuinfo")
            if cpuinfo_path.exists():
                for line in cpuinfo_path.read_text(encoding="utf-8", errors="replace").splitlines():
                    if line.lower().startswith("model name"):
                        _, val = line.split(":", 1)
                        cpu_name = re.sub(r"\s+", " ", val).strip()
                        if cpu_name:
                            break
        except Exception:
            pass

    if not cpu_name:
        raw_proc = platform.processor().strip()
        if raw_proc and "family" not in raw_proc.lower() and "stepping" not in raw_proc.lower():
            cpu_name = re.sub(r"\s+", " ", raw_proc)
        else:
            cpu_name = platform.machine().strip() or "CPU"

    cpu_cores = os.cpu_count() or 1

    return {
        "os": platform.system(),
        "cpu_name": cpu_name,
        "cpu_cores": cpu_cores,
        "gpu_name": gpu_name,
        "has_gpu": vram_total_gb > 0,
        "vram_total_gb": vram_total_gb,
        "vram_free_gb": vram_free_gb,
        "safe_vram_model_gb": safe_vram_model_gb,
        "ram_total_gb": ram_total_gb,
        "ram_free_gb": ram_free_gb,
        "safe_total_hybrid_gb": safe_total_hybrid_gb,
        "suggested_max_gb": suggested_max_gb,
    }


def _estimate_size_from_tag(tag: str) -> float:
    """Estima o tamanho aproximado em GB a partir de uma tag."""
    t = (tag or "").strip().lower()
    if t.endswith("fp16") or t.endswith("f16"):
        base = re.sub(r"[^0-9.]", "", t.replace("fp16", "").replace("f16", ""))
        val = float(base) if base else 671.0
        return round(val * 1.45, 1)
    m_edge = re.match(r"^e(\d+(?:\.\d+)?)b$", t)
    if m_edge:
        return round(max(1.5, float(m_edge.group(1)) * 3.5), 1)
    m = re.match(r"^(\d+(?:\.\d+)?)([mbt])$", t)
    if m:
        num = float(m.group(1))
        unit = m.group(2)
        if unit == "m":
            return round(max(0.05, (num / 1000.0) * 0.8), 2)
        if unit == "b":
            return round(max(0.3, num * 0.62), 1)
        if unit == "t":
            return round(max(500.0, num * 620.0), 1)
    return 4.5


def _infer_category_from_text(name: str, caps: list[str], desc: str) -> str:
    """Classifica o modelo em uma categoria curta e autoexplicativa."""
    low = f"{name} {' '.join(caps)} {desc}".lower()
    if "embedding" in low or "embed" in low or "bge" in low or "nomic-embed" in low:
        return "Embedding (Sem Chat)"
    if any(
        k in low
        for k in (
            "coder",
            "code",
            "devstral",
            "copilot",
            "flint",
            "ripple",
            "starcoder",
            "codellama",
            "qwen2.5-coder",
            "deepseek-coder",
        )
    ):
        return "Texto + Código"
    if any(
        k in low
        for k in (
            "vision",
            "ocr",
            "llava",
            "moondream",
            "gemma3",
            "gemma4",
            "qwen3.5",
            "omni",
            "minicpm-v",
            "pixtral",
            "bakllava",
            "llama3.2-vision",
            "qwen2.5vl",
            "qwen2-vl",
        )
    ):
        return "Texto + Visão"
    if any(k in low for k in ("thinking", "deepseek-r1", "reasoning", "qwq", "marco-o1")):
        return "Texto + Raciocínio"
    return "Texto / Geral"


def _fetch_html_page(url: str) -> str:
    """Busca página HTML de https://ollama.com."""
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) OllamaStudio/2.1",
            "Accept": "text/html,application/xhtml+xml,*/*",
        },
    )
    with urllib.request.urlopen(req, timeout=15) as resp:
        return resp.read().decode("utf-8", errors="replace")


def _parse_ollama_html_models(html_text: str) -> list[dict]:
    """Extrai modelos, descrições curtas, capacidades e tags de páginas HTML da biblioteca."""
    found: dict[str, dict] = {}
    for match in re.finditer(r'href=["\']/library/([a-zA-Z0-9._-]+)["\']', html_text):
        slug = match.group(1).strip().lower()
        if not slug or slug in ("library",):
            continue
        start = max(0, match.start() - 200)
        end = min(len(html_text), match.end() + 1800)
        chunk = html_text[start:end]
        plain_chunk = re.sub(r"<[^>]+>", " ", chunk)
        plain_chunk = re.sub(r"\s+", " ", plain_chunk).strip()

        tags = sorted(set(re.findall(r"\b(\d+(?:\.\d+)?[mbt]|e\d+b|fp16)\b", plain_chunk.lower())))
        if not tags:
            tags = ["latest"]

        desc_match = re.search(r"x-test-search-response-description[^>]*>([^<]+)<", chunk, re.IGNORECASE)
        if desc_match:
            desc = re.sub(r"\s+", " ", desc_match.group(1)).strip()
        else:
            desc = f"Modelo {slug}."

        caps = []
        for cap in ("vision", "tools", "thinking", "embedding", "audio", "cloud"):
            if re.search(rf"\b{cap}\b", plain_chunk.lower()):
                caps.append(cap)

        category = _infer_category_from_text(slug, caps, desc)
        for tag in tags[:6]:
            full_name = f"{slug}:{tag}"
            if full_name not in found:
                size_gb = _estimate_size_from_tag(tag)
                found[full_name] = {
                    "name": full_name,
                    "slug": slug,
                    "tag": tag,
                    "size_gb": size_gb,
                    "category": category,
                    "caps": caps,
                    "desc": desc,
                    "source": "ollama.com/library",
                }
    return list(found.values())


def get_live_library_catalog(force_refresh: bool = False) -> list[dict]:
    """Obtém modelos da biblioteca oficial do Ollama com cache local."""
    now = time.time()
    cached_items: list[dict] = []
    cache_fresh = False

    if LIBRARY_CACHE_FILE.exists():
        try:
            cache_obj = json.loads(LIBRARY_CACHE_FILE.read_text(encoding="utf-8"))
            ts = float(cache_obj.get("updated_at", 0))
            items = cache_obj.get("items", [])
            if isinstance(items, list):
                cached_items = items
            if not force_refresh and (now - ts) < LIBRARY_CACHE_TTL_SECONDS and cached_items:
                cache_fresh = True
        except Exception:
            pass

    if not cache_fresh:
        with LIBRARY_SYNC_LOCK:
            try:
                if LIBRARY_CACHE_FILE.exists() and not force_refresh:
                    cache_obj = json.loads(LIBRARY_CACHE_FILE.read_text(encoding="utf-8"))
                    if (time.time() - float(cache_obj.get("updated_at", 0))) < LIBRARY_CACHE_TTL_SECONDS:
                        cached_items = cache_obj.get("items", [])
                        cache_fresh = bool(cached_items)
            except Exception:
                pass

            if not cache_fresh:
                fetched: list[dict] = []
                for u in ("https://ollama.com/library", "https://ollama.com/search?c=local"):
                    try:
                        html_txt = _fetch_html_page(u)
                        fetched.extend(_parse_ollama_html_models(html_txt))
                    except Exception:
                        continue

                if fetched:
                    dedup: dict[str, dict] = {}
                    for it in fetched:
                        dedup[it["name"].lower()] = it
                    cached_items = list(dedup.values())
                    try:
                        LIBRARY_CACHE_FILE.write_text(
                            json.dumps({"updated_at": time.time(), "items": cached_items}, ensure_ascii=False),
                            encoding="utf-8",
                        )
                    except Exception:
                        pass

    return cached_items


def get_ollama_models_dir() -> Path:
    """Retorna o diretório configurado para armazenamento de modelos do Ollama."""
    env_dir = format_clean_path(os.environ.get("OLLAMA_MODELS", ""))
    if env_dir:
        return Path(env_dir)
    return Path.home() / ".ollama" / "models"


def normalize_model_name(name: str) -> str:
    """Padroniza o nome do modelo incluindo ':latest' quando a tag é omitida."""
    clean = re.sub(r"\s+", "-", str(name or "").strip().lower())
    if not clean:
        return ""
    if ":" not in clean:
        clean = f"{clean}:latest"
    return clean


def parse_model_ref(full_name: str) -> tuple[str, str]:
    """Separa repositório e tag de um nome de modelo de forma segura."""
    clean = validate_model_name(full_name)
    repo, tag = clean.split(":", 1)
    if "/" not in repo:
        repo = f"library/{repo}"
    if ".." in repo.split("/") or ".." in tag:
        raise ValueError("Referência de modelo inválida.")
    return repo, tag


def ollama_request(method: str, path: str, payload: dict | None = None, timeout: int = 300) -> tuple[int, dict]:
    """Envia requisição HTTP para a API local do Ollama."""
    url = f"{OLLAMA_HOST}{path}"
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8").strip()
            if not raw:
                return resp.status, {"ok": True}
            lines = [line for line in raw.splitlines() if line.strip()]
            last_obj = json.loads(lines[-1])
            if isinstance(last_obj, dict):
                return resp.status, last_obj
            return resp.status, {"data": last_obj}
    except urllib.error.HTTPError as e:
        err_body = e.read().decode("utf-8", errors="replace")
        try:
            err_json = json.loads(err_body)
            msg = err_json.get("error", err_body)
        except Exception:
            msg = err_body or str(e)
        return e.code, {"error": msg}
    except Exception as e:
        return 502, {"error": f"Erro em {OLLAMA_HOST}: {e}"}


def enrich_installed_models(models: list[dict]) -> list[dict]:
    """Enriquece cada modelo local com sua categoria detectada via catálogo, nome e detalhes."""
    catalog_items = get_live_library_catalog(force_refresh=False)
    by_full: dict[str, str] = {}
    by_slug: dict[str, str] = {}
    for it in catalog_items:
        cat = it.get("category")
        if cat:
            by_full[str(it.get("name", "")).lower()] = cat
            by_slug[str(it.get("slug", "")).lower()] = cat

    enriched = []
    for m in models:
        item = dict(m)
        name = str(item.get("name", ""))
        low_name = name.lower()
        repo = low_name.split(":", 1)[0].split("/")[-1]
        clean_slug = re.sub(r"-(gpu|cpu|vram|ram)(-\d+k)?$", "", repo, flags=re.IGNORECASE)

        category = by_full.get(low_name) or by_slug.get(clean_slug)
        if not category:
            details = item.get("details") or {}
            families = details.get("families") or []
            family = details.get("family") or ""
            caps = [str(f) for f in families]
            if family:
                caps.append(str(family))
            if any(
                k in str(f).lower()
                for f in caps
                for k in ("clip", "mllama", "vl", "vision")
            ):
                caps.append("vision")
            category = _infer_category_from_text(clean_slug, caps, "")

        item["category"] = category
        enriched.append(item)
    return enriched


def _apply_pull_target_mode(model_name: str, target_mode: str) -> str:
    """Aplica modo GPU/CPU criando variante quando solicitado."""
    clean_mode = (target_mode or "auto").strip().lower()
    if clean_mode not in ("auto", "gpu", "cpu"):
        return model_name

    repo, tag = parse_model_ref(model_name)
    short_repo = repo.removeprefix("library/")
    base_clean = re.sub(r"-(gpu|cpu|vram|ram)(-\d+k)?$", "", short_repo, flags=re.IGNORECASE)
    tuned_name = normalize_model_name(f"{base_clean}-{clean_mode}:{tag}")
    num_gpu = 99 if clean_mode == "gpu" else 0

    payload = {
        "model": tuned_name,
        "from": model_name,
        "parameters": {
            "num_gpu": num_gpu,
        },
        "stream": False,
    }
    code, data = ollama_request("POST", "/api/create", payload)
    if code >= 400 or "error" in data:
        raise RuntimeError(data.get("error", f"Falha ao aplicar {clean_mode.upper()}"))
    return tuned_name


def _run_pull_worker(job_key: str, model_name: str, target_mode: str = "auto"):
    """Executa o download via stream do /api/pull em segundo plano, respeitando pausa e remoção."""
    url = f"{OLLAMA_HOST}/api/pull"
    payload = json.dumps({"model": model_name, "stream": True}).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=3600) as resp:
            for raw_line in resp:
                with PULL_LOCK:
                    cur = PULL_JOBS.get(job_key)
                    if not cur or cur.get("status") == "removed":
                        try:
                            resp.close()
                        except Exception:
                            pass
                        return

                while True:
                    with PULL_LOCK:
                        cur = PULL_JOBS.get(job_key)
                        if not cur or cur.get("status") == "removed":
                            try:
                                resp.close()
                            except Exception:
                                pass
                            return
                        if cur.get("status") != "paused":
                            break
                    time.sleep(0.35)

                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                try:
                    evt = json.loads(line)
                except Exception:
                    continue

                if "error" in evt:
                    with PULL_LOCK:
                        if job_key in PULL_JOBS and PULL_JOBS[job_key].get("status") != "removed":
                            PULL_JOBS[job_key].update({
                                "status": "error",
                                "text": evt["error"],
                            })
                    return

                status_txt = evt.get("status", "Baixando...")
                total = evt.get("total", 0) or 0
                completed = evt.get("completed", 0) or 0
                pct = int((completed / total) * 100) if total > 0 else (100 if status_txt == "success" else 0)

                with PULL_LOCK:
                    prev = PULL_JOBS.get(job_key)
                    if not prev or prev.get("status") == "removed":
                        try:
                            resp.close()
                        except Exception:
                            pass
                        return
                    if prev.get("status") == "paused":
                        continue
                    if total == 0 and prev.get("percent", 0) > 0 and status_txt != "success":
                        pct = prev["percent"]
                    PULL_JOBS[job_key].update({
                        "status": "downloading",
                        "text": f"Perfil {target_mode.upper()}..." if status_txt == "success" else status_txt,
                        "percent": 98 if status_txt == "success" and target_mode in ("gpu", "cpu") else pct,
                        "completed": completed if total > 0 else prev.get("completed", 0),
                        "total": total if total > 0 else prev.get("total", 0),
                    })

        with PULL_LOCK:
            cur = PULL_JOBS.get(job_key)
            if not cur or cur.get("status") in ("error", "removed"):
                return

        final_model_name = _apply_pull_target_mode(model_name, target_mode)
        with PULL_LOCK:
            if job_key in PULL_JOBS and PULL_JOBS[job_key].get("status") != "removed":
                PULL_JOBS[job_key]["status"] = "done"
                PULL_JOBS[job_key]["percent"] = 100
                PULL_JOBS[job_key]["text"] = f"Pronto: {final_model_name}"

    except urllib.error.HTTPError as e:
        err_body = e.read().decode("utf-8", errors="replace")
        try:
            msg = json.loads(err_body).get("error", err_body)
        except Exception:
            msg = err_body or str(e)
        with PULL_LOCK:
            if job_key in PULL_JOBS and PULL_JOBS[job_key].get("status") not in ("removed", "paused"):
                PULL_JOBS[job_key].update({
                    "status": "error",
                    "text": msg,
                })
    except Exception as e:
        with PULL_LOCK:
            cur = PULL_JOBS.get(job_key)
            if cur and cur.get("status") not in ("removed", "paused"):
                cur.update({
                    "status": "error",
                    "text": str(e),
                })


def start_pull_job(model_name: str, target_mode: str = "auto") -> dict:
    """Inicia ou reaproveita uma tarefa de download em segundo plano."""
    clean = validate_model_name(model_name)
    mode = (target_mode or "auto").strip().lower()
    if mode not in ("auto", "gpu", "cpu"):
        mode = "auto"
    job_key = f"{clean}::{mode}"

    with PULL_LOCK:
        existing = PULL_JOBS.get(job_key)
        if existing and existing.get("status") in ("downloading", "paused"):
            return dict(existing)
        job = {
            "id": job_key,
            "model": clean,
            "mode": mode,
            "status": "downloading",
            "text": "Na fila...",
            "percent": 0,
            "completed": 0,
            "total": 0,
        }
        PULL_JOBS[job_key] = job

    t = threading.Thread(target=_run_pull_worker, args=(job_key, clean, mode), daemon=True)
    t.start()
    return dict(job)


def _find_job_key_by_ref(job_id: str = "", model_name: str = "") -> str | None:
    """Localiza a chave do job por job_id ou nome do modelo (chamar com PULL_LOCK adquirido)."""
    if job_id and job_id in PULL_JOBS:
        return job_id
    target_model = normalize_model_name(model_name).lower()
    if not target_model:
        return None
    for k, j in PULL_JOBS.items():
        if str(j.get("model", "")).lower() == target_model and j.get("status") != "removed":
            return k
    for k, j in PULL_JOBS.items():
        if str(j.get("model", "")).lower() == target_model:
            return k
    return None


def pause_pull_job(job_id: str = "", model_name: str = "") -> dict | None:
    """Pausa um download ativo."""
    with PULL_LOCK:
        k = _find_job_key_by_ref(job_id, model_name)
        if not k or k not in PULL_JOBS:
            return None
        PULL_JOBS[k]["status"] = "paused"
        PULL_JOBS[k]["text"] = "Pausado"
        return dict(PULL_JOBS[k])


def resume_pull_job(job_id: str = "", model_name: str = "") -> dict | None:
    """Continua um download pausado ou reinicia a partir do ponto salvo."""
    with PULL_LOCK:
        k = _find_job_key_by_ref(job_id, model_name)
        if not k or k not in PULL_JOBS:
            return None
        job = PULL_JOBS[k]
        model_name_clean = job.get("model", "")
        mode_clean = job.get("mode", "auto")
        job["status"] = "downloading"
        job["text"] = "Continuando..."
        job_copy = dict(job)

    t = threading.Thread(target=_run_pull_worker, args=(k, model_name_clean, mode_clean), daemon=True)
    t.start()
    return job_copy


def remove_pull_job(job_id: str = "", model_name: str = "") -> bool:
    """Remove um job da lista de downloads e cancela o worker ativo se houver."""
    with PULL_LOCK:
        k = _find_job_key_by_ref(job_id, model_name)
        if not k or k not in PULL_JOBS:
            return False
        PULL_JOBS[k]["status"] = "removed"
        del PULL_JOBS[k]
        return True


def get_pull_jobs_snapshot() -> dict:
    """Retorna snapshot serializável dos jobs indexados por nome do modelo."""
    with PULL_LOCK:
        snap: dict[str, dict] = {}
        for k, job in PULL_JOBS.items():
            if job.get("status") == "removed":
                continue
            m_name = str(job.get("model", "")).lower()
            if not m_name:
                continue
            item = dict(job)
            item.setdefault("id", k)
            current = snap.get(m_name)
            priority = {"downloading": 3, "paused": 2, "error": 1, "done": 0}
            if not current or priority.get(item.get("status"), 0) >= priority.get(current.get("status"), 0):
                snap[m_name] = item
        return snap


def list_installed_names() -> set[str]:
    """Lista os nomes de modelos atualmente instalados no Ollama."""
    code, data = ollama_request("GET", "/api/tags")
    if code >= 400:
        return set()
    return {m.get("name", "") for m in data.get("models", []) if m.get("name")}


def export_model_zip(model_name: str, dest_dir: str) -> str:
    """Exporta manifesto e blobs de um modelo instalado para um arquivo .zip com validação estrita de caminho."""
    models_dir = get_ollama_models_dir().resolve()
    manifests_root = (models_dir / "manifests").resolve()
    repo, tag = parse_model_ref(model_name)
    repo_parts = repo.split("/")
    manifest_path = (manifests_root / "registry.ollama.ai" / Path(*repo_parts) / tag).resolve()

    if manifests_root not in manifest_path.parents:
        raise ValueError("Caminho de manifesto inválido.")
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifesto ausente: {format_clean_path(manifest_path)}")

    manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
    digests = []
    if "config" in manifest_data and "digest" in manifest_data["config"]:
        digests.append(manifest_data["config"]["digest"])
    for layer in manifest_data.get("layers", []):
        if "digest" in layer:
            digests.append(layer["digest"])

    safe_filename = re.sub(r"[^a-zA-Z0-9._-]+", "_", model_name) + ".zip"
    clean_dest_dir = format_clean_path(dest_dir)
    out_dir = Path(clean_dest_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    zip_path = out_dir / safe_filename

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_STORED) as zf:
        meta = {
            "model_name": normalize_model_name(model_name),
            "repo": repo,
            "tag": tag,
        }
        zf.writestr("export_meta.json", json.dumps(meta, indent=2))
        zf.write(manifest_path, arcname=f"manifests/registry.ollama.ai/{repo}/{tag}")

        blobs_dir = (models_dir / "blobs").resolve()
        for d in digests:
            safe_digest = re.sub(r"[^a-zA-Z0-9._-]", "-", str(d))
            blob_file = (blobs_dir / safe_digest).resolve()
            if blobs_dir in blob_file.parents and blob_file.exists():
                zf.write(blob_file, arcname=f"blobs/{blob_file.name}")

    return format_clean_path(zip_path)


def _safe_extract_member(zf: zipfile.ZipFile, member: str, target_root: Path) -> Path:
    """Extrai membro de ZIP impedindo path traversal (Zip Slip) e arquivos fora de manifests/blobs."""
    member_path = Path(member)
    if member_path.is_absolute() or ".." in member_path.parts:
        raise ValueError(f"Caminho inválido no pacote ZIP: {member}")
    if not member_path.parts or member_path.parts[0] not in ("manifests", "blobs"):
        raise ValueError(f"Diretório não permitido no pacote ZIP: {member}")
    resolved_root = target_root.resolve()
    dest = (resolved_root / member_path).resolve()
    if resolved_root not in dest.parents and dest != resolved_root:
        raise ValueError(f"Tentativa de escrita fora do diretório de destino: {member}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with zf.open(member) as src_f, open(dest, "wb") as out_f:
        shutil.copyfileobj(src_f, out_f)
    return dest


def import_model_from_path(file_path: str, custom_name: str = "") -> str:
    """Importa um pacote .zip exportado ou um arquivo .gguf para o Ollama."""
    cleaned_path = format_clean_path(file_path)
    src = Path(cleaned_path)
    if not src.exists() or not src.is_file():
        raise FileNotFoundError(f"Arquivo não encontrado: {cleaned_path}")

    if src.suffix.lower() == ".zip":
        models_dir = get_ollama_models_dir()
        models_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(src, "r") as zf:
            names = zf.namelist()
            if "export_meta.json" not in names:
                raise ValueError("ZIP sem export_meta.json.")
            meta = json.loads(zf.read("export_meta.json").decode("utf-8"))
            orig_name = validate_model_name(meta.get("model_name", ""))
            for member in names:
                if member == "export_meta.json" or member.endswith("/"):
                    continue
                _safe_extract_member(zf, member, models_dir)

        final_name = validate_model_name(custom_name) if custom_name.strip() else orig_name
        if custom_name.strip() and orig_name and final_name != orig_name:
            code, data = ollama_request("POST", "/api/copy", {"source": orig_name, "destination": final_name})
            if code >= 400 or "error" in data:
                raise RuntimeError(data.get("error", "Erro ao renomear"))
        return final_name or orig_name

    if src.suffix.lower() == ".gguf":
        model_name = validate_model_name(custom_name or src.stem)
        clean_gguf_path = format_clean_path(src).replace("\\", "/").replace('"', "")
        payload = {
            "model": model_name,
            "modelfile": f'FROM "{clean_gguf_path}"\n',
            "stream": False,
        }
        code, data = ollama_request("POST", "/api/create", payload)
        if code >= 400 or "error" in data:
            raise RuntimeError(data.get("error", "Erro ao importar GGUF"))
        return model_name

    raise ValueError("Use .zip ou .gguf.")


def sanitize_ollama_options(raw_opts: dict | None) -> dict:
    """Valida e sanitiza parâmetros avançados de execução de modelos do Ollama."""
    if not isinstance(raw_opts, dict):
        return {}
    clean: dict = {}

    int_bounds = {
        "num_ctx": (256, 262144),
        "num_gpu": (0, 999),
        "num_thread": (1, 256),
        "top_k": (1, 500),
        "num_predict": (-2, 131072),
        "seed": (0, 2147483647),
        "repeat_last_n": (-1, 8192),
    }
    float_bounds = {
        "temperature": (0.0, 2.0),
        "top_p": (0.0, 1.0),
        "min_p": (0.0, 1.0),
        "repeat_penalty": (0.5, 2.5),
        "presence_penalty": (-2.0, 2.0),
        "frequency_penalty": (-2.0, 2.0),
    }

    for k, (lo, hi) in int_bounds.items():
        if k in raw_opts and raw_opts[k] not in (None, ""):
            try:
                val = int(raw_opts[k])
                clean[k] = max(lo, min(hi, val))
            except (TypeError, ValueError):
                pass

    for k, (lo, hi) in float_bounds.items():
        if k in raw_opts and raw_opts[k] not in (None, ""):
            try:
                val = float(raw_opts[k])
                clean[k] = round(max(lo, min(hi, val)), 4)
            except (TypeError, ValueError):
                pass

    if "stop" in raw_opts:
        stop_val = raw_opts["stop"]
        if isinstance(stop_val, list):
            stops = [str(s) for s in stop_val if str(s)]
            if stops:
                clean["stop"] = stops[:8]
        elif isinstance(stop_val, str) and stop_val.strip():
            stops = [s.strip() for s in stop_val.split(",") if s.strip()]
            if stops:
                clean["stop"] = stops[:8]

    return clean


# ==============================================================================
# MÓDULO AGENTE OFFLINE, ARQUIVOS DE PROJETO, TERMINAL E KIT OFFLINE
# ==============================================================================

IGNORED_DIRS = {
    ".git", "node_modules", "__pycache__", ".venv", "venv", "env",
    "dist", "build", ".ollama_bak", ".next", ".mypy_cache", ".pytest_cache"
}


def resolve_safe_project_dir(project_dir: str) -> Path:
    """Resolve e valida a pasta do projeto selecionada pelo usuário."""
    cleaned = normalize_backslashes(str(project_dir or "").strip().strip('"'))
    if not cleaned:
        raise ValueError("Informe o caminho da pasta do projeto.")
    p = Path(cleaned).expanduser().resolve()
    if not p.exists() or not p.is_dir():
        raise FileNotFoundError(f"Pasta do projeto não encontrada: {p}")
    return p


def list_project_tree(project_dir: str, max_files: int = 300) -> list[dict]:
    """Lista arquivos de texto/código dentro da pasta do projeto."""
    root = resolve_safe_project_dir(project_dir)
    results = []
    for cur_root, dirs, files in os.walk(root):
        dirs[:] = sorted(d for d in dirs if d not in IGNORED_DIRS and not d.startswith("."))
        for fname in sorted(files):
            if fname.startswith(".") and fname not in (".env.example", ".gitignore"):
                continue
            fpath = Path(cur_root) / fname
            try:
                rel = fpath.relative_to(root).as_posix()
                size = fpath.stat().st_size
            except Exception:
                continue
            results.append({"path": rel, "size": size})
            if len(results) >= max_files:
                return results
    return results


def read_project_files(project_dir: str, rel_paths: list[str], max_chars_per_file: int = 24000) -> dict:
    """Lê arquivos selecionados do projeto de forma segura e estima tokens."""
    root = resolve_safe_project_dir(project_dir)
    files_data = []
    total_chars = 0
    for rel in rel_paths:
        clean_rel = str(rel or "").replace("\\", "/").lstrip("/")
        if not clean_rel or ".." in Path(clean_rel).parts:
            continue
        target = (root / clean_rel).resolve()
        if root not in target.parents and target != root:
            continue
        if not target.is_file():
            continue
        try:
            raw = target.read_text(encoding="utf-8", errors="replace")
        except Exception as exc:
            raw = f"[Erro ao ler arquivo: {exc}]"
        truncated = False
        if len(raw) > max_chars_per_file:
            raw = raw[:max_chars_per_file] + "\n... [TRUNCADO PARA POUPAR CONTEXTO]"
            truncated = True
        total_chars += len(raw)
        files_data.append({
            "path": clean_rel,
            "content": raw,
            "truncated": truncated,
        })
    return {
        "files": files_data,
        "total_chars": total_chars,
        "est_tokens": max(1, total_chars // 4) if total_chars else 0,
    }


def write_project_files(project_dir: str, file_items: list[dict]) -> list[dict]:
    """Grava arquivos gerados pelo agente dentro do projeto com backup automático."""
    root = resolve_safe_project_dir(project_dir)
    written = []
    ts = time.strftime("%Y%m%d_%H%M%S")
    for item in file_items:
        rel = str(item.get("path") or "").replace("\\", "/").strip().lstrip("/")
        content = str(item.get("content") or "")
        if not rel or Path(rel).is_absolute() or ".." in Path(rel).parts:
            raise ValueError(f"Caminho inválido ou inseguro: {rel}")
        dest = (root / rel).resolve()
        if root not in dest.parents and dest != root:
            raise ValueError(f"Tentativa de escrita fora da pasta do projeto: {rel}")
        backed_up = False
        if dest.exists() and dest.is_file():
            bak_path = (root / ".ollama_bak" / f"{rel}.{ts}.bak").resolve()
            if root in bak_path.parents:
                bak_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(dest, bak_path)
                backed_up = True
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(content, encoding="utf-8")
        written.append({"path": rel, "backed_up": backed_up, "bytes": len(content.encode("utf-8"))})
    return written


def run_project_command(project_dir: str, command: str, timeout_sec: int = 45) -> dict:
    """Executa um comando local dentro da pasta do projeto para testes e validação."""
    root = resolve_safe_project_dir(project_dir)
    cmd = str(command or "").strip()
    if not cmd:
        raise ValueError("Informe um comando para executar.")
    if len(cmd) > 1000:
        raise ValueError("Comando excede o limite de tamanho.")
    proc = subprocess.run(
        cmd,
        cwd=str(root),
        shell=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout_sec,
    )
    return {
        "returncode": proc.returncode,
        "stdout": (proc.stdout or "")[-12000:],
        "stderr": (proc.stderr or "")[-12000:],
    }


def launch_aider_for_project(project_dir: str, model_name: str) -> dict:
    """Abre o Aider no terminal apontando para o Ollama local na pasta do projeto sem shell injection."""
    root = resolve_safe_project_dir(project_dir)
    aider_bin = shutil.which("aider")
    if not aider_bin:
        raise RuntimeError("Aider não encontrado. Instale antes de desconectar com: pip install aider-chat")
    clean_model = validate_model_name(model_name or "qwen2.5-coder:7b")
    env = os.environ.copy()
    env["OLLAMA_API_BASE"] = OLLAMA_HOST
    if os.name == "nt":
        subprocess.Popen(
            ["cmd", "/c", "start", f"Aider - {clean_model}", "cmd", "/k", "aider", "--model", f"ollama_chat/{clean_model}"],
            cwd=str(root),
            env=env,
        )
    else:
        subprocess.Popen([aider_bin, "--model", f"ollama_chat/{clean_model}"], cwd=str(root), env=env, start_new_session=True)
    return {"ok": True, "message": f"Aider aberto em {root} com {clean_model}"}


def get_offline_audit() -> dict:
    """Audita ferramentas essenciais para operar 100% offline."""
    tools = {}
    for key, cmd_name in (
        ("ollama", "ollama"),
        ("git", "git"),
        ("python", "python"),
        ("node", "node"),
        ("vscode", "code"),
        ("aider", "aider"),
        ("nvidia_smi", "nvidia-smi"),
    ):
        found = shutil.which(cmd_name)
        if not found and os.name == "nt":
            local_app = os.environ.get("LOCALAPPDATA", "")
            if cmd_name == "ollama":
                cand = Path(local_app) / "Programs" / "Ollama" / "ollama.exe"
                if cand.exists():
                    found = str(cand)
            elif cmd_name == "code":
                cand = Path(local_app) / "Programs" / "Microsoft VS Code" / "bin" / "code.cmd"
                if cand.exists():
                    found = str(cand)
        tools[key] = {"installed": bool(found), "path": format_clean_path(found or "")}

    disks = []
    models_dir = get_ollama_models_dir()
    try:
        du = shutil.disk_usage(models_dir if models_dir.exists() else Path.cwd())
        disks.append({
            "label": f"Modelos ({format_clean_path(models_dir)})",
            "free_gb": round(du.free / (1024 ** 3), 1),
            "total_gb": round(du.total / (1024 ** 3), 1),
        })
    except Exception:
        pass

    continue_cfg = Path.home() / ".continue" / "config.json"
    return {
        "tools": tools,
        "disks": disks,
        "continue_configured": continue_cfg.exists(),
        "continue_path": format_clean_path(continue_cfg),
    }


def sync_continue_config_from_installed() -> dict:
    """Gera ~/.continue/config.json usando automaticamente os modelos locais instalados."""
    installed = sorted(list_installed_names())
    if not installed:
        raise RuntimeError("Nenhum modelo instalado no Ollama para configurar o Continue.dev.")

    non_embed = [m for m in installed if "embed" not in m.lower() and "bge" not in m.lower()]
    if not non_embed:
        non_embed = installed

    auto_model = non_embed[0]
    for m in non_embed:
        low = m.lower()
        if any(k in low for k in ("1.5b", "0.5b", "1b", "3b")) and ("coder" in low or "code" in low):
            auto_model = m
            break

    models_entries = []
    for m in non_embed[:8]:
        models_entries.append({
            "title": f"Local: {m}",
            "provider": "ollama",
            "model": m,
            "apiBase": OLLAMA_HOST,
        })

    cfg_dir = Path.home() / ".continue"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = cfg_dir / "config.json"
    payload = {
        "models": models_entries,
        "tabAutocompleteModel": {
            "title": f"Autocomplete: {auto_model}",
            "provider": "ollama",
            "model": auto_model,
            "apiBase": OLLAMA_HOST,
        },
        "allowAnonymousTelemetry": False,
    }
    cfg_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return {
        "ok": True,
        "path": format_clean_path(cfg_path),
        "count": len(models_entries),
        "autocomplete": auto_model,
    }


def download_offline_pip_wheels(dest_dir: str, packages_str: str) -> dict:
    """Baixa pacotes Python (.whl) para uma pasta local enquanto houver internet."""
    cleaned_dest = normalize_backslashes(str(dest_dir or "").strip().strip('"'))
    if not cleaned_dest:
        raise ValueError("Informe a pasta de destino para os pacotes.")
    raw_pkgs = [p.strip() for p in re.split(r"[\s,]+", packages_str or "") if p.strip()]
    # Valida nomes de pacotes pip para evitar flags arbitrárias (ex: --index-url malicioso)
    pkgs = [p for p in raw_pkgs if re.match(r"^[a-zA-Z0-9._-]+(\[[a-zA-Z0-9,._-]+\])?([=<>!~]+[a-zA-Z0-9.*_-]+)?$", p)]
    if not pkgs:
        raise ValueError("Informe nomes válidos de pacotes Python (ex: fastapi pytest requests).")
    target = Path(cleaned_dest).expanduser()
    target.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        [sys.executable, "-m", "pip", "download", "-d", str(target), *pkgs],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=180,
    )
    return {
        "ok": proc.returncode == 0,
        "returncode": proc.returncode,
        "dest_dir": format_clean_path(target),
        "output": (proc.stdout + "\n" + proc.stderr)[-8000:],
    }


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="pt-BR">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Ollama Studio</title>
<style>
  :root {
    --bg: #fafafa;
    --surface: #ffffff;
    --surface-2: #f4f4f5;
    --surface-hover: #eceef1;
    --tab-strip: #f1f2f5;
    --text: #18181b;
    --muted: #71717a;
    --line: rgba(24, 24, 27, 0.09);
    --line-strong: rgba(24, 24, 27, 0.2);
    --accent: #09090b;
    --accent-fg: #ffffff;
    --accent-text: #0369a1;
    --accent-soft: rgba(2, 132, 199, 0.10);
    --brand: #0284c7;
    --green: #10b981;
    --green-text: #047857;
    --green-soft: rgba(16, 185, 129, 0.12);
    --amber: #f59e0b;
    --amber-text: #b45309;
    --amber-soft: rgba(245, 158, 11, 0.14);
    --red: #ef4444;
    --red-text: #b91c1c;
    --red-soft: rgba(239, 68, 68, 0.12);
    --violet: #6366f1;
    --violet-text: #4338ca;
    --violet-soft: rgba(99, 102, 241, 0.12);
    --teal: #0d9488;
    --teal-text: #0f766e;
    --teal-soft: rgba(13, 148, 136, 0.12);
    --pill: #f4f4f5;
    --code-bg: #18181b;
    --code-fg: #f4f4f5;
    --shadow-sm: 0 1px 2px rgba(0, 0, 0, 0.04);
    --shadow-md: 0 12px 32px rgba(0, 0, 0, 0.10);
    --radius: 12px;
  }

  :root[data-theme="dark"] {
    --bg: #09090b;
    --surface: #111114;
    --surface-2: #18181c;
    --surface-hover: #222228;
    --tab-strip: #050507;
    --text: #f4f4f5;
    --muted: #a1a1aa;
    --line: rgba(255, 255, 255, 0.08);
    --line-strong: rgba(255, 255, 255, 0.18);
    --accent: #f4f4f5;
    --accent-fg: #09090b;
    --accent-text: #38bdf8;
    --accent-soft: rgba(56, 189, 248, 0.14);
    --brand: #38bdf8;
    --green: #34d399;
    --green-text: #6ee7b7;
    --green-soft: rgba(52, 211, 153, 0.14);
    --amber: #fbbf24;
    --amber-text: #fde68a;
    --amber-soft: rgba(251, 191, 36, 0.14);
    --red: #f87171;
    --red-text: #fca5a5;
    --red-soft: rgba(248, 113, 113, 0.14);
    --violet: #818cf8;
    --violet-text: #c7d2fe;
    --violet-soft: rgba(129, 140, 248, 0.14);
    --teal: #2dd4bf;
    --teal-text: #99f6e4;
    --teal-soft: rgba(45, 212, 191, 0.14);
    --pill: #18181c;
    --code-bg: #050507;
    --code-fg: #e4e4e7;
    --shadow-sm: 0 1px 2px rgba(0, 0, 0, 0.4);
    --shadow-md: 0 16px 40px rgba(0, 0, 0, 0.6);
  }

  * {
    box-sizing: border-box;
    -webkit-tap-highlight-color: transparent;
  }

  body {
    margin: 0;
    padding: 0 20px 88px;
    font-family: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.5;
    font-size: 13.5px;
    -webkit-font-smoothing: antialiased;
  }

  code, pre, .mono {
    font-family: "JetBrains Mono", ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  }

  /* Barra superior minimalista estilo workspace + abas */
  .browser-chrome {
    position: sticky;
    top: 0;
    z-index: 30;
    margin: 0 -20px 20px;
    background: var(--tab-strip);
    border-bottom: 1px solid var(--line);
  }

  .browser-tabs-bar {
    display: flex;
    align-items: flex-end;
    gap: 4px;
    padding: 7px 20px 0;
    overflow-x: auto;
    scrollbar-width: none;
  }
  .browser-tabs-bar::-webkit-scrollbar { display: none; }

  .browser-tab {
    height: 33px;
    padding: 0 12px;
    border-radius: 8px 8px 0 0;
    background: transparent;
    border: 1px solid transparent;
    border-bottom: none;
    color: var(--muted);
    font-size: 12px;
    font-weight: 500;
    display: inline-flex;
    align-items: center;
    gap: 7px;
    cursor: pointer;
    flex-shrink: 0;
    max-width: 240px;
    transition: background 0.14s ease, color 0.14s ease;
  }

  .browser-tab:hover {
    background: var(--surface-2);
    color: var(--text);
  }

  .browser-tab.active {
    background: var(--surface);
    color: var(--text);
    font-weight: 600;
    border-color: var(--line);
  }

  .browser-tab-label {
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }

  .tab-live-dot {
    width: 6px;
    height: 6px;
    border-radius: 50%;
    background: var(--green);
    flex-shrink: 0;
  }

  .tab-close-btn {
    border: none;
    background: transparent;
    color: var(--muted);
    width: 16px;
    height: 16px;
    border-radius: 4px;
    display: inline-grid;
    place-items: center;
    cursor: pointer;
    padding: 0;
    font-size: 13px;
    line-height: 1;
    flex-shrink: 0;
  }
  .tab-close-btn:hover { background: var(--red-soft); color: var(--red-text); }

  .new-tab-btn {
    height: 26px;
    padding: 0 9px;
    margin-bottom: 4px;
    border-radius: 6px;
    border: 1px dashed var(--line-strong);
    background: transparent;
    color: var(--muted);
    font-size: 12px;
    font-weight: 600;
    cursor: pointer;
    display: inline-flex;
    align-items: center;
    flex-shrink: 0;
  }
  .new-tab-btn:hover { background: var(--surface); color: var(--text); }

  .studio-subbar {
    background: var(--surface);
    border-top: 1px solid var(--line);
    padding: 10px 20px;
  }

  .wrap {
    max-width: 1240px;
    width: 100%;
    margin: 0 auto;
  }

  .header-inner {
    max-width: 1240px;
    width: 100%;
    margin: 0 auto;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 14px;
    flex-wrap: wrap;
  }

  .brand {
    display: flex;
    align-items: center;
    gap: 10px;
    min-width: 0;
    flex: 1 1 280px;
  }

  .logo-box {
    width: 32px;
    height: 32px;
    border-radius: 9px;
    background: var(--accent);
    color: var(--accent-fg);
    display: grid;
    place-items: center;
    flex-shrink: 0;
  }

  .title-row {
    display: flex;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
  }

  h1 {
    margin: 0;
    font-size: 14.5px;
    font-weight: 700;
    letter-spacing: -0.02em;
  }

  .status-pill {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    font-size: 11px;
    font-weight: 600;
    padding: 1px 8px;
    border-radius: 999px;
    background: var(--green-soft);
    color: var(--green-text);
  }
  .status-pill.off { background: var(--red-soft); color: var(--red-text); }
  .dot { width: 6px; height: 6px; border-radius: 50%; background: currentColor; }

  .path-sub {
    font-size: 11px;
    color: var(--muted);
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
    max-width: 560px;
    font-family: "JetBrains Mono", ui-monospace, monospace;
  }

  .top-actions {
    display: flex;
    align-items: center;
    gap: 6px;
    flex-wrap: wrap;
  }

  .btn, .icon-btn {
    border: 1px solid var(--line);
    cursor: pointer;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    gap: 6px;
    font-weight: 500;
    font-family: inherit;
    transition: background 0.12s ease, border-color 0.12s ease, opacity 0.12s ease, transform 0.08s ease;
    user-select: none;
    background: var(--surface);
    color: var(--text);
  }

  .icon-btn { width: 32px; height: 32px; border-radius: 8px; padding: 0; flex-shrink: 0; }
  .btn { height: 32px; padding: 0 12px; border-radius: 8px; font-size: 12.5px; white-space: nowrap; }
  .btn-sm { height: 28px; padding: 0 10px; border-radius: 7px; font-size: 12px; }

  .btn:hover, .icon-btn:hover { background: var(--surface-hover); border-color: var(--line-strong); }
  .btn:active, .icon-btn:active { transform: scale(0.98); }
  .btn:disabled, .icon-btn:disabled { opacity: 0.42; cursor: not-allowed; }

  .btn-primary {
    background: var(--accent);
    border-color: var(--accent);
    color: var(--accent-fg);
    font-weight: 600;
  }
  .btn-primary:hover { opacity: 0.9; background: var(--accent); border-color: var(--accent); }

  .btn-soft-blue { background: var(--accent-soft); border-color: transparent; color: var(--accent-text); font-weight: 600; }
  .btn-soft-green { background: var(--green-soft); border-color: transparent; color: var(--green-text); font-weight: 600; }
  .btn-soft-amber { background: var(--amber-soft); border-color: transparent; color: var(--amber-text); font-weight: 600; }
  .btn-soft-violet { background: var(--violet-soft); border-color: transparent; color: var(--violet-text); font-weight: 600; }
  .btn-soft-red { background: var(--red-soft); border-color: transparent; color: var(--red-text); font-weight: 600; }

  .fav-star-btn { color: var(--muted); }
  .fav-star-btn.is-fav { background: var(--amber-soft); border-color: transparent; color: var(--amber-text); }

  svg.ic {
    width: 14px;
    height: 14px;
    stroke: currentColor;
    stroke-width: 1.85;
    fill: none;
    stroke-linecap: round;
    stroke-linejoin: round;
    flex-shrink: 0;
  }

  /* Telemetria compacta */
  .metrics {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 10px;
    margin-bottom: 16px;
  }
  @media (max-width: 860px) {
    .metrics { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    .path-sub { max-width: 300px; }
  }
  @media (max-width: 480px) {
    .metrics { grid-template-columns: 1fr; }
  }

  .metric {
    background: var(--surface);
    border: 1px solid var(--line);
    border-radius: var(--radius);
    padding: 11px 14px;
    display: flex;
    flex-direction: column;
    gap: 5px;
    min-width: 0;
  }
  .metric-top { display: flex; align-items: center; justify-content: space-between; gap: 8px; }
  .metric-k { font-size: 10.5px; font-weight: 600; text-transform: uppercase; letter-spacing: 0.05em; color: var(--muted); }
  .metric-v { font-size: 13.5px; font-weight: 700; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; letter-spacing: -0.01em; }
  .metric-foot { font-size: 11px; color: var(--muted); display: flex; align-items: center; justify-content: space-between; gap: 6px; }
  .metric-foot strong { color: var(--text); font-weight: 600; }

  .track { height: 4px; border-radius: 999px; background: var(--pill); overflow: hidden; }
  .fill { height: 100%; border-radius: 999px; background: var(--brand); transition: width 0.25s ease; }

  /* Navegação minimalista em linha */
  .tabs {
    display: flex;
    align-items: center;
    gap: 4px;
    border-bottom: 1px solid var(--line);
    margin-bottom: 16px;
    overflow-x: auto;
    scrollbar-width: none;
  }
  .tabs::-webkit-scrollbar { display: none; }

  .tabs button {
    border: none;
    border-bottom: 2px solid transparent;
    background: transparent;
    color: var(--muted);
    height: 38px;
    padding: 0 14px;
    font-size: 13px;
    font-weight: 500;
    cursor: pointer;
    display: inline-flex;
    align-items: center;
    gap: 7px;
    white-space: nowrap;
    transition: color 0.12s ease, border-color 0.12s ease;
  }
  .tabs button:hover { color: var(--text); }
  .tabs button.active {
    color: var(--text);
    border-bottom-color: var(--text);
    font-weight: 600;
  }

  .count-pill {
    font-size: 11px;
    font-weight: 600;
    padding: 1px 7px;
    border-radius: 999px;
    background: var(--surface-2);
    color: var(--muted);
    line-height: 1.3;
  }
  .tabs button.active .count-pill { background: var(--accent-soft); color: var(--accent-text); }

  /* Toolbar e filtros limpos */
  .toolbar {
    background: var(--surface);
    border: 1px solid var(--line);
    border-radius: var(--radius);
    padding: 12px 14px;
    margin-bottom: 12px;
    display: flex;
    flex-direction: column;
    gap: 10px;
  }
  .filter-row { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
  .filter-lbl { font-size: 11px; font-weight: 600; color: var(--muted); min-width: 72px; flex-shrink: 0; }
  .tier-strip { display: flex; align-items: center; gap: 5px; flex-wrap: wrap; flex: 1; min-width: 0; }

  .tier-btn {
    border: 1px solid var(--line);
    background: transparent;
    color: var(--muted);
    height: 27px;
    padding: 0 10px;
    border-radius: 999px;
    font-size: 11.5px;
    font-weight: 500;
    cursor: pointer;
    display: inline-flex;
    align-items: center;
    gap: 5px;
    transition: all 0.12s ease;
  }
  .tier-btn:hover { color: var(--text); background: var(--surface-2); }
  .tier-btn.active {
    background: var(--accent);
    border-color: var(--accent);
    color: var(--accent-fg);
    font-weight: 600;
  }

  .search-box { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
  .search-box input, .search-box select {
    height: 34px;
    padding: 0 11px;
    border-radius: 8px;
    border: 1px solid var(--line);
    background: var(--surface-2);
    color: var(--text);
    font-size: 12.5px;
    font-family: inherit;
    outline: none;
  }
  .search-box input { flex: 1 1 220px; min-width: 160px; }
  .search-box input:focus, .search-box select:focus { border-color: var(--line-strong); background: var(--surface); }

  /* Painel de modelos ativos (VRAM) */
  .active-vram-strip {
    background: var(--surface);
    border: 1px solid var(--line);
    border-radius: var(--radius);
    padding: 10px 14px;
    margin-bottom: 12px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    flex-wrap: wrap;
  }
  .active-vram-items { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
  .active-vram-pill {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    padding: 4px 10px;
    border-radius: 8px;
    background: var(--green-soft);
    color: var(--green-text);
    font-size: 12px;
    font-weight: 600;
  }

  /* Painel de downloads */
  .downloads-panel {
    background: var(--surface);
    border: 1px solid var(--line);
    border-radius: var(--radius);
    margin-bottom: 12px;
    overflow: hidden;
  }
  .downloads-panel-head {
    padding: 10px 14px;
    background: var(--surface-2);
    border-bottom: 1px solid var(--line);
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
  }
  .downloads-panel-title { font-size: 12.5px; font-weight: 600; display: flex; align-items: center; gap: 8px; }
  .download-item {
    padding: 11px 14px;
    border-bottom: 1px solid var(--line);
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 14px;
    flex-wrap: wrap;
  }
  .download-item:last-child { border-bottom: none; }
  .download-item-left { flex: 1 1 300px; min-width: 0; display: flex; flex-direction: column; gap: 5px; }
  .download-item-top { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
  .download-model-name { font-size: 13px; font-weight: 600; }
  .download-meta-line { display: flex; justify-content: space-between; font-size: 11px; color: var(--muted); gap: 8px; }
  .download-item-actions { display: flex; align-items: center; gap: 6px; flex-shrink: 0; }

  .list-card {
    background: var(--surface);
    border: 1px solid var(--line);
    border-radius: var(--radius);
    overflow: hidden;
  }

  .row {
    padding: 11px 14px;
    display: grid;
    grid-template-columns: minmax(0, 1fr) auto;
    align-items: center;
    gap: 12px;
    border-bottom: 1px solid var(--line);
    transition: background 0.1s ease;
  }
  @media (max-width: 760px) { .row { grid-template-columns: minmax(0, 1fr); gap: 10px; } }
  .row.selected { background: var(--accent-soft); }
  .row:hover { background: var(--surface-2); }
  .row.selected:hover { background: var(--accent-soft); }
  .row:last-child { border-bottom: none; }

  .row-left { display: flex; flex-direction: row; align-items: center; gap: 10px; flex-wrap: wrap; min-width: 0; }
  .row-title { font-size: 13.5px; font-weight: 600; display: flex; align-items: center; gap: 8px; min-width: 0; max-width: 340px; }
  .select-label { display: inline-flex; align-items: center; gap: 8px; cursor: pointer; min-width: 0; flex: 1; }
  .model-name-text { white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .row-desc { font-size: 12px; color: var(--muted); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; max-width: 260px; }
  @media (max-width: 1100px) { .row-desc { display: none; } }

  .chips { display: flex; align-items: center; gap: 5px; flex-wrap: wrap; flex-shrink: 0; }
  .chip {
    font-size: 11px;
    font-weight: 500;
    padding: 2px 8px;
    border-radius: 999px;
    background: var(--surface-2);
    color: var(--muted);
    display: inline-flex;
    align-items: center;
    gap: 4px;
    line-height: 1.3;
    white-space: nowrap;
  }
  .chip.gpu { background: var(--green-soft); color: var(--green-text); font-weight: 600; }
  .chip.cpu { background: var(--amber-soft); color: var(--amber-text); font-weight: 600; }
  .chip.heavy { background: var(--red-soft); color: var(--red-text); font-weight: 600; }
  .chip.run { background: var(--accent-soft); color: var(--accent-text); font-weight: 600; }
  .chip.lite { background: var(--violet-soft); color: var(--violet-text); font-weight: 600; }
  .chip.fav-local { background: var(--amber-soft); color: var(--amber-text); font-weight: 600; }
  .chip.cat-code { background: var(--accent-soft); color: var(--accent-text); }
  .chip.cat-vision { background: var(--violet-soft); color: var(--violet-text); }
  .chip.cat-reason { background: var(--amber-soft); color: var(--amber-text); }
  .chip.cat-embed { background: var(--teal-soft); color: var(--teal-text); }
  .chip.cat-general { background: var(--surface-2); color: var(--muted); }

  .row-actions { display: flex; align-items: center; justify-content: flex-end; gap: 5px; flex-shrink: 0; }
  @media (max-width: 760px) { .row-actions { justify-content: flex-start; flex-wrap: wrap; padding-left: 24px; } }

  .batch-bar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    padding: 8px 14px;
    margin-bottom: 10px;
    background: var(--surface);
    border: 1px solid var(--line);
    border-radius: var(--radius);
    flex-wrap: wrap;
  }
  .batch-left, .batch-right { display: flex; align-items: center; gap: 7px; flex-wrap: wrap; }
  .batch-label { font-size: 12px; color: var(--muted); font-weight: 500; cursor: pointer; display: inline-flex; align-items: center; gap: 6px; }
  .chk-box { width: 15px; height: 15px; margin: 0; accent-color: var(--brand); cursor: pointer; flex-shrink: 0; }

  /* Workspace de Chat Avançado */
  .chat-workspace {
    background: var(--surface);
    border: 1px solid var(--line);
    border-radius: var(--radius);
    display: flex;
    flex-direction: column;
    min-height: calc(100vh - 150px);
    overflow: hidden;
  }
  .chat-topbar {
    padding: 10px 16px;
    border-bottom: 1px solid var(--line);
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    flex-wrap: wrap;
    background: var(--surface);
  }
  .chat-model-meta { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
  .chat-model-title { font-size: 14px; font-weight: 700; letter-spacing: -0.01em; }

  .chat-params-drawer {
    padding: 12px 16px;
    border-bottom: 1px solid var(--line);
    background: var(--surface-2);
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(160px, 1fr));
    gap: 10px;
  }
  .param-item { display: flex; flex-direction: column; gap: 4px; }
  .param-item label { font-size: 11px; font-weight: 600; color: var(--muted); display: flex; justify-content: space-between; }
  .param-item input, .param-item select, .param-item textarea {
    width: 100%;
    padding: 5px 8px;
    border-radius: 7px;
    border: 1px solid var(--line);
    background: var(--surface);
    color: var(--text);
    font-size: 12px;
    font-family: inherit;
    outline: none;
  }
  .param-item.wide { grid-column: 1 / -1; }

  .chat-messages {
    flex: 1;
    padding: 20px;
    display: flex;
    flex-direction: column;
    gap: 14px;
    overflow-y: auto;
    max-height: 64vh;
  }
  .msg {
    max-width: 84%;
    padding: 11px 15px;
    border-radius: 12px;
    font-size: 13.5px;
    line-height: 1.55;
    word-break: break-word;
  }
  .msg.user {
    align-self: flex-end;
    background: var(--accent);
    color: var(--accent-fg);
    border-bottom-right-radius: 4px;
    white-space: pre-wrap;
  }
  .msg.assistant {
    align-self: flex-start;
    background: var(--surface-2);
    border: 1px solid var(--line);
    color: var(--text);
    border-bottom-left-radius: 4px;
  }
  .msg.system-note {
    align-self: center;
    background: var(--pill);
    color: var(--muted);
    font-size: 11.5px;
    padding: 4px 12px;
    border-radius: 999px;
  }
  .msg-metrics {
    margin-top: 8px;
    padding-top: 6px;
    border-top: 1px solid var(--line);
    font-size: 11px;
    color: var(--muted);
    display: flex;
    align-items: center;
    gap: 10px;
    flex-wrap: wrap;
    font-family: "JetBrains Mono", ui-monospace, monospace;
  }
  .think-box {
    margin-bottom: 10px;
    border: 1px solid var(--line);
    border-radius: 8px;
    background: var(--surface);
    font-size: 12px;
  }
  .think-box summary {
    padding: 6px 10px;
    cursor: pointer;
    font-weight: 600;
    color: var(--muted);
    user-select: none;
  }
  .think-content {
    padding: 8px 10px;
    border-top: 1px solid var(--line);
    color: var(--muted);
    white-space: pre-wrap;
    font-size: 12px;
  }

  /* Blocos de código formatados */
  .md-body p { margin: 0 0 8px; }
  .md-body p:last-child { margin-bottom: 0; }
  .md-body ul { margin: 4px 0 8px; padding-left: 18px; }
  .md-code-wrap {
    margin: 8px 0;
    border-radius: 8px;
    overflow: hidden;
    background: var(--code-bg);
    color: var(--code-fg);
    border: 1px solid var(--line);
  }
  .md-code-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 5px 10px;
    background: rgba(255, 255, 255, 0.05);
    font-size: 11px;
    color: #a1a1aa;
    font-family: "JetBrains Mono", ui-monospace, monospace;
  }
  .md-copy-btn {
    border: 1px solid rgba(255, 255, 255, 0.14);
    background: transparent;
    color: #e4e4e7;
    border-radius: 5px;
    padding: 2px 7px;
    font-size: 10.5px;
    cursor: pointer;
  }
  .md-copy-btn:hover { background: rgba(255, 255, 255, 0.12); }
  .md-code-wrap pre {
    margin: 0;
    padding: 10px 12px;
    overflow-x: auto;
    font-size: 12px;
    line-height: 1.45;
  }
  .md-inline-code {
    background: rgba(125, 125, 125, 0.16);
    padding: 1px 5px;
    border-radius: 4px;
    font-size: 12px;
  }

  .chat-composer {
    padding: 12px 16px;
    border-top: 1px solid var(--line);
    background: var(--surface);
    display: flex;
    gap: 8px;
    align-items: flex-end;
  }
  .chat-composer textarea {
    flex: 1;
    min-height: 42px;
    max-height: 160px;
    padding: 10px 12px;
    border-radius: 10px;
    border: 1px solid var(--line);
    background: var(--surface-2);
    color: var(--text);
    font-family: inherit;
    font-size: 13.5px;
    resize: vertical;
    outline: none;
  }
  .chat-composer textarea:focus { border-color: var(--line-strong); background: var(--surface); }

  /* Arena / Benchmark Multi-Modelo */
  .arena-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
    gap: 12px;
    margin-top: 12px;
  }
  .arena-card {
    background: var(--surface-2);
    border: 1px solid var(--line);
    border-radius: 10px;
    padding: 12px;
    display: flex;
    flex-direction: column;
    gap: 8px;
  }

  /* Modais */
  .overlay {
    position: fixed;
    inset: 0;
    background: rgba(0, 0, 0, 0.45);
    backdrop-filter: blur(4px);
    display: none;
    align-items: center;
    justify-content: center;
    padding: 16px;
    z-index: 60;
  }
  .overlay.open { display: flex; }

  .sheet {
    width: 100%;
    max-width: 520px;
    background: var(--surface);
    border: 1px solid var(--line);
    border-radius: 14px;
    padding: 18px;
    max-height: 90vh;
    overflow-y: auto;
    box-shadow: var(--shadow-md);
  }
  .sheet-head { display: flex; align-items: center; justify-content: space-between; margin-bottom: 8px; }
  .sheet-title { font-size: 15px; font-weight: 700; display: flex; align-items: center; gap: 7px; }
  .sheet-sub { font-size: 12px; color: var(--muted); margin: 0 0 12px; word-break: break-word; }

  .field { margin-bottom: 11px; }
  .field label { display: block; font-size: 11px; font-weight: 600; color: var(--muted); margin-bottom: 4px; }
  .field input, .field select, .field textarea {
    width: 100%;
    padding: 7px 10px;
    border-radius: 8px;
    border: 1px solid var(--line);
    background: var(--surface-2);
    color: var(--text);
    font-size: 12.5px;
    font-family: inherit;
    outline: none;
  }
  .field input, .field select { height: 34px; }
  .field input:focus, .field select:focus, .field textarea:focus { border-color: var(--line-strong); }

  .seg {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 3px;
    background: var(--surface-2);
    padding: 3px;
    border-radius: 8px;
    border: 1px solid var(--line);
  }
  .seg button {
    border: none;
    height: 28px;
    border-radius: 6px;
    background: transparent;
    color: var(--muted);
    font-size: 12px;
    font-weight: 600;
    cursor: pointer;
  }
  .seg button.active { background: var(--surface); color: var(--text); box-shadow: var(--shadow-sm); }

  .est-box {
    background: var(--surface-2);
    border: 1px solid var(--line);
    border-radius: 10px;
    padding: 10px 12px;
    margin-bottom: 12px;
    font-size: 12px;
  }
  .est-row { display: flex; justify-content: space-between; margin-bottom: 6px; font-weight: 600; }
  .est-msg { margin-top: 6px; font-weight: 600; font-size: 11.5px; }

  .sheet-foot { display: flex; justify-content: flex-end; gap: 6px; margin-top: 14px; flex-wrap: wrap; }

  .toast {
    position: fixed;
    bottom: 20px;
    left: 50%;
    transform: translateX(-50%) translateY(14px);
    background: var(--accent);
    color: var(--accent-fg);
    padding: 8px 16px;
    border-radius: 999px;
    font-size: 12.5px;
    font-weight: 600;
    opacity: 0;
    pointer-events: none;
    transition: opacity 0.18s ease, transform 0.18s ease;
    z-index: 100;
    max-width: 90vw;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
    box-shadow: var(--shadow-md);
  }
  .toast.show { opacity: 1; transform: translateX(-50%) translateY(0); }

  .empty {
    padding: 36px 18px;
    text-align: center;
    color: var(--muted);
    font-size: 13px;
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 10px;
  }

  .hidden { display: none !important; }

  .agent-grid {
    display: grid;
    grid-template-columns: 270px minmax(0, 1fr);
    gap: 14px;
    align-items: start;
  }
  @media (max-width: 920px) { .agent-grid { grid-template-columns: 1fr; } }

  .panel-box {
    background: var(--surface);
    border: 1px solid var(--line);
    border-radius: var(--radius);
    padding: 14px;
    display: flex;
    flex-direction: column;
    gap: 12px;
  }
  .section-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    padding-bottom: 8px;
    border-bottom: 1px solid var(--line);
    flex-wrap: wrap;
  }
  .section-title { font-size: 13px; font-weight: 700; display: flex; align-items: center; gap: 7px; }
  .quick-chips { display: flex; align-items: center; gap: 6px; flex-wrap: wrap; }
  .quick-chip {
    border: 1px solid var(--line);
    background: var(--surface-2);
    color: var(--muted);
    padding: 3px 9px;
    border-radius: 999px;
    font-size: 11px;
    font-weight: 600;
    cursor: pointer;
  }
  .quick-chip:hover { color: var(--text); border-color: var(--line-strong); }

  .file-tree-list {
    max-height: 360px;
    overflow-y: auto;
    border: 1px solid var(--line);
    border-radius: 8px;
    background: var(--surface-2);
    padding: 6px;
    display: flex;
    flex-direction: column;
    gap: 2px;
  }
  .file-tree-item {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    padding: 4px 6px;
    border-radius: 6px;
    font-size: 11.5px;
    font-family: "JetBrains Mono", ui-monospace, monospace;
    cursor: pointer;
  }
  .file-tree-item:hover { background: var(--surface-hover); }

  .agent-output-box {
    background: var(--surface-2);
    border: 1px solid var(--line);
    border-radius: 10px;
    padding: 12px;
    min-height: 200px;
    max-height: 360px;
    overflow-y: auto;
    white-space: pre-wrap;
    word-break: break-word;
    font-size: 13px;
    line-height: 1.5;
  }
  .terminal-out {
    background: var(--code-bg);
    color: var(--code-fg);
    border: 1px solid var(--line);
    border-radius: 8px;
    padding: 10px 12px;
    font-family: "JetBrains Mono", ui-monospace, monospace;
    font-size: 11.5px;
    max-height: 200px;
    overflow-y: auto;
    white-space: pre-wrap;
  }
  .audit-grid {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(210px, 1fr));
    gap: 10px;
  }
  .audit-card {
    background: var(--surface-2);
    border: 1px solid var(--line);
    border-radius: 10px;
    padding: 10px 12px;
    display: flex;
    flex-direction: column;
    gap: 4px;
  }
  .chat-controls-inline { display: flex; align-items: center; gap: 6px; flex-wrap: wrap; }
  .chat-controls-inline select {
    height: 28px;
    padding: 0 8px;
    border-radius: 7px;
    border: 1px solid var(--line);
    background: var(--surface-2);
    color: var(--text);
    font-size: 12px;
  }
</style>
</head>
<body>
<div class="browser-chrome">
  <div class="browser-tabs-bar" id="browserTabsBar"></div>
  <div class="studio-subbar">
    <div class="header-inner">
      <div class="brand">
        <div class="logo-box">
          <svg class="ic" viewBox="0 0 24 24"><rect x="4" y="4" width="16" height="16" rx="4"/><circle cx="9.5" cy="11" r="1.2" fill="currentColor" stroke="none"/><circle cx="14.5" cy="11" r="1.2" fill="currentColor" stroke="none"/></svg>
        </div>
        <div style="min-width:0;">
          <div class="title-row">
            <h1>Ollama Studio</h1>
            <span class="status-pill" id="statusBadge">
              <span class="dot"></span>
              <span id="statusText">Online</span>
            </span>
          </div>
          <div class="path-sub" id="modelsDirText">~/.ollama/models</div>
        </div>
      </div>

      <div class="top-actions">
        <button type="button" class="icon-btn" id="themeToggleBtn" onclick="toggleTheme()" title="Alternar tema Claro/Escuro">
          <svg class="ic" viewBox="0 0 24 24"><circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41M2 12h2M20 12h2M6.34 17.66l-1.41 1.41M19.07 4.93l-1.41 1.41"/></svg>
        </button>
        <button type="button" class="btn btn-sm" onclick="openCompareArenaModal()" title="Comparar múltiplos modelos com o mesmo prompt">
          <span>Comparar Modelos</span>
        </button>
        <button type="button" class="btn btn-sm" onclick="openConfigModal()">
          <span>Pasta</span>
        </button>
        <button type="button" class="btn btn-sm" onclick="openImportModal()">
          <span>Importar</span>
        </button>
        <button type="button" class="btn btn-sm btn-soft-amber" onclick="restartOllama()">
          <span>Reiniciar</span>
        </button>
        <button type="button" class="icon-btn btn-primary" onclick="loadAll()" title="Atualizar" aria-label="Atualizar">
          <svg class="ic" viewBox="0 0 24 24"><polyline points="23 4 23 10 17 10"/><path d="M20.49 15a9 9 0 1 1-2.12-9.36L23 10"/></svg>
        </button>
      </div>
    </div>
  </div>
</div>

<div class="wrap">
  <div id="studioWorkspace">
    <section class="metrics">
      <div class="metric">
        <div class="metric-top">
          <span class="metric-k">GPU</span>
          <span class="chip" id="hwGpuBadge">Auto</span>
        </div>
        <div class="metric-v" id="hwGpuName">--</div>
        <div class="metric-foot">
          <span>Limite GPU</span>
          <strong id="hwSafeVram">-- GB</strong>
        </div>
      </div>

      <div class="metric">
        <div class="metric-top">
          <span class="metric-k">VRAM Livre</span>
          <span class="metric-foot" id="hwVramPct">--%</span>
        </div>
        <div class="metric-v" id="hwVramText">--</div>
        <div class="track"><div class="fill" id="vramBar" style="width:0%;background:var(--green);"></div></div>
      </div>

      <div class="metric">
        <div class="metric-top">
          <span class="metric-k">RAM Livre</span>
          <span class="metric-foot" id="hwRamPct">--%</span>
        </div>
        <div class="metric-v" id="hwRamText">--</div>
        <div class="track"><div class="fill" id="ramBar" style="width:0%;background:var(--amber);"></div></div>
      </div>

      <div class="metric">
        <div class="metric-top">
          <span class="metric-k">CPU</span>
          <span class="metric-foot" id="hwOsLabel">--</span>
        </div>
        <div class="metric-v" id="hwCpuText">--</div>
        <div class="metric-foot">
          <span>Híbrido</span>
          <strong id="hwSafeHybrid">-- GB</strong>
        </div>
      </div>
    </section>

    <!-- Barra de modelos atualmente carregados na memória (VRAM/RAM) com botão Descarregar -->
    <div class="active-vram-strip hidden" id="activeVramStrip">
      <div class="active-vram-items" id="activeVramItems"></div>
      <button type="button" class="btn btn-sm btn-soft-red" onclick="unloadAllModels()">Descarregar Todos</button>
    </div>

    <nav class="tabs">
      <button type="button" id="tabFavoritesBtn" onclick="switchTab('favorites')">
        <span>Favoritos</span>
        <span class="count-pill" id="tabFavoritesCount">0</span>
      </button>
      <button type="button" id="tabInstalledBtn" class="active" onclick="switchTab('installed')">
        <span>Local</span>
        <span class="count-pill" id="tabInstalledCount">0</span>
      </button>
      <button type="button" id="tabCatalogBtn" onclick="switchTab('catalog')">
        <span>Biblioteca</span>
        <span class="count-pill" id="catalogCount">0</span>
      </button>
      <button type="button" id="tabAgentBtn" onclick="switchTab('agent')">
        <span>Agente &amp; Código</span>
      </button>
      <button type="button" id="tabOfflineBtn" onclick="switchTab('offline')">
        <span>Kit Offline</span>
      </button>
    </nav>

    <!-- Favoritos -->
    <div id="viewFavorites" class="hidden">
      <div class="toolbar">
        <div class="filter-row">
          <span class="filter-lbl">Categoria:</span>
          <div class="tier-strip" id="favCategoryFilterPills">
            <button type="button" class="tier-btn active" data-cat="all" onclick="toggleFavCategoryFilter('all')">Todos</button>
            <button type="button" class="tier-btn" data-cat="Texto + Visão" onclick="toggleFavCategoryFilter('Texto + Visão')">Texto + Visão</button>
            <button type="button" class="tier-btn" data-cat="Texto + Código" onclick="toggleFavCategoryFilter('Texto + Código')">Texto + Código</button>
            <button type="button" class="tier-btn" data-cat="Texto / Geral" onclick="toggleFavCategoryFilter('Texto / Geral')">Texto / Geral</button>
            <button type="button" class="tier-btn" data-cat="Texto + Raciocínio" onclick="toggleFavCategoryFilter('Texto + Raciocínio')">Texto + Raciocínio</button>
            <button type="button" class="tier-btn" data-cat="Embedding (Sem Chat)" onclick="toggleFavCategoryFilter('Embedding (Sem Chat)')">Embedding</button>
          </div>
        </div>
        <div class="filter-row">
          <span class="filter-lbl">Hardware:</span>
          <div class="tier-strip" id="favTierFilterPills">
            <button type="button" class="tier-btn active" data-tier="all" onclick="setFavTierFilter('all')">Todos</button>
            <button type="button" class="tier-btn" data-tier="lite" onclick="setFavTierFilter('lite')">Leve ≤ 2.2 GB</button>
            <button type="button" class="tier-btn" data-tier="gpu100" onclick="setFavTierFilter('gpu100')">GPU</button>
            <button type="button" class="tier-btn" data-tier="hibrido" onclick="setFavTierFilter('hibrido')">Híbrido</button>
            <button type="button" class="tier-btn" data-tier="acima" onclick="setFavTierFilter('acima')">Acima</button>
          </div>
        </div>
        <div class="search-box">
          <input id="favSearch" type="text" placeholder="Buscar favorito..." oninput="renderFavorites()" />
          <select id="favSortSelect" onchange="renderFavorites()">
            <option value="name">Nome (A-Z)</option>
            <option value="size_desc">Maior tamanho</option>
            <option value="size_asc">Menor tamanho</option>
            <option value="active">Ativos primeiro</option>
          </select>
          <button type="button" class="btn" onclick="clearFavFilters()">Limpar</button>
        </div>
      </div>

      <div class="batch-bar" id="favBatchBar">
        <div class="batch-left">
          <label class="batch-label" for="chkAllFav">
            <input type="checkbox" class="chk-box" id="chkAllFav" onchange="toggleSelectAllFav(this.checked)" />
            <span>Selecionados:</span>
          </label>
          <span class="count-pill" id="selFavCount">0</span>
          <button type="button" class="btn btn-sm" id="btnClearFavSel" onclick="clearFavSelection()" style="display:none;">Limpar</button>
        </div>
        <div class="batch-right">
          <button type="button" class="btn btn-sm" id="btnFavBatchExport" onclick="openBatchExportModal('favorites')" disabled>Exportar (<span id="lblFavBatchExport">0</span>)</button>
          <button type="button" class="btn btn-sm btn-soft-red" id="btnFavBatchDelete" onclick="openBatchDeleteModal('favorites')" disabled>Excluir (<span id="lblFavBatchDelete">0</span>)</button>
        </div>
      </div>

      <div class="list-card" id="favoritesList"><div class="empty">Carregando...</div></div>
    </div>

    <!-- Local -->
    <div id="viewInstalled">
      <div class="toolbar">
        <div class="filter-row">
          <span class="filter-lbl">Categoria:</span>
          <div class="tier-strip" id="localCategoryFilterPills">
            <button type="button" class="tier-btn active" data-cat="all" onclick="toggleLocalCategoryFilter('all')">Todos</button>
            <button type="button" class="tier-btn" data-cat="Texto + Visão" onclick="toggleLocalCategoryFilter('Texto + Visão')">Texto + Visão</button>
            <button type="button" class="tier-btn" data-cat="Texto + Código" onclick="toggleLocalCategoryFilter('Texto + Código')">Texto + Código</button>
            <button type="button" class="tier-btn" data-cat="Texto / Geral" onclick="toggleLocalCategoryFilter('Texto / Geral')">Texto / Geral</button>
            <button type="button" class="tier-btn" data-cat="Texto + Raciocínio" onclick="toggleLocalCategoryFilter('Texto + Raciocínio')">Texto + Raciocínio</button>
            <button type="button" class="tier-btn" data-cat="Embedding (Sem Chat)" onclick="toggleLocalCategoryFilter('Embedding (Sem Chat)')">Embedding</button>
          </div>
        </div>
        <div class="filter-row">
          <span class="filter-lbl">Hardware:</span>
          <div class="tier-strip" id="localTierFilterPills">
            <button type="button" class="tier-btn active" data-tier="all" onclick="setLocalTierFilter('all')">Todos</button>
            <button type="button" class="tier-btn" data-tier="lite" onclick="setLocalTierFilter('lite')">Leve ≤ 2.2 GB</button>
            <button type="button" class="tier-btn" data-tier="gpu100" onclick="setLocalTierFilter('gpu100')">GPU</button>
            <button type="button" class="tier-btn" data-tier="hibrido" onclick="setLocalTierFilter('hibrido')">Híbrido</button>
            <button type="button" class="tier-btn" data-tier="acima" onclick="setLocalTierFilter('acima')">Acima</button>
          </div>
        </div>
        <div class="search-box">
          <input id="localSearch" type="text" placeholder="Buscar modelo local (nome, família, quantização)..." oninput="renderModels()" />
          <select id="localSortSelect" onchange="renderModels()">
            <option value="name">Nome (A-Z)</option>
            <option value="size_desc">Maior tamanho</option>
            <option value="size_asc">Menor tamanho</option>
            <option value="active">Ativos primeiro</option>
          </select>
          <button type="button" class="btn" onclick="clearLocalFilters()">Limpar</button>
        </div>
      </div>

      <div class="batch-bar" id="installedBatchBar">
        <div class="batch-left">
          <label class="batch-label" for="chkAllInstalled">
            <input type="checkbox" class="chk-box" id="chkAllInstalled" onchange="toggleSelectAllInstalled(this.checked)" />
            <span>Selecionados:</span>
          </label>
          <span class="count-pill" id="selInstalledCount">0</span>
          <button type="button" class="btn btn-sm" id="btnClearInstalledSel" onclick="clearInstalledSelection()" style="display:none;">Limpar</button>
        </div>
        <div class="batch-right">
          <button type="button" class="btn btn-sm" id="btnBatchExport" onclick="openBatchExportModal('installed')" disabled>Exportar (<span id="lblBatchExport">0</span>)</button>
          <button type="button" class="btn btn-sm btn-soft-red" id="btnBatchDelete" onclick="openBatchDeleteModal('installed')" disabled>Excluir (<span id="lblBatchDelete">0</span>)</button>
        </div>
      </div>

      <div class="list-card" id="modelsList"><div class="empty">Carregando...</div></div>
    </div>

    <!-- Biblioteca -->
    <div id="viewCatalog" class="hidden">
      <div class="toolbar">
        <div class="filter-row">
          <span class="filter-lbl">Categoria:</span>
          <div class="tier-strip" id="categoryFilterPills">
            <button type="button" class="tier-btn active" data-cat="all" onclick="toggleCategoryFilter('all')">Todos</button>
            <button type="button" class="tier-btn" data-cat="Texto + Visão" onclick="toggleCategoryFilter('Texto + Visão')">Texto + Visão</button>
            <button type="button" class="tier-btn" data-cat="Texto + Código" onclick="toggleCategoryFilter('Texto + Código')">Texto + Código</button>
            <button type="button" class="tier-btn" data-cat="Texto / Geral" onclick="toggleCategoryFilter('Texto / Geral')">Texto / Geral</button>
            <button type="button" class="tier-btn" data-cat="Texto + Raciocínio" onclick="toggleCategoryFilter('Texto + Raciocínio')">Texto + Raciocínio</button>
            <button type="button" class="tier-btn" data-cat="Embedding (Sem Chat)" onclick="toggleCategoryFilter('Embedding (Sem Chat)')">Embedding</button>
          </div>
        </div>
        <div class="filter-row">
          <span class="filter-lbl">Hardware:</span>
          <div class="tier-strip" id="tierFilterPills">
            <button type="button" class="tier-btn active" data-tier="all" onclick="setTierFilter('all')">Todos</button>
            <button type="button" class="tier-btn" data-tier="lite" onclick="setTierFilter('lite')">Leve ≤ 2.2 GB</button>
            <button type="button" class="tier-btn" data-tier="gpu100" onclick="setTierFilter('gpu100')">GPU</button>
            <button type="button" class="tier-btn" data-tier="hibrido" onclick="setTierFilter('hibrido')">Híbrido</button>
            <button type="button" class="tier-btn" data-tier="acima" onclick="setTierFilter('acima')">Acima</button>
          </div>
        </div>
        <div class="search-box">
          <input id="catalogSearch" type="text" placeholder="Buscar ou digitar modelo (ex: qwen3:8b)..." oninput="renderCatalog()" onkeydown="if(event.key==='Enter') pullCustomInput()" />
          <button type="button" class="btn" onclick="syncLibraryCatalog()">Sincronizar</button>
          <button type="button" class="btn btn-primary" onclick="pullCustomInput()">Baixar</button>
        </div>
      </div>

      <div class="downloads-panel hidden" id="downloadsQueuePanel">
        <div class="downloads-panel-head">
          <div class="downloads-panel-title">
            <span>Downloads</span>
            <span class="count-pill" id="downloadsQueueCount">0</span>
          </div>
          <div class="row-actions">
            <button type="button" class="btn btn-sm" onclick="clearFinishedDownloads()">Limpar concluídos</button>
          </div>
        </div>
        <div id="downloadsQueueList"></div>
      </div>

      <div class="batch-bar" id="catalogBatchBar">
        <div class="batch-left">
          <label class="batch-label" for="chkAllCatalog">
            <input type="checkbox" class="chk-box" id="chkAllCatalog" onchange="toggleSelectAllCatalog(this.checked)" />
            <span>Fila:</span>
          </label>
          <span class="count-pill" id="selCatalogCount">0</span>
          <button type="button" class="btn btn-sm" id="btnClearCatalogSel" onclick="clearCatalogSelection()" style="display:none;">Limpar</button>
        </div>
        <div class="batch-right">
          <button type="button" class="btn btn-sm btn-primary" id="btnBatchPull" onclick="pullSelectedCatalog()" disabled>Baixar (<span id="lblBatchPull">0</span>)</button>
        </div>
      </div>

      <div class="list-card" id="catalogList"><div class="empty">Carregando...</div></div>
    </div>

    <!-- Agente & Código -->
    <div id="viewAgent" class="hidden">
      <div class="toolbar">
        <div class="search-box">
          <input id="agentProjectDir" type="text" placeholder="Pasta do projeto (ex: D:\Projetos\meu_app)" oninput="this.value = normalizePathDisplay(this.value)" />
          <button type="button" class="btn btn-primary" onclick="loadAgentTree()">Carregar Pasta</button>
          <button type="button" class="btn" onclick="launchAiderProject()">Abrir Aider CLI</button>
        </div>
        <div class="filter-row" style="justify-content:space-between;">
          <div class="chat-controls-inline">
            <select id="agentModelSelect" style="min-width:200px;"></select>
            <select id="agentCtxSelect">
              <option value="4096">Contexto 4K</option>
              <option value="6144" selected>Contexto 6K</option>
              <option value="8192">Contexto 8K</option>
              <option value="16384">Contexto 16K</option>
            </select>
            <select id="agentPhaseSelect">
              <option value="spec">1. Arquiteto (SPEC + TASKS)</option>
              <option value="implement" selected>2. Executor (Arquivo completo)</option>
              <option value="fix">3. Debug (Corrigir erro)</option>
            </select>
          </div>
          <span class="chip" id="agentTokenBudget">0 tokens (0 arq)</span>
        </div>
      </div>

      <div class="agent-grid">
        <div class="panel-box">
          <div class="section-head">
            <span class="section-title">Arquivos</span>
            <button type="button" class="btn btn-sm" onclick="clearAgentFileSelection()">Limpar</button>
          </div>
          <input id="agentFileFilter" type="text" placeholder="Filtrar..." oninput="renderAgentTree()" style="height:30px;padding:0 9px;border-radius:7px;border:1px solid var(--line);background:var(--surface-2);color:var(--text);font-size:12px;outline:none;" />
          <div class="file-tree-list" id="agentFileTree">
            <div style="padding:14px;color:var(--muted);font-size:12px;text-align:center;">Carregue uma pasta acima.</div>
          </div>
        </div>

        <div style="display:flex;flex-direction:column;gap:12px;min-width:0;">
          <div class="panel-box">
            <div class="section-head">
              <span class="section-title">Execução</span>
              <div class="quick-chips">
                <button type="button" class="quick-chip" onclick="setAgentPreset('spec')">+ SPEC.md</button>
                <button type="button" class="quick-chip" onclick="setAgentPreset('next_task')">+ Próxima Tarefa</button>
                <button type="button" class="quick-chip" onclick="setAgentPreset('review')">+ Revisar Bugs</button>
              </div>
            </div>
            <div style="display:flex;gap:8px;align-items:flex-end;">
              <textarea id="agentPromptBox" style="flex:1;min-height:64px;padding:10px 12px;border-radius:8px;border:1px solid var(--line);background:var(--surface-2);color:var(--text);font-family:inherit;font-size:13px;outline:none;" placeholder="Descreva a tarefa..."></textarea>
              <button type="button" class="btn btn-primary" id="btnAgentRun" onclick="runAgentTask()">Executar</button>
              <button type="button" class="btn btn-soft-red hidden" id="btnAgentStop" onclick="stopAgentTask()">Parar</button>
            </div>
            <div class="agent-output-box" id="agentOutputBox">A resposta do agente aparecerá aqui em tempo real.</div>
            <div id="agentParsedFilesBox" class="hidden" style="border:1px solid var(--green);border-radius:10px;padding:10px 12px;background:var(--green-soft);">
              <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px;flex-wrap:wrap;gap:8px;">
                <strong style="font-size:12.5px;color:var(--green-text);" id="agentParsedTitle">Arquivos detectados</strong>
                <button type="button" class="btn btn-sm btn-soft-green" onclick="applyAgentFilesToDisk()">Gravar no Disco (com backup)</button>
              </div>
              <div id="agentParsedFilesList" style="display:flex;flex-direction:column;gap:4px;font-size:12px;"></div>
            </div>
          </div>

          <div class="panel-box">
            <div class="section-head">
              <span class="section-title">Terminal</span>
              <div class="quick-chips">
                <button type="button" class="quick-chip" onclick="setCmdPreset('python main.py')">python main.py</button>
                <button type="button" class="quick-chip" onclick="setCmdPreset('pytest')">pytest</button>
                <button type="button" class="quick-chip" onclick="setCmdPreset('git status')">git status</button>
              </div>
            </div>
            <div class="search-box">
              <input id="agentCmdInput" type="text" value="python --version" placeholder="Comando no projeto..." onkeydown="if(event.key==='Enter') runAgentTerminalCmd()" />
              <button type="button" class="btn btn-sm btn-soft-amber" onclick="runAgentTerminalCmd()">Rodar</button>
              <button type="button" class="btn btn-sm btn-soft-red" onclick="sendTerminalErrorToAgent()">Corrigir Erro</button>
            </div>
            <div class="terminal-out" id="agentTerminalOut">Terminal pronto.</div>
          </div>
        </div>
      </div>
    </div>

    <!-- Kit Offline -->
    <div id="viewOffline" class="hidden">
      <div class="panel-box" style="margin-bottom:12px;">
        <div class="section-head">
          <div>
            <div class="section-title">Diagnóstico do Ambiente</div>
            <div style="font-size:12px;color:var(--muted);">Ferramentas locais e configuração do Continue.dev.</div>
          </div>
          <div class="row-actions">
            <button type="button" class="btn btn-sm btn-primary" onclick="loadOfflineAudit()">Atualizar</button>
            <button type="button" class="btn btn-sm btn-soft-green" onclick="syncContinueOffline()">Configurar Continue.dev</button>
          </div>
        </div>
        <div class="audit-grid" id="offlineAuditGrid"><div style="color:var(--muted);font-size:12px;">Carregando...</div></div>
      </div>

      <div class="panel-box">
        <div class="section-head">
          <div>
            <div class="section-title">Cache de Pacotes Python (pip download)</div>
            <div style="font-size:12px;color:var(--muted);">Instale offline com <code>pip install --no-index --find-links=pasta pacote</code>.</div>
          </div>
          <div class="quick-chips">
            <button type="button" class="quick-chip" onclick="setPipPreset('aider-chat pytest requests')">+ Agente/Base</button>
            <button type="button" class="quick-chip" onclick="setPipPreset('fastapi uvicorn pydantic sqlalchemy')">+ Web/API</button>
            <button type="button" class="quick-chip" onclick="setPipPreset('pandas numpy openpyxl matplotlib')">+ Dados</button>
          </div>
        </div>
        <div class="search-box">
          <input id="pipCacheDir" type="text" placeholder="Pasta destino (ex: D:\ollama\offline_wheels)" oninput="this.value = normalizePathDisplay(this.value)" />
          <input id="pipCachePkgs" type="text" value="aider-chat pytest requests fastapi uvicorn" placeholder="Pacotes separados por espaço" />
          <button type="button" class="btn btn-primary" onclick="downloadOfflinePip()">Baixar Pacotes</button>
        </div>
        <div class="terminal-out" id="pipCacheOut">Pronto para baixar pacotes Python offline.</div>
      </div>
    </div>
  </div>

  <div id="chatWorkspaceContainer" class="hidden"></div>
</div>

<div class="overlay" id="modalOverlay" onclick="if(event.target===this) closeModal()">
  <div class="sheet" id="modalContent"></div>
</div>

<div class="toast" id="toast"></div>

<script>
  const STUDIO_TOKEN = "__STUDIO_TOKEN__";

  let hwSpecs = {
    os: "", gpu_name: "CPU", has_gpu: false,
    vram_total_gb: 0, vram_free_gb: 0, safe_vram_model_gb: 0,
    ram_total_gb: 8, ram_free_gb: 4, safe_total_hybrid_gb: 4, suggested_max_gb: 6
  };
  let modelsData = [];
  let favoriteNames = new Set();
  let runningMap = {};
  let catalogData = [];
  let pullJobs = {};
  let defaultExportDir = "";
  let currentTab = "installed";
  let pullMode = "auto";

  let tierFilter = "all";
  let selectedCategories = new Set();
  let localTierFilter = "all";
  let selectedLocalCategories = new Set();
  let favTierFilter = "all";
  let selectedFavCategories = new Set();

  let pullPollTimer = null;
  let selectedInstalled = new Set();
  let selectedFavorites = new Set();
  let selectedCatalog = new Set();
  let lastFilteredCatalog = [];
  let lastFilteredInstalled = [];
  let lastFilteredFavorites = [];

  let chatTabs = [];
  let activeBrowserTab = "studio";
  let tabSeq = 1;

  const ALL_CATEGORIES = [
    "Texto + Visão",
    "Texto + Código",
    "Texto / Geral",
    "Texto + Raciocínio",
    "Embedding (Sem Chat)"
  ];

  const EXECUTION_PRESETS = {
    coder: {
      label: "Código Preciso",
      system: "Você é um engenheiro de software sênior. Escreva código completo, funcional e sem placeholders ('TODO', '...').",
      temperature: 0.15, top_p: 0.9, top_k: 40, repeat_penalty: 1.1, num_ctx: 8192, num_predict: -1, formatJson: false, think: false
    },
    reasoning: {
      label: "Análise & Raciocínio",
      system: "Analise o problema passo a passo com rigor técnico e apresente uma conclusão estruturada e objetiva.",
      temperature: 0.3, top_p: 0.92, top_k: 40, repeat_penalty: 1.08, num_ctx: 8192, num_predict: -1, formatJson: false, think: true
    },
    creative: {
      label: "Criativo",
      system: "Seja claro, criativo e expressivo na escrita.",
      temperature: 0.85, top_p: 0.95, top_k: 60, repeat_penalty: 1.05, num_ctx: 4096, num_predict: -1, formatJson: false, think: false
    },
    json: {
      label: "JSON Estruturado",
      system: "Responda exclusivamente em formato JSON válido, sem texto fora do objeto JSON.",
      temperature: 0.1, top_p: 0.9, top_k: 20, repeat_penalty: 1.05, num_ctx: 4096, num_predict: -1, formatJson: true, think: false
    },
    free: {
      label: "Chat Livre",
      system: "",
      temperature: 0.7, top_p: 0.9, top_k: 40, repeat_penalty: 1.1, num_ctx: 6144, num_predict: -1, formatJson: false, think: false
    }
  };

  const IC = {
    play: `<svg class="ic" viewBox="0 0 24 24"><polygon points="6 4 20 12 6 20 6 4" fill="currentColor" stroke="none"/></svg>`,
    send: `<svg class="ic" viewBox="0 0 24 24"><line x1="22" y1="2" x2="11" y2="13"/><polygon points="22 2 15 22 11 13 2 9 22 2"/></svg>`,
    stop: `<svg class="ic" viewBox="0 0 24 24"><rect x="6" y="6" width="12" height="12" rx="2" fill="currentColor" stroke="none"/></svg>`,
    pause: `<svg class="ic" viewBox="0 0 24 24"><rect x="6" y="5" width="4" height="14" rx="1" fill="currentColor" stroke="none"/><rect x="14" y="5" width="4" height="14" rx="1" fill="currentColor" stroke="none"/></svg>`,
    sliders: `<svg class="ic" viewBox="0 0 24 24"><line x1="4" y1="21" x2="4" y2="14"/><line x1="4" y1="10" x2="4" y2="3"/><line x1="12" y1="21" x2="12" y2="12"/><line x1="12" y1="8" x2="12" y2="3"/><line x1="20" y1="21" x2="20" y2="16"/><line x1="20" y1="12" x2="20" y2="3"/><line x1="1" y1="14" x2="7" y2="14"/><line x1="9" y1="8" x2="15" y2="8"/><line x1="17" y1="16" x2="23" y2="16"/></svg>`,
    copy: `<svg class="ic" viewBox="0 0 24 24"><rect x="9" y="9" width="13" height="13" rx="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/></svg>`,
    edit: `<svg class="ic" viewBox="0 0 24 24"><path d="M12 20h9"/><path d="M16.5 3.5a2.121 2.121 0 0 1 3 3L7 19l-4 1 1-4L16.5 3.5z"/></svg>`,
    export: `<svg class="ic" viewBox="0 0 24 24"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="17 8 12 3 7 8"/><line x1="12" y1="3" x2="12" y2="15"/></svg>`,
    trash: `<svg class="ic" viewBox="0 0 24 24"><polyline points="3 6 5 6 21 6"/><path d="M19 6l-1 14a2 2 0 0 1-2 2H8a2 2 0 0 1-2-2L5 6"/></svg>`,
    download: `<svg class="ic" viewBox="0 0 24 24"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="7 10 12 15 17 10"/><line x1="12" y1="15" x2="12" y2="3"/></svg>`,
    close: `<svg class="ic" viewBox="0 0 24 24"><line x1="18" y1="6" x2="6" y2="18"/><line x1="6" y1="6" x2="18" y2="18"/></svg>`,
    starOutline: `<svg class="ic" viewBox="0 0 24 24"><polygon points="12 2 15.09 8.26 22 9.27 17 14.14 18.18 21.02 12 17.77 5.82 21.02 7 14.14 2 9.27 8.91 8.26 12 2"/></svg>`,
    starFilled: `<svg class="ic" viewBox="0 0 24 24"><polygon points="12 2 15.09 8.26 22 9.27 17 14.14 18.18 21.02 12 17.77 5.82 21.02 7 14.14 2 9.27 8.91 8.26 12 2" fill="currentColor"/></svg>`
  };

  function initTheme() {
    const saved = localStorage.getItem("ollama_studio_theme");
    const prefersDark = window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches;
    const theme = saved || (prefersDark ? "dark" : "light");
    document.documentElement.setAttribute("data-theme", theme);
  }

  function toggleTheme() {
    const cur = document.documentElement.getAttribute("data-theme") || "light";
    const next = cur === "dark" ? "light" : "dark";
    document.documentElement.setAttribute("data-theme", next);
    localStorage.setItem("ollama_studio_theme", next);
  }

  function normalizePathDisplay(p) {
    return String(p || "").replace(/\\{2,}/g, "\\").trim();
  }

  function escapeHtml(str) {
    return String(str ?? "").replace(/[&<>"']/g, c => ({
      "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"
    }[c]));
  }

  function escapeAttr(str) {
    return String(str ?? "")
      .replace(/\\/g, "\\\\")
      .replace(/'/g, "\\'")
      .replace(/"/g, "&quot;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;");
  }

  function renderSafeMarkdown(rawText) {
    const text = String(rawText || "");
    const codeBlocks = [];
    const withPlaceholders = text.replace(/```([a-zA-Z0-9_-]*)\r?\n([\s\S]*?)```/g, (_, lang, code) => {
      const idx = codeBlocks.length;
      codeBlocks.push({ lang: lang || "code", code });
      return `@@CODEBLOCK_${idx}@@`;
    });

    let safe = escapeHtml(withPlaceholders);
    safe = safe.replace(/`([^`\n]+)`/g, `<code class="md-inline-code">$1</code>`);
    safe = safe.replace(/\*\*([^*\n]+)\*\*/g, `<strong>$1</strong>`);
    safe = safe.replace(/\r?\n/g, "<br>");

    for (let i = 0; i < codeBlocks.length; i++) {
      const blk = codeBlocks[i];
      const encoded = encodeURIComponent(blk.code);
      const htmlBlk = `
        <div class="md-code-wrap">
          <div class="md-code-head">
            <span>${escapeHtml(blk.lang)}</span>
            <button type="button" class="md-copy-btn" onclick="copyCodeBlock(this, '${encoded}')">Copiar</button>
          </div>
          <pre><code>${escapeHtml(blk.code)}</code></pre>
        </div>
      `;
      safe = safe.replace(`@@CODEBLOCK_${i}@@`, htmlBlk);
    }
    return `<div class="md-body">${safe}</div>`;
  }

  function copyCodeBlock(btn, encodedCode) {
    const code = decodeURIComponent(encodedCode);
    navigator.clipboard.writeText(code).then(() => {
      const orig = btn.textContent;
      btn.textContent = "Copiado!";
      setTimeout(() => { btn.textContent = orig; }, 1400);
    }).catch(() => showToast("Falha ao copiar."));
  }

  function renderBrowserTabs() {
    const bar = document.getElementById("browserTabsBar");
    const isStudioActive = activeBrowserTab === "studio";

    let html = `
      <button type="button" class="browser-tab ${isStudioActive ? "active" : ""}" onclick="selectBrowserTab('studio')">
        <span class="browser-tab-label">Workspace</span>
      </button>
    `;

    for (const t of chatTabs) {
      const isAct = activeBrowserTab === t.id;
      const dotColor = t.status === "ready" || t.status === "sending"
        ? "var(--green)"
        : (t.status === "loading" ? "var(--amber)" : "var(--muted)");
      html += `
        <div class="browser-tab ${isAct ? "active" : ""}" onclick="selectBrowserTab('${escapeAttr(t.id)}')" title="${escapeAttr(t.model)}">
          <span class="tab-live-dot" style="background:${dotColor};"></span>
          <span class="browser-tab-label">${escapeHtml(t.model)}</span>
          <button type="button" class="tab-close-btn" title="Fechar aba" onclick="event.stopPropagation(); closeChatTab('${escapeAttr(t.id)}')">×</button>
        </div>
      `;
    }

    html += `<button type="button" class="new-tab-btn" onclick="openNewChatTabPicker()" title="Nova aba de modelo">+</button>`;
    bar.innerHTML = html;

    const activeChat = chatTabs.find(t => t.id === activeBrowserTab);
    document.title = activeChat ? `Ollama Studio · ${activeChat.model}` : "Ollama Studio";
  }

  function selectBrowserTab(tabId) {
    activeBrowserTab = tabId;
    renderBrowserTabs();
    syncWorkspaceVisibility();
  }

  function syncWorkspaceVisibility() {
    const studioEl = document.getElementById("studioWorkspace");
    const chatEl = document.getElementById("chatWorkspaceContainer");
    const activeChat = chatTabs.find(t => t.id === activeBrowserTab);

    if (activeChat) {
      studioEl.classList.add("hidden");
      chatEl.classList.remove("hidden");
      renderActiveChatWorkspace(activeChat);
    } else {
      activeBrowserTab = "studio";
      chatEl.classList.add("hidden");
      studioEl.classList.remove("hidden");
    }
  }

  function createDefaultTabOptions(presetKey = "coder") {
    const p = EXECUTION_PRESETS[presetKey] || EXECUTION_PRESETS.coder;
    return {
      preset: presetKey,
      systemPrompt: p.system,
      temperature: p.temperature,
      top_p: p.top_p,
      top_k: p.top_k,
      repeat_penalty: p.repeat_penalty,
      num_ctx: p.num_ctx,
      num_predict: p.num_predict,
      num_gpu: "",
      seed: "",
      keep_alive: "30m",
      formatJson: p.formatJson,
      think: p.think,
      showParams: false
    };
  }

  async function runModelInChatTab(modelName) {
    let tab = chatTabs.find(t => t.model === modelName);
    if (!tab) {
      tab = {
        id: `chat-${tabSeq++}`,
        model: modelName,
        status: "loading",
        messages: [],
        draft: "",
        abortController: null,
        opts: createDefaultTabOptions("coder")
      };
      chatTabs.push(tab);
    } else {
      tab.status = "loading";
    }

    activeBrowserTab = tab.id;
    renderBrowserTabs();
    syncWorkspaceVisibility();
    showToast(`Carregando ${modelName}...`);

    try {
      await api("/api/run", "POST", { model: modelName, keep_alive: tab.opts.keep_alive });
      tab.status = "ready";
      if (!tab.messages.length) {
        tab.messages.push({ role: "system-note", content: `${modelName} carregado na memória.` });
      }
      await loadAll();
    } catch (e) {
      tab.status = "error";
      tab.messages.push({ role: "system-note", content: `Erro ao iniciar ${modelName}: ${e.message}` });
      showToast(e.message);
    }

    if (activeBrowserTab === tab.id) {
      renderActiveChatWorkspace(tab);
      renderBrowserTabs();
    }
  }

  function closeChatTab(tabId) {
    const idx = chatTabs.findIndex(t => t.id === tabId);
    if (idx === -1) return;
    const targetTab = chatTabs[idx];
    if (targetTab && targetTab.abortController) targetTab.abortController.abort();
    chatTabs.splice(idx, 1);

    if (activeBrowserTab === tabId) {
      activeBrowserTab = chatTabs.length > 0 ? chatTabs[Math.min(idx, chatTabs.length - 1)].id : "studio";
    }
    renderBrowserTabs();
    syncWorkspaceVisibility();
  }

  function openNewChatTabPicker() {
    if (!modelsData.length) return showToast("Nenhum modelo local instalado.");
    const opts = modelsData.map(m => `<option value="${escapeAttr(m.name)}">${escapeHtml(m.name)}</option>`).join("");
    openModal(`
      ${sheetHeader("Executar em nova aba", IC.play, "Escolha um modelo local")}
      <div class="field">
        <label>Modelo</label>
        <select id="selNewTabModel">${opts}</select>
      </div>
      <div class="sheet-foot">
        <button type="button" class="btn" onclick="closeModal()">Cancelar</button>
        <button type="button" class="btn btn-primary" onclick="submitNewChatTab()">Executar</button>
      </div>
    `);
  }

  function submitNewChatTab() {
    const sel = document.getElementById("selNewTabModel");
    if (!sel || !sel.value) return;
    const modelName = sel.value;
    closeModal();
    runModelInChatTab(modelName);
  }

  function applyChatPreset(tabId, presetKey) {
    const tab = chatTabs.find(t => t.id === tabId);
    const p = EXECUTION_PRESETS[presetKey];
    if (!tab || !p) return;
    tab.opts.preset = presetKey;
    tab.opts.systemPrompt = p.system;
    tab.opts.temperature = p.temperature;
    tab.opts.top_p = p.top_p;
    tab.opts.top_k = p.top_k;
    tab.opts.repeat_penalty = p.repeat_penalty;
    tab.opts.num_ctx = p.num_ctx;
    tab.opts.num_predict = p.num_predict;
    tab.opts.formatJson = p.formatJson;
    tab.opts.think = p.think;
    if (activeBrowserTab === tabId) renderActiveChatWorkspace(tab);
  }

  function updateChatOpt(tabId, key, val) {
    const tab = chatTabs.find(t => t.id === tabId);
    if (!tab) return;
    tab.opts[key] = val;
  }

  function toggleChatParamsDrawer(tabId) {
    const tab = chatTabs.find(t => t.id === tabId);
    if (!tab) return;
    tab.opts.showParams = !tab.opts.showParams;
    if (activeBrowserTab === tabId) renderActiveChatWorkspace(tab);
  }

  function handleChatImageAttach(tabId, inputEl) {
    const tab = chatTabs.find(t => t.id === tabId);
    const file = inputEl?.files?.[0];
    if (!tab || !file) return;
    const reader = new FileReader();
    reader.onload = () => {
      const b64 = String(reader.result || "").split(",")[1] || "";
      tab.pendingImageB64 = b64;
      tab.pendingImageName = file.name;
      if (activeBrowserTab === tabId) renderActiveChatWorkspace(tab);
    };
    reader.readAsDataURL(file);
  }

  function renderActiveChatWorkspace(tab) {
    const container = document.getElementById("chatWorkspaceContainer");
    const runInfo = runningMap[tab.model];
    const statusBadgeText = tab.status === "loading"
      ? "Carregando..."
      : (tab.status === "sending" ? "Gerando..." : (runInfo ? `VRAM ${runInfo.pctGpu}%` : "Pronto"));

    const o = tab.opts;
    const presetOpts = Object.entries(EXECUTION_PRESETS)
      .map(([k, v]) => `<option value="${k}" ${o.preset === k ? "selected" : ""}>${escapeHtml(v.label)}</option>`)
      .join("");

    const msgsHtml = tab.messages.length
      ? tab.messages.map((m, idx) => {
          const isStreamingMsg = tab.status === "sending" && m.role === "assistant" && idx === tab.messages.length - 1;
          if (m.role === "system-note") {
            return `<div class="msg system-note">${escapeHtml(m.content)}</div>`;
          }
          if (m.role === "user") {
            const imgBadge = m.hasImage ? `<div class="chip" style="margin-bottom:4px;">Imagem anexada</div>` : "";
            return `<div class="msg user">${imgBadge}${escapeHtml(m.content)}</div>`;
          }
          const thinkHtml = m.thinking
            ? `<details class="think-box" ${isStreamingMsg ? "open" : ""}><summary>Raciocínio</summary><div class="think-content">${escapeHtml(m.thinking)}</div></details>`
            : "";
          const metricsHtml = m.metrics
            ? `<div class="msg-metrics"><span>${m.metrics.tps} tok/s</span><span>${m.metrics.evalCount} tokens</span><span>${m.metrics.durationSec}s</span></div>`
            : "";
          const bodyHtml = isStreamingMsg
            ? `<div style="white-space:pre-wrap;">${escapeHtml(m.content)}▌</div>`
            : renderSafeMarkdown(m.content);
          return `<div class="msg assistant" id="chatMsg-${escapeAttr(tab.id)}-${idx}">${thinkHtml}${bodyHtml}${metricsHtml}</div>`;
        }).join("")
      : `<div class="empty"><span>Envie uma mensagem para <strong>${escapeHtml(tab.model)}</strong>.</span></div>`;

    const paramsDrawerHtml = o.showParams ? `
      <div class="chat-params-drawer">
        <div class="param-item">
          <label><span>Temperatura</span><span>${o.temperature}</span></label>
          <input type="number" step="0.05" min="0" max="2" value="${o.temperature}" onchange="updateChatOpt('${escapeAttr(tab.id)}', 'temperature', parseFloat(this.value))" />
        </div>
        <div class="param-item">
          <label><span>Contexto (num_ctx)</span></label>
          <select onchange="updateChatOpt('${escapeAttr(tab.id)}', 'num_ctx', parseInt(this.value, 10))">
            ${[2048, 4096, 6144, 8192, 16384, 32768, 65536].map(c => `<option value="${c}" ${Number(o.num_ctx) === c ? "selected" : ""}>${c / 1024}K (${c})</option>`).join("")}
          </select>
        </div>
        <div class="param-item">
          <label><span>Top P</span><span>${o.top_p}</span></label>
          <input type="number" step="0.05" min="0" max="1" value="${o.top_p}" onchange="updateChatOpt('${escapeAttr(tab.id)}', 'top_p', parseFloat(this.value))" />
        </div>
        <div class="param-item">
          <label><span>Top K</span></label>
          <input type="number" min="1" max="500" value="${o.top_k}" onchange="updateChatOpt('${escapeAttr(tab.id)}', 'top_k', parseInt(this.value, 10))" />
        </div>
        <div class="param-item">
          <label><span>Repeat Penalty</span></label>
          <input type="number" step="0.05" min="0.5" max="2.5" value="${o.repeat_penalty}" onchange="updateChatOpt('${escapeAttr(tab.id)}', 'repeat_penalty', parseFloat(this.value))" />
        </div>
        <div class="param-item">
          <label><span>Max Tokens (-1 = livre)</span></label>
          <input type="number" min="-1" max="65536" value="${o.num_predict}" onchange="updateChatOpt('${escapeAttr(tab.id)}', 'num_predict', parseInt(this.value, 10))" />
        </div>
        <div class="param-item">
          <label><span>Camadas GPU (vazio = auto)</span></label>
          <input type="number" min="0" max="999" placeholder="Auto" value="${escapeAttr(o.num_gpu)}" onchange="updateChatOpt('${escapeAttr(tab.id)}', 'num_gpu', this.value)" />
        </div>
        <div class="param-item">
          <label><span>Seed (vazio = aleatório)</span></label>
          <input type="number" min="0" placeholder="Aleatório" value="${escapeAttr(o.seed)}" onchange="updateChatOpt('${escapeAttr(tab.id)}', 'seed', this.value)" />
        </div>
        <div class="param-item">
          <label><span>Keep Alive</span></label>
          <select onchange="updateChatOpt('${escapeAttr(tab.id)}', 'keep_alive', this.value)">
            ${["5m", "15m", "30m", "1h", "0"].map(k => `<option value="${k}" ${o.keep_alive === k ? "selected" : ""}>${k === "0" ? "Descarregar após resposta" : k}</option>`).join("")}
          </select>
        </div>
        <div class="param-item">
          <label><span>Opções Especiais</span></label>
          <div style="display:flex;gap:10px;align-items:center;height:28px;">
            <label style="display:inline-flex;align-items:center;gap:4px;cursor:pointer;">
              <input type="checkbox" ${o.formatJson ? "checked" : ""} onchange="updateChatOpt('${escapeAttr(tab.id)}', 'formatJson', this.checked)" /> JSON
            </label>
            <label style="display:inline-flex;align-items:center;gap:4px;cursor:pointer;">
              <input type="checkbox" ${o.think ? "checked" : ""} onchange="updateChatOpt('${escapeAttr(tab.id)}', 'think', this.checked)" /> Think
            </label>
          </div>
        </div>
        <div class="param-item wide">
          <label><span>System Prompt</span></label>
          <textarea rows="2" onchange="updateChatOpt('${escapeAttr(tab.id)}', 'systemPrompt', this.value)">${escapeHtml(o.systemPrompt)}</textarea>
        </div>
      </div>
    ` : "";

    container.innerHTML = `
      <div class="chat-workspace">
        <div class="chat-topbar">
          <div class="chat-model-meta">
            <span class="chat-model-title">${escapeHtml(tab.model)}</span>
            <span class="chip run">${escapeHtml(statusBadgeText)}</span>
            ${o.formatJson ? `<span class="chip lite">JSON</span>` : ""}
            ${o.think ? `<span class="chip cpu">Think</span>` : ""}
          </div>
          <div class="chat-controls-inline">
            <select onchange="applyChatPreset('${escapeAttr(tab.id)}', this.value)" title="Preset de Execução">
              ${presetOpts}
            </select>
            <button type="button" class="btn btn-sm ${o.showParams ? "btn-primary" : ""}" onclick="toggleChatParamsDrawer('${escapeAttr(tab.id)}')">
              ${IC.sliders}<span>Parâmetros</span>
            </button>
            <label class="btn btn-sm" style="cursor:pointer;" title="Anexar imagem (modelos Visão)">
              <span>${tab.pendingImageName ? "Img: " + escapeHtml(tab.pendingImageName.slice(0, 12)) : "+ Imagem"}</span>
              <input type="file" accept="image/*" style="display:none;" onchange="handleChatImageAttach('${escapeAttr(tab.id)}', this)" />
            </label>
            <button type="button" class="btn btn-sm" onclick="clearChatTab('${escapeAttr(tab.id)}')">Limpar</button>
            <button type="button" class="btn btn-sm" onclick="unloadModel('${escapeAttr(tab.model)}')" title="Descarregar modelo da VRAM">Descarregar</button>
            <button type="button" class="btn btn-sm btn-soft-blue" onclick="selectBrowserTab('studio')">Workspace</button>
          </div>
        </div>
        ${paramsDrawerHtml}
        <div class="chat-messages" id="chatMessagesList">${msgsHtml}</div>
        <div class="chat-composer">
          <textarea
            id="chatInputBox"
            placeholder="Digite sua mensagem para ${escapeAttr(tab.model)}... (Enter envia, Shift+Enter quebra linha)"
            oninput="updateChatDraft('${escapeAttr(tab.id)}', this.value)"
            onkeydown="if(event.key==='Enter' && !event.shiftKey){ event.preventDefault(); sendChatMessage('${escapeAttr(tab.id)}'); }"
          >${escapeHtml(tab.draft || "")}</textarea>
          ${tab.status === "sending"
            ? `<button type="button" class="btn btn-soft-red" onclick="stopChatStream('${escapeAttr(tab.id)}')">${IC.stop}<span>Parar</span></button>`
            : `<button type="button" class="btn btn-primary" ${tab.status === "loading" ? "disabled" : ""} onclick="sendChatMessage('${escapeAttr(tab.id)}')">${IC.send}<span>Enviar</span></button>`
          }
        </div>
      </div>
    `;

    const listEl = document.getElementById("chatMessagesList");
    if (listEl) listEl.scrollTop = listEl.scrollHeight;
  }

  function updateStreamingBubbleOnly(tab, msgIndex) {
    if (activeBrowserTab !== tab.id) return;
    const bubble = document.getElementById(`chatMsg-${tab.id}-${msgIndex}`);
    const listEl = document.getElementById("chatMessagesList");
    if (!bubble) {
      renderActiveChatWorkspace(tab);
      return;
    }
    const msg = tab.messages[msgIndex] || {};
    const thinkHtml = msg.thinking
      ? `<details class="think-box" open><summary>Raciocínio</summary><div class="think-content">${escapeHtml(msg.thinking)}</div></details>`
      : "";
    bubble.innerHTML = `${thinkHtml}<div style="white-space:pre-wrap;">${escapeHtml(msg.content || "")}${tab.status === "sending" ? "▌" : ""}</div>`;
    if (listEl) listEl.scrollTop = listEl.scrollHeight;
  }

  function stopChatStream(tabId) {
    const tab = chatTabs.find(t => t.id === tabId);
    if (tab && tab.abortController) tab.abortController.abort();
  }

  function updateChatDraft(tabId, val) {
    const tab = chatTabs.find(t => t.id === tabId);
    if (tab) tab.draft = val;
  }

  function clearChatTab(tabId) {
    const tab = chatTabs.find(t => t.id === tabId);
    if (!tab) return;
    if (tab.abortController) tab.abortController.abort();
    tab.messages = [];
    if (activeBrowserTab === tabId) renderActiveChatWorkspace(tab);
  }

  async function sendChatMessage(tabId) {
    const tab = chatTabs.find(t => t.id === tabId);
    if (!tab || tab.status === "sending" || tab.status === "loading") return;

    const inputEl = document.getElementById("chatInputBox");
    const promptText = ((inputEl ? inputEl.value : tab.draft) || "").trim();
    if (!promptText) return;

    tab.draft = "";
    const pendingImg = tab.pendingImageB64 || "";
    tab.pendingImageB64 = "";
    tab.pendingImageName = "";

    const userMsgObj = { role: "user", content: promptText, hasImage: Boolean(pendingImg) };
    if (pendingImg) userMsgObj.images = [pendingImg];
    tab.messages.push(userMsgObj);

    const o = tab.opts;
    const historyForApi = [];
    if (o.systemPrompt && o.systemPrompt.trim()) {
      historyForApi.push({ role: "system", content: o.systemPrompt.trim() });
    }
    tab.messages
      .filter(m => m.role === "user" || m.role === "assistant")
      .forEach(m => {
        const item = { role: m.role, content: m.content };
        if (m.images && m.images.length) item.images = m.images;
        historyForApi.push(item);
      });

    const apiOptions = {
      num_ctx: Number(o.num_ctx || 6144),
      temperature: Number(o.temperature ?? 0.7),
      top_p: Number(o.top_p ?? 0.9),
      top_k: Number(o.top_k ?? 40),
      repeat_penalty: Number(o.repeat_penalty ?? 1.1),
      num_predict: Number(o.num_predict ?? -1)
    };
    if (o.num_gpu !== "" && o.num_gpu !== null && o.num_gpu !== undefined) apiOptions.num_gpu = Number(o.num_gpu);
    if (o.seed !== "" && o.seed !== null && o.seed !== undefined) apiOptions.seed = Number(o.seed);

    const assistantMsgIndex = tab.messages.push({ role: "assistant", content: "", thinking: "" }) - 1;
    tab.status = "sending";
    const controller = new AbortController();
    tab.abortController = controller;

    if (activeBrowserTab === tabId) renderActiveChatWorkspace(tab);

    try {
      const res = await fetch("/api/chat-stream", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "X-Studio-Token": STUDIO_TOKEN
        },
        signal: controller.signal,
        body: JSON.stringify({
          model: tab.model,
          messages: historyForApi,
          options: apiOptions,
          keep_alive: o.keep_alive || "30m",
          format: o.formatJson ? "json" : "",
          think: Boolean(o.think)
        })
      });

      if (!res.ok || !res.body) {
        let errMsg = `HTTP ${res.status}`;
        try {
          const errJson = await res.json();
          if (errJson && errJson.error) errMsg = errJson.error;
        } catch (_) {}
        throw new Error(errMsg);
      }

      const reader = res.body.getReader();
      const decoder = new TextDecoder("utf-8");
      let buffer = "";

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split("\n");
        buffer = lines.pop() || "";

        for (const rawLine of lines) {
          const line = rawLine.trim();
          if (!line) continue;
          let evt = null;
          try { evt = JSON.parse(line); } catch (_) { continue; }
          if (evt.error) throw new Error(evt.error);
          if (evt.thinking) {
            tab.messages[assistantMsgIndex].thinking += evt.thinking;
          }
          if (evt.token) {
            tab.messages[assistantMsgIndex].content += evt.token;
          }
          if (evt.thinking || evt.token) {
            updateStreamingBubbleOnly(tab, assistantMsgIndex);
          }
          if (evt.done && evt.metrics) {
            tab.messages[assistantMsgIndex].metrics = evt.metrics;
          }
        }
      }

      if (!tab.messages[assistantMsgIndex].content && !tab.messages[assistantMsgIndex].thinking) {
        tab.messages[assistantMsgIndex].content = "(Sem resposta)";
      }
      tab.status = "ready";
      tab.abortController = null;
      await loadAll();
    } catch (e) {
      tab.abortController = null;
      tab.status = "ready";
      if (e && e.name === "AbortError") {
        if (!tab.messages[assistantMsgIndex].content) {
          tab.messages[assistantMsgIndex].content = "(Geração interrompida)";
        }
      } else {
        if (!tab.messages[assistantMsgIndex].content) tab.messages.splice(assistantMsgIndex, 1);
        tab.messages.push({ role: "system-note", content: `Erro: ${e.message}` });
        showToast(e.message);
      }
    }

    if (activeBrowserTab === tabId) {
      renderActiveChatWorkspace(tab);
      renderBrowserTabs();
      const nextInput = document.getElementById("chatInputBox");
      if (nextInput) nextInput.focus();
    }
  }

  /* Arena / Comparação Multi-Modelo */
  function openCompareArenaModal() {
    const nonEmbed = modelsData.filter(m => !String(m.name || "").toLowerCase().includes("embed"));
    if (nonEmbed.length < 2) {
      return showToast("Instale ao menos 2 modelos para comparar.");
    }
    const checkboxes = nonEmbed.map((m, i) => `
      <label class="file-tree-item" style="padding:5px 8px;">
        <span style="display:flex;align-items:center;gap:7px;">
          <input type="checkbox" class="chk-box arena-model-chk" value="${escapeAttr(m.name)}" ${i < 2 ? "checked" : ""} />
          <span>${escapeHtml(m.name)}</span>
        </span>
        <span class="chip">${formatBytes(m.size)}</span>
      </label>
    `).join("");

    openModal(`
      ${sheetHeader("Comparar Modelos (Arena)", IC.play, "Executa o mesmo prompt sequencialmente para comparar qualidade e tok/s.")}
      <div class="field">
        <label>Modelos</label>
        <div class="file-tree-list" style="max-height:150px;">${checkboxes}</div>
      </div>
      <div class="field">
        <label>Prompt</label>
        <textarea id="arenaPromptInput" rows="3" placeholder="Ex: Explique a diferença entre threads e async em Python com um exemplo curto."></textarea>
      </div>
      <div id="arenaResultsBox" class="arena-grid hidden"></div>
      <div class="sheet-foot">
        <button type="button" class="btn" onclick="closeModal()">Fechar</button>
        <button type="button" class="btn btn-primary" id="btnArenaRun" onclick="runArenaComparison()">Executar Comparação</button>
      </div>
    `);
  }

  async function runArenaComparison() {
    const selected = [...document.querySelectorAll(".arena-model-chk:checked")].map(el => el.value);
    const prompt = (document.getElementById("arenaPromptInput").value || "").trim();
    if (selected.length < 2) return showToast("Selecione ao menos 2 modelos.");
    if (!prompt) return showToast("Digite um prompt.");

    const btn = document.getElementById("btnArenaRun");
    const box = document.getElementById("arenaResultsBox");
    btn.disabled = true;
    btn.textContent = "Executando...";
    box.classList.remove("hidden");
    box.innerHTML = selected.map((m, idx) => `
      <div class="arena-card" id="arenaCard-${idx}">
        <div style="display:flex;justify-content:space-between;align-items:center;">
          <strong>${escapeHtml(m)}</strong>
          <span class="chip" id="arenaStat-${idx}">Na fila...</span>
        </div>
        <div id="arenaBody-${idx}" style="font-size:12.5px;white-space:pre-wrap;max-height:220px;overflow-y:auto;"></div>
      </div>
    `).join("");

    for (let i = 0; i < selected.length; i++) {
      const m = selected[i];
      const statEl = document.getElementById(`arenaStat-${i}`);
      const bodyEl = document.getElementById(`arenaBody-${i}`);
      statEl.textContent = "Gerando...";
      statEl.className = "chip run";
      try {
        const res = await api("/api/chat", "POST", {
          model: m,
          messages: [{ role: "user", content: prompt }],
          keep_alive: "2m"
        });
        bodyEl.innerHTML = renderSafeMarkdown(res.reply || "");
        const met = res.metrics ? `${res.metrics.tps} tok/s · ${res.metrics.durationSec}s` : "OK";
        statEl.textContent = met;
        statEl.className = "chip gpu";
      } catch (e) {
        bodyEl.textContent = `Erro: ${e.message}`;
        statEl.textContent = "Erro";
        statEl.className = "chip heavy";
      }
    }
    btn.disabled = false;
    btn.textContent = "Executar Comparação";
    await loadAll();
  }

  /* Sincronização visual de filtros */
  function syncTierButtons(containerSelector, activeTier) {
    document.querySelectorAll(`${containerSelector} .tier-btn`).forEach(btn => {
      btn.classList.toggle("active", btn.dataset.tier === activeTier);
    });
  }

  function syncCatButtons(containerSelector, selectedSet) {
    const isAll = selectedSet.size === 0;
    document.querySelectorAll(`${containerSelector} .tier-btn`).forEach(btn => {
      const c = btn.dataset.cat;
      btn.classList.toggle("active", c === "all" ? isAll : (!isAll && selectedSet.has(c)));
    });
  }

  function setTierFilter(tier) { tierFilter = tier || "all"; syncTierButtons("#tierFilterPills", tierFilter); renderCatalog(); }
  function toggleCategoryFilter(cat) {
    if (cat === "all") selectedCategories.clear();
    else {
      if (selectedCategories.has(cat)) selectedCategories.delete(cat);
      else selectedCategories.add(cat);
      if (selectedCategories.size === ALL_CATEGORIES.length) selectedCategories.clear();
    }
    syncCatButtons("#categoryFilterPills", selectedCategories);
    renderCatalog();
  }

  function setLocalTierFilter(tier) { localTierFilter = tier || "all"; syncTierButtons("#localTierFilterPills", localTierFilter); renderModels(); }
  function toggleLocalCategoryFilter(cat) {
    if (cat === "all") selectedLocalCategories.clear();
    else {
      if (selectedLocalCategories.has(cat)) selectedLocalCategories.delete(cat);
      else selectedLocalCategories.add(cat);
      if (selectedLocalCategories.size === ALL_CATEGORIES.length) selectedLocalCategories.clear();
    }
    syncCatButtons("#localCategoryFilterPills", selectedLocalCategories);
    renderModels();
  }
  function clearLocalFilters() {
    localTierFilter = "all"; selectedLocalCategories.clear();
    if (document.getElementById("localSearch")) document.getElementById("localSearch").value = "";
    if (document.getElementById("localSortSelect")) document.getElementById("localSortSelect").value = "name";
    syncTierButtons("#localTierFilterPills", "all"); syncCatButtons("#localCategoryFilterPills", selectedLocalCategories);
    renderModels();
  }

  function setFavTierFilter(tier) { favTierFilter = tier || "all"; syncTierButtons("#favTierFilterPills", favTierFilter); renderFavorites(); }
  function toggleFavCategoryFilter(cat) {
    if (cat === "all") selectedFavCategories.clear();
    else {
      if (selectedFavCategories.has(cat)) selectedFavCategories.delete(cat);
      else selectedFavCategories.add(cat);
      if (selectedFavCategories.size === ALL_CATEGORIES.length) selectedFavCategories.clear();
    }
    syncCatButtons("#favCategoryFilterPills", selectedFavCategories);
    renderFavorites();
  }
  function clearFavFilters() {
    favTierFilter = "all"; selectedFavCategories.clear();
    if (document.getElementById("favSearch")) document.getElementById("favSearch").value = "";
    if (document.getElementById("favSortSelect")) document.getElementById("favSortSelect").value = "name";
    syncTierButtons("#favTierFilterPills", "all"); syncCatButtons("#favCategoryFilterPills", selectedFavCategories);
    renderFavorites();
  }

  async function toggleFavorite(name) {
    try {
      const res = await api("/api/favorites/toggle", "POST", { name });
      favoriteNames = new Set((res.favorites || []).map(f => String(f).toLowerCase()));
      showToast(res.is_favorite ? `Favoritado: ${name}` : `Removido dos favoritos: ${name}`);
      renderFavorites();
      renderModels();
    } catch (e) { showToast(e.message); }
  }

  function inferModelCategory(name, details = {}, backendCategory = "") {
    if (backendCategory) return backendCategory;
    const families = Array.isArray(details.families) ? details.families : [];
    const low = `${name} ${details.family || ""} ${families.join(" ")}`.toLowerCase();
    if (low.includes("embedding") || low.includes("embed") || low.includes("bge")) return "Embedding (Sem Chat)";
    if (["coder", "code", "devstral", "copilot", "starcoder", "codellama"].some(k => low.includes(k))) return "Texto + Código";
    if (["vision", "ocr", "llava", "moondream", "gemma3", "gemma4", "qwen3.5", "clip", "mllama", "pixtral", "minicpm-v", "qwen2.5vl"].some(k => low.includes(k))) return "Texto + Visão";
    if (["thinking", "deepseek-r1", "reasoning", "qwq", "marco-o1"].some(k => low.includes(k))) return "Texto + Raciocínio";
    return "Texto / Geral";
  }

  function getCategoryChip(category) {
    const cat = category || "Texto / Geral";
    let cls = "cat-general";
    if (cat === "Texto + Código") cls = "cat-code";
    else if (cat === "Texto + Visão") cls = "cat-vision";
    else if (cat === "Texto + Raciocínio") cls = "cat-reason";
    else if (cat === "Embedding (Sem Chat)") cls = "cat-embed";
    return `<span class="chip ${cls}">${escapeHtml(cat)}</span>`;
  }

  function showToast(msg) {
    const t = document.getElementById("toast");
    t.textContent = msg;
    t.classList.add("show");
    clearTimeout(window._toastTimer);
    window._toastTimer = setTimeout(() => t.classList.remove("show"), 2800);
  }

  function formatBytes(bytes) {
    if (!bytes && bytes !== 0) return "";
    const gb = bytes / (1024 ** 3);
    if (gb >= 1) return `${gb.toFixed(2)} GB`;
    return `${Math.round(bytes / (1024 ** 2))} MB`;
  }

  function openModal(html) {
    document.getElementById("modalContent").innerHTML = html;
    document.getElementById("modalOverlay").classList.add("open");
  }

  function closeModal() {
    document.getElementById("modalOverlay").classList.remove("open");
  }

  function switchTab(tab) {
    currentTab = tab;
    ["favorites", "installed", "catalog", "agent", "offline"].forEach(t => {
      const btnId = t === "favorites" ? "tabFavoritesBtn" : t === "installed" ? "tabInstalledBtn" : t === "catalog" ? "tabCatalogBtn" : t === "agent" ? "tabAgentBtn" : "tabOfflineBtn";
      const viewId = t === "favorites" ? "viewFavorites" : t === "installed" ? "viewInstalled" : t === "catalog" ? "viewCatalog" : t === "agent" ? "viewAgent" : "viewOffline";
      document.getElementById(btnId).classList.toggle("active", tab === t);
      document.getElementById(viewId).classList.toggle("hidden", tab !== t);
    });
    if (tab === "favorites") renderFavorites();
    else if (tab === "catalog") { renderDownloadsQueue(); renderCatalog(); }
    else if (tab === "agent") populateAgentModels();
    else if (tab === "offline") loadOfflineAudit();
    else renderModels();
  }

  async function api(path, method = "GET", body = null) {
    const headers = { "Content-Type": "application/json" };
    if (method !== "GET") {
      headers["X-Studio-Token"] = STUDIO_TOKEN;
    }
    const opts = { method, headers };
    if (body !== null) opts.body = JSON.stringify(body);
    const res = await fetch(path, opts);
    const data = await res.json();
    if (!res.ok || data.error) throw new Error(data.error || `HTTP ${res.status}`);
    return data;
  }

  async function unloadModel(modelName) {
    try {
      await api("/api/unload", "POST", { model: modelName });
      showToast(`Descarregado da VRAM: ${modelName}`);
      await loadAll();
    } catch (e) { showToast(e.message); }
  }

  async function unloadAllModels() {
    const names = Object.keys(runningMap);
    for (const name of names) {
      try { await api("/api/unload", "POST", { model: name }); } catch (_) {}
    }
    showToast("Memória VRAM liberada.");
    await loadAll();
  }

  function renderActiveVramBar() {
    const strip = document.getElementById("activeVramStrip");
    const itemsEl = document.getElementById("activeVramItems");
    const entries = Object.entries(runningMap);
    if (!entries.length) {
      strip.classList.add("hidden");
      itemsEl.innerHTML = "";
      return;
    }
    strip.classList.remove("hidden");
    itemsEl.innerHTML = `<span style="font-size:11.5px;font-weight:600;color:var(--muted);">Em memória:</span>` +
      entries.map(([name, info]) => `
        <span class="active-vram-pill">
          <span>${escapeHtml(name)} (${info.pctGpu}% GPU · ${info.vramStr})</span>
          <button type="button" class="tab-close-btn" title="Descarregar da VRAM" onclick="unloadModel('${escapeAttr(name)}')">×</button>
        </span>
      `).join("");
  }

  async function loadAll() {
    const badge = document.getElementById("statusBadge");
    const statusText = document.getElementById("statusText");
    try {
      const [tagsRes, psRes, infoRes, catRes] = await Promise.all([
        api("/api/tags"),
        api("/api/ps").catch(() => ({ models: [] })),
        api("/api/info").catch(() => ({})),
        api("/api/catalog").catch(() => ({ catalog: [], jobs: {} }))
      ]);
      modelsData = tagsRes.models || [];
      catalogData = catRes.catalog || [];
      pullJobs = catRes.jobs || {};

      if (Array.isArray(infoRes.favorites)) {
        favoriteNames = new Set(infoRes.favorites.map(f => String(f).toLowerCase()));
      }

      if (infoRes.hardware) {
        hwSpecs = infoRes.hardware;
        document.getElementById("hwGpuName").textContent = hwSpecs.gpu_name;
        document.getElementById("hwGpuBadge").textContent = hwSpecs.has_gpu ? "GPU" : "CPU";
        document.getElementById("hwOsLabel").textContent = hwSpecs.os || "Sistema";

        const vramPct = hwSpecs.vram_total_gb > 0 ? Math.min(100, Math.round((hwSpecs.vram_free_gb / hwSpecs.vram_total_gb) * 100)) : 0;
        document.getElementById("hwVramText").textContent = hwSpecs.has_gpu ? `${hwSpecs.vram_free_gb.toFixed(1)} / ${hwSpecs.vram_total_gb.toFixed(1)} GB` : "—";
        document.getElementById("hwVramPct").textContent = hwSpecs.has_gpu ? `${vramPct}%` : "";
        document.getElementById("vramBar").style.width = `${vramPct}%`;
        document.getElementById("hwSafeVram").textContent = `${Number(hwSpecs.safe_vram_model_gb || 0).toFixed(1)} GB`;

        const ramPct = hwSpecs.ram_total_gb > 0 ? Math.min(100, Math.round((hwSpecs.ram_free_gb / hwSpecs.ram_total_gb) * 100)) : 0;
        document.getElementById("hwRamText").textContent = `${hwSpecs.ram_free_gb.toFixed(1)} / ${hwSpecs.ram_total_gb.toFixed(1)} GB`;
        document.getElementById("hwRamPct").textContent = `${ramPct}%`;
        document.getElementById("ramBar").style.width = `${ramPct}%`;

        document.getElementById("hwCpuText").textContent = `${hwSpecs.cpu_cores || 1}c · ${hwSpecs.cpu_name || "CPU"}`;
        document.getElementById("hwSafeHybrid").textContent = `${Number(hwSpecs.safe_total_hybrid_gb || 0).toFixed(1)} GB`;
      }

      if (infoRes.models_dir) document.getElementById("modelsDirText").textContent = normalizePathDisplay(infoRes.models_dir);
      if (infoRes.default_export_dir) defaultExportDir = normalizePathDisplay(infoRes.default_export_dir);

      runningMap = {};
      for (const m of (psRes.models || [])) {
        const sizeVram = m.size_vram || 0;
        const sizeTotal = m.size || 1;
        runningMap[m.name] = {
          pctGpu: Math.round((sizeVram / sizeTotal) * 100),
          vramStr: formatBytes(sizeVram)
        };
      }

      badge.classList.remove("off");
      statusText.textContent = "Online";
      renderActiveVramBar();
      renderBrowserTabs();
      renderFavorites();
      renderModels();
      renderDownloadsQueue();
      renderCatalog();
      ensurePullPolling();
    } catch (err) {
      badge.classList.add("off");
      statusText.textContent = "Offline";
      document.getElementById("modelsList").innerHTML = `
        <div class="empty">
          <span>${escapeHtml(err.message)}</span>
          <button type="button" class="btn btn-sm btn-soft-amber" onclick="restartOllama()">Reiniciar Ollama</button>
        </div>
      `;
    }
  }

  function classifyModelForHardware(sizeGb) {
    if (sizeGb <= 2.2) return "lite";
    if (hwSpecs.has_gpu && sizeGb <= hwSpecs.safe_vram_model_gb) return "gpu100";
    if (sizeGb <= hwSpecs.safe_total_hybrid_gb) return "hibrido";
    return "acima";
  }

  function buildLocalModelRowHtml(m, options = {}) {
    const { isSel = false, showLocalTag = false, scope = "installed" } = options;
    const name = m.name;
    const isFav = favoriteNames.has(String(name).toLowerCase());
    const run = runningMap[name];
    const lower = name.toLowerCase();
    const details = m.details || {};
    const paramSize = details.parameter_size || "";
    const quant = details.quantization_level || "";
    const category = inferModelCategory(name, details, m.category || "");
    const sizeBytes = Number(m.size || 0);
    const sizeGb = sizeBytes / (1024 ** 3);
    const tier = classifyModelForHardware(sizeGb);

    let modeChip = "";
    if (lower.includes("-gpu") || lower.includes("-vram")) modeChip = `<span class="chip gpu">GPU</span>`;
    else if (lower.includes("-cpu") || lower.includes("-ram")) modeChip = `<span class="chip cpu">CPU</span>`;

    let tierChip = `<span class="chip gpu">GPU</span>`;
    if (tier === "lite") tierChip = `<span class="chip lite">Leve</span>`;
    else if (tier === "hibrido") tierChip = `<span class="chip cpu">Híbrido</span>`;
    else if (tier === "acima") tierChip = `<span class="chip heavy">Acima</span>`;

    const runChip = run ? `<span class="chip run">Ativo · ${run.pctGpu}% GPU</span>` : "";
    const localBadgeChip = showLocalTag ? `<span class="chip fav-local">Local</span>` : "";
    const metaExtra = [paramSize, quant].filter(Boolean).join(" · ");
    const toggleFn = scope === "favorites"
      ? `toggleSelectFav('${escapeAttr(name)}', this.checked)`
      : `toggleSelectInstalled('${escapeAttr(name)}', this.checked)`;

    return `
      <div class="row ${isSel ? "selected" : ""}">
        <div class="row-left">
          <div class="row-title">
            <label class="select-label">
              <input type="checkbox" class="chk-box" ${isSel ? "checked" : ""} onchange="${toggleFn}" />
              <span class="model-name-text" title="${escapeAttr(name)}">${escapeHtml(name)}</span>
            </label>
          </div>
          <div class="chips">
            ${localBadgeChip}
            ${getCategoryChip(category)}
            <span class="chip">${formatBytes(sizeBytes)}</span>
            ${tierChip}
            ${metaExtra ? `<span class="chip">${escapeHtml(metaExtra)}</span>` : ""}
            ${modeChip}
            ${runChip}
          </div>
        </div>
        <div class="row-actions">
          <button type="button" class="icon-btn fav-star-btn ${isFav ? "is-fav" : ""}" onclick="toggleFavorite('${escapeAttr(name)}')" title="Favorito">
            ${isFav ? IC.starFilled : IC.starOutline}
          </button>
          ${run ? `<button type="button" class="btn btn-sm btn-soft-red" onclick="unloadModel('${escapeAttr(name)}')" title="Descarregar da VRAM">Descarregar</button>` : ""}
          <button type="button" class="btn btn-sm btn-primary" onclick="runModelInChatTab('${escapeAttr(name)}')" title="Executar em nova aba">
            ${IC.play}<span>Executar</span>
          </button>
          <button type="button" class="btn btn-sm" onclick="openTuneModal('${escapeAttr(name)}', ${sizeBytes})" title="Ajustar perfil">
            ${IC.sliders}<span>Ajustar</span>
          </button>
          <button type="button" class="icon-btn" onclick="openCopyModal('${escapeAttr(name)}')" title="Copiar">${IC.copy}</button>
          <button type="button" class="icon-btn" onclick="openRenameModal('${escapeAttr(name)}')" title="Renomear">${IC.edit}</button>
          <button type="button" class="icon-btn" onclick="openExportModal('${escapeAttr(name)}')" title="Exportar">${IC.export}</button>
          <button type="button" class="icon-btn btn-soft-red" onclick="openDeleteModal('${escapeAttr(name)}')" title="Excluir">${IC.trash}</button>
        </div>
      </div>
    `;
  }

  function filterAndSortLocalList(list, searchId, sortId, catSet, tierVal) {
    const q = (document.getElementById(searchId)?.value || "").trim().toLowerCase();
    const sortMode = document.getElementById(sortId)?.value || "name";
    const filtered = list.filter(m => {
      const name = m.name || "";
      const sizeGb = Number(m.size || 0) / (1024 ** 3);
      const tier = classifyModelForHardware(sizeGb);
      const details = m.details || {};
      const category = inferModelCategory(name, details, m.category || "");
      if (catSet.size > 0 && !catSet.has(category)) return false;
      if (tierVal !== "all" && tier !== tierVal) return false;
      if (q) {
        const hay = `${name} ${category} ${details.family || ""} ${(details.families || []).join(" ")} ${details.parameter_size || ""} ${details.quantization_level || ""} ${sizeGb.toFixed(2)} ${tier}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });
    filtered.sort((a, b) => {
      if (sortMode === "size_desc") return Number(b.size || 0) - Number(a.size || 0);
      if (sortMode === "size_asc") return Number(a.size || 0) - Number(b.size || 0);
      if (sortMode === "active") {
        const diff = (runningMap[b.name] ? 1 : 0) - (runningMap[a.name] ? 1 : 0);
        if (diff !== 0) return diff;
      }
      return String(a.name || "").localeCompare(String(b.name || ""));
    });
    return filtered;
  }

  function renderFavorites() {
    const list = document.getElementById("favoritesList");
    const countPill = document.getElementById("tabFavoritesCount");
    if (!list || !countPill) return;
    const favModels = modelsData.filter(m => favoriteNames.has(String(m.name || "").toLowerCase()));
    countPill.textContent = favModels.length;
    const valid = new Set(favModels.map(m => m.name));
    selectedFavorites = new Set([...selectedFavorites].filter(n => valid.has(n)));
    const filtered = filterAndSortLocalList(favModels, "favSearch", "favSortSelect", selectedFavCategories, favTierFilter);
    lastFilteredFavorites = filtered;
    updateFavBatchUI();
    if (!filtered.length) {
      list.innerHTML = `<div class="empty"><span>${favModels.length ? "Nenhum favorito corresponde ao filtro." : "Nenhum modelo nos favoritos."}</span></div>`;
      return;
    }
    list.innerHTML = filtered.map(m => buildLocalModelRowHtml(m, { isSel: selectedFavorites.has(m.name), showLocalTag: true, scope: "favorites" })).join("");
  }

  function renderModels() {
    const list = document.getElementById("modelsList");
    document.getElementById("tabInstalledCount").textContent = modelsData.length;
    const valid = new Set(modelsData.map(m => m.name));
    selectedInstalled = new Set([...selectedInstalled].filter(n => valid.has(n)));
    const filtered = filterAndSortLocalList(modelsData, "localSearch", "localSortSelect", selectedLocalCategories, localTierFilter);
    lastFilteredInstalled = filtered;
    updateInstalledBatchUI();
    if (!filtered.length) {
      list.innerHTML = `<div class="empty"><span>${modelsData.length ? "Nenhum modelo local corresponde ao filtro." : "Nenhum modelo instalado."}</span></div>`;
      return;
    }
    list.innerHTML = filtered.map(m => buildLocalModelRowHtml(m, { isSel: selectedInstalled.has(m.name), showLocalTag: false, scope: "installed" })).join("");
  }

  function renderDownloadsQueue() {
    const panel = document.getElementById("downloadsQueuePanel");
    const listEl = document.getElementById("downloadsQueueList");
    const countEl = document.getElementById("downloadsQueueCount");
    if (!panel || !listEl || !countEl) return;
    const jobsList = Object.values(pullJobs || {}).filter(j => j && j.status && j.status !== "removed");
    countEl.textContent = jobsList.length;
    if (!jobsList.length) { panel.classList.add("hidden"); listEl.innerHTML = ""; return; }
    panel.classList.remove("hidden");
    listEl.innerHTML = jobsList.map(job => {
      const pct = Number(job.percent || 0);
      const st = job.status || "downloading";
      const sz = job.total > 0 ? `${formatBytes(job.completed)} / ${formatBytes(job.total)}` : `${pct}%`;
      let statusChip = `<span class="chip run">Baixando</span>`;
      if (st === "paused") statusChip = `<span class="chip cpu">Pausado</span>`;
      else if (st === "done") statusChip = `<span class="chip gpu">Concluído</span>`;
      else if (st === "error") statusChip = `<span class="chip heavy">Erro</span>`;
      const toggleBtn = st === "downloading"
        ? `<button type="button" class="btn btn-sm btn-soft-amber" onclick="pauseDownloadJob('${escapeAttr(job.model)}')">${IC.pause}<span>Parar</span></button>`
        : ((st === "paused" || st === "error") ? `<button type="button" class="btn btn-sm btn-soft-green" onclick="resumeDownloadJob('${escapeAttr(job.model)}')">${IC.play}<span>Continuar</span></button>` : "");
      return `
        <div class="download-item">
          <div class="download-item-left">
            <div class="download-item-top"><span class="download-model-name">${escapeHtml(job.model)}</span>${statusChip}</div>
            <div class="download-meta-line"><span>${escapeHtml(job.text || "")}</span><span>${sz} · ${pct}%</span></div>
            <div class="track"><div class="fill" style="width:${pct}%;"></div></div>
          </div>
          <div class="download-item-actions">${toggleBtn}<button type="button" class="btn btn-sm btn-soft-red" onclick="removeDownloadJob('${escapeAttr(job.model)}')">${IC.trash}<span>Remover</span></button></div>
        </div>
      `;
    }).join("");
  }

  function renderCatalog() {
    const list = document.getElementById("catalogList");
    const q = (document.getElementById("catalogSearch")?.value || "").trim().toLowerCase();
    const installedSet = new Set(modelsData.map(m => m.name.toLowerCase()));
    const filtered = catalogData.filter(item => {
      const sizeGb = Number(item.size_gb || 0);
      const tier = classifyModelForHardware(sizeGb);
      const itemCategory = inferModelCategory(item.name, {}, item.category || "");
      if (selectedCategories.size > 0 && !selectedCategories.has(itemCategory)) return false;
      if (tierFilter !== "all" && tier !== tierFilter) return false;
      if (q) {
        const hay = `${item.name} ${sizeGb} ${sizeGb}gb ${itemCategory} ${item.desc || ""} ${tier}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    }).sort((a, b) => Number(b.size_gb || 0) - Number(a.size_gb || 0));

    lastFilteredCatalog = filtered;
    document.getElementById("catalogCount").textContent = filtered.length;
    updateCatalogBatchUI();

    if (!filtered.length) {
      const btn = q ? `<span>Sem correspondência para "<strong>${escapeHtml(q)}</strong>".</span><button type="button" class="btn btn-sm btn-primary" onclick="pullModel('${escapeAttr(q)}')">Baixar ${escapeHtml(q)}</button>` : `<span>Sem modelos neste filtro.</span>`;
      list.innerHTML = `<div class="empty">${btn}</div>`;
      return;
    }

    list.innerHTML = filtered.map(item => {
      const name = item.name;
      const sizeGb = Number(item.size_gb || 0);
      const isInstalled = installedSet.has(name.toLowerCase());
      const isSel = selectedCatalog.has(name);
      const job = pullJobs[name.toLowerCase()] || pullJobs[name];
      const tier = classifyModelForHardware(sizeGb);
      const itemCategory = inferModelCategory(name, {}, item.category || "");
      let tierChip = `<span class="chip gpu">GPU</span>`;
      if (tier === "lite") tierChip = `<span class="chip lite">Leve</span>`;
      else if (tier === "hibrido") tierChip = `<span class="chip cpu">Híbrido</span>`;
      else if (tier === "acima") tierChip = `<span class="chip heavy">Acima</span>`;

      let rightCtrl = "";
      if (job && (job.status === "downloading" || job.status === "paused")) {
        rightCtrl = `<span class="chip ${job.status === "paused" ? "cpu" : "run"}">${escapeHtml(job.text || "")} · ${Number(job.percent || 0)}%</span>` +
          (job.status === "downloading"
            ? `<button type="button" class="btn btn-sm btn-soft-amber" onclick="pauseDownloadJob('${escapeAttr(name)}')">${IC.pause}<span>Parar</span></button>`
            : `<button type="button" class="btn btn-sm btn-soft-green" onclick="resumeDownloadJob('${escapeAttr(name)}')">${IC.play}<span>Continuar</span></button>`);
      } else if (isInstalled) {
        rightCtrl = `<button type="button" class="btn btn-sm btn-soft-green" disabled>Instalado</button>`;
      } else {
        rightCtrl = `<button type="button" class="btn btn-sm btn-primary" onclick="pullModel('${escapeAttr(name)}')">${IC.download}<span>Baixar · ${sizeGb} GB</span></button>`;
      }

      return `
        <div class="row ${isSel ? "selected" : ""}">
          <div class="row-left">
            <div class="row-title">
              <label class="select-label">
                <input type="checkbox" class="chk-box" ${isSel ? "checked" : ""} onchange="toggleSelectCatalog('${escapeAttr(name)}', this.checked)" />
                <span class="model-name-text" title="${escapeAttr(name)}">${escapeHtml(name)}</span>
              </label>
            </div>
            ${item.desc ? `<div class="row-desc" title="${escapeAttr(item.desc)}">${escapeHtml(item.desc)}</div>` : ""}
            <div class="chips">${getCategoryChip(itemCategory)}<span class="chip">~${sizeGb} GB</span>${tierChip}</div>
          </div>
          <div class="row-actions">${rightCtrl}</div>
        </div>
      `;
    }).join("");
  }

  async function pullModel(name) {
    try {
      const res = await api("/api/pull", "POST", { name, mode: pullMode });
      pullJobs[res.job.model.toLowerCase()] = res.job;
      showToast(`Baixando ${res.job.model}`);
      renderDownloadsQueue(); renderCatalog(); ensurePullPolling();
    } catch (e) { showToast(e.message); }
  }
  async function pauseDownloadJob(modelName) {
    try {
      const res = await api("/api/pull-control", "POST", { action: "pause", model: modelName });
      if (res.job) pullJobs[res.job.model.toLowerCase()] = res.job;
      renderDownloadsQueue(); renderCatalog();
    } catch (e) { showToast(e.message); }
  }
  async function resumeDownloadJob(modelName) {
    try {
      const res = await api("/api/pull-control", "POST", { action: "resume", model: modelName });
      if (res.job) pullJobs[res.job.model.toLowerCase()] = res.job;
      renderDownloadsQueue(); renderCatalog(); ensurePullPolling();
    } catch (e) { showToast(e.message); }
  }
  async function removeDownloadJob(modelName) {
    try {
      await api("/api/pull-control", "POST", { action: "remove", model: modelName });
      delete pullJobs[String(modelName || "").toLowerCase()];
      renderDownloadsQueue(); renderCatalog(); ensurePullPolling();
    } catch (e) { showToast(e.message); }
  }
  async function clearFinishedDownloads() {
    for (const j of Object.values(pullJobs || {}).filter(x => x.status === "done" || x.status === "error")) {
      try { await api("/api/pull-control", "POST", { action: "remove", model: j.model }); } catch (_) {}
      delete pullJobs[String(j.model || "").toLowerCase()];
    }
    renderDownloadsQueue(); renderCatalog();
  }
  async function pullCustomInput() {
    const val = (document.getElementById("catalogSearch").value || "").trim();
    if (!val) return showToast("Informe o modelo.");
    pullModel(val);
  }
  async function syncLibraryCatalog() {
    showToast("Sincronizando...");
    try {
      const res = await api("/api/catalog?refresh=1");
      catalogData = res.catalog || catalogData;
      pullJobs = res.jobs || pullJobs;
      renderDownloadsQueue(); renderCatalog();
      showToast(`${catalogData.length} modelos`);
    } catch (e) { showToast(e.message); }
  }

  function toggleSelectFav(name, checked) { if (checked) selectedFavorites.add(name); else selectedFavorites.delete(name); renderFavorites(); }
  function toggleSelectAllFav(checked) { lastFilteredFavorites.forEach(m => checked ? selectedFavorites.add(m.name) : selectedFavorites.delete(m.name)); renderFavorites(); }
  function clearFavSelection() { selectedFavorites.clear(); renderFavorites(); }
  function updateFavBatchUI() {
    const cnt = selectedFavorites.size;
    document.getElementById("selFavCount").textContent = cnt;
    document.getElementById("lblFavBatchExport").textContent = cnt;
    document.getElementById("lblFavBatchDelete").textContent = cnt;
    document.getElementById("btnClearFavSel").style.display = cnt > 0 ? "inline-flex" : "none";
    document.getElementById("btnFavBatchExport").disabled = cnt === 0;
    document.getElementById("btnFavBatchDelete").disabled = cnt === 0;
    const chkAll = document.getElementById("chkAllFav");
    const vis = lastFilteredFavorites.filter(m => selectedFavorites.has(m.name)).length;
    chkAll.checked = lastFilteredFavorites.length > 0 && vis === lastFilteredFavorites.length;
    chkAll.indeterminate = vis > 0 && vis < lastFilteredFavorites.length;
  }

  function toggleSelectInstalled(name, checked) { if (checked) selectedInstalled.add(name); else selectedInstalled.delete(name); renderModels(); }
  function toggleSelectAllInstalled(checked) { lastFilteredInstalled.forEach(m => checked ? selectedInstalled.add(m.name) : selectedInstalled.delete(m.name)); renderModels(); }
  function clearInstalledSelection() { selectedInstalled.clear(); renderModels(); }
  function updateInstalledBatchUI() {
    const cnt = selectedInstalled.size;
    document.getElementById("selInstalledCount").textContent = cnt;
    document.getElementById("lblBatchExport").textContent = cnt;
    document.getElementById("lblBatchDelete").textContent = cnt;
    document.getElementById("btnClearInstalledSel").style.display = cnt > 0 ? "inline-flex" : "none";
    document.getElementById("btnBatchExport").disabled = cnt === 0;
    document.getElementById("btnBatchDelete").disabled = cnt === 0;
    const chkAll = document.getElementById("chkAllInstalled");
    const vis = lastFilteredInstalled.filter(m => selectedInstalled.has(m.name)).length;
    chkAll.checked = lastFilteredInstalled.length > 0 && vis === lastFilteredInstalled.length;
    chkAll.indeterminate = vis > 0 && vis < lastFilteredInstalled.length;
  }

  function toggleSelectCatalog(name, checked) { if (checked) selectedCatalog.add(name); else selectedCatalog.delete(name); renderCatalog(); }
  function toggleSelectAllCatalog(checked) { lastFilteredCatalog.forEach(it => checked ? selectedCatalog.add(it.name) : selectedCatalog.delete(it.name)); renderCatalog(); }
  function clearCatalogSelection() { selectedCatalog.clear(); renderCatalog(); }
  function updateCatalogBatchUI() {
    const cnt = selectedCatalog.size;
    document.getElementById("selCatalogCount").textContent = cnt;
    document.getElementById("lblBatchPull").textContent = cnt;
    document.getElementById("btnClearCatalogSel").style.display = cnt > 0 ? "inline-flex" : "none";
    document.getElementById("btnBatchPull").disabled = cnt === 0;
    const chkAll = document.getElementById("chkAllCatalog");
    const vis = lastFilteredCatalog.filter(it => selectedCatalog.has(it.name)).length;
    chkAll.checked = lastFilteredCatalog.length > 0 && vis === lastFilteredCatalog.length;
    chkAll.indeterminate = vis > 0 && vis < lastFilteredCatalog.length;
  }

  async function pullSelectedCatalog() {
    const targets = [...selectedCatalog];
    if (!targets.length) return;
    selectedCatalog.clear(); renderCatalog();
    let started = 0;
    for (const name of targets) {
      try {
        const res = await api("/api/pull", "POST", { name, mode: pullMode });
        pullJobs[res.job.model.toLowerCase()] = res.job;
        started++;
      } catch (e) { showToast(`${name}: ${e.message}`); }
    }
    if (started > 0) { showToast(`${started} na fila`); renderDownloadsQueue(); renderCatalog(); ensurePullPolling(); }
  }

  function openBatchExportModal(scope = "installed") {
    const targets = scope === "favorites" ? [...selectedFavorites] : [...selectedInstalled];
    if (!targets.length) return;
    openModal(`
      ${sheetHeader(`Exportar (${targets.length})`, IC.export, escapeHtml(targets.join(", ")))}
      <div class="field"><label>Pasta (.ZIP)</label><input id="inpBatchExportDir" type="text" value="${escapeAttr(normalizePathDisplay(defaultExportDir))}" oninput="this.value = normalizePathDisplay(this.value)" /></div>
      <div class="sheet-foot"><button type="button" class="btn" onclick="closeModal()">Cancelar</button><button type="button" class="btn btn-primary" onclick="submitBatchExport('${scope}')">Exportar</button></div>
    `);
  }
  async function submitBatchExport(scope = "installed") {
    const targets = scope === "favorites" ? [...selectedFavorites] : [...selectedInstalled];
    const destDir = normalizePathDisplay(document.getElementById("inpBatchExportDir").value);
    if (!targets.length || !destDir) return;
    closeModal();
    let ok = 0;
    for (const name of targets) { try { await api("/api/export", "POST", { name, dest_dir: destDir }); ok++; } catch (e) { showToast(`${name}: ${e.message}`); } }
    showToast(`Exportados: ${ok}/${targets.length}`);
  }

  function openBatchDeleteModal(scope = "installed") {
    const targets = scope === "favorites" ? [...selectedFavorites] : [...selectedInstalled];
    if (!targets.length) return;
    openModal(`
      ${sheetHeader(`Excluir (${targets.length})`, IC.trash, escapeHtml(targets.join(", ")))}
      <div class="sheet-foot"><button type="button" class="btn" onclick="closeModal()">Cancelar</button><button type="button" class="btn btn-soft-red" onclick="submitBatchDelete('${scope}')">Excluir</button></div>
    `);
  }
  async function submitBatchDelete(scope = "installed") {
    const targets = scope === "favorites" ? [...selectedFavorites] : [...selectedInstalled];
    if (!targets.length) return;
    closeModal();
    let ok = 0;
    for (const name of targets) { try { await api("/api/delete", "POST", { name }); selectedInstalled.delete(name); selectedFavorites.delete(name); ok++; } catch (e) { showToast(`${name}: ${e.message}`); } }
    showToast(`Excluídos: ${ok}/${targets.length}`);
    await loadAll();
  }

  function ensurePullPolling() {
    const hasActive = Object.values(pullJobs).some(j => j.status === "downloading");
    if (hasActive && !pullPollTimer) pullPollTimer = setInterval(pollPullStatus, 1200);
    else if (!hasActive && pullPollTimer) { clearInterval(pullPollTimer); pullPollTimer = null; }
  }
  async function pollPullStatus() {
    try {
      const data = await api("/api/pull-status");
      const prevActive = Object.values(pullJobs).filter(j => j.status === "downloading").map(j => j.model);
      pullJobs = data.jobs || {};
      renderDownloadsQueue(); renderCatalog();
      const stillActive = Object.values(pullJobs).filter(j => j.status === "downloading").map(j => j.model);
      const finished = prevActive.filter(m => !stillActive.includes(m));
      if (finished.length > 0) { showToast(`Concluído: ${finished[0]}`); await loadAll(); }
      ensurePullPolling();
    } catch (_) {}
  }

  function sheetHeader(title, iconSvg, sub = "") {
    return `<div class="sheet-head"><div class="sheet-title">${iconSvg}<span>${title}</span></div><button type="button" class="icon-btn" onclick="closeModal()">${IC.close}</button></div>${sub ? `<div class="sheet-sub">${sub}</div>` : ""}`;
  }

  function openCopyModal(source) {
    openModal(`${sheetHeader("Copiar", IC.copy, escapeHtml(source))}<div class="field"><label>Novo nome</label><input id="inpCopyName" type="text" value="${escapeAttr(`${source}-copy`)}" /></div><div class="sheet-foot"><button type="button" class="btn" onclick="closeModal()">Cancelar</button><button type="button" class="btn btn-primary" onclick="submitCopy('${escapeAttr(source)}')">Salvar</button></div>`);
  }
  async function submitCopy(source) {
    const dest = document.getElementById("inpCopyName").value.trim();
    if (!dest) return;
    closeModal();
    try { const res = await api("/api/copy", "POST", { source, destination: dest }); showToast(`Copiado: ${res.name || dest}`); await loadAll(); } catch (e) { showToast(e.message); }
  }

  function openRenameModal(oldName) {
    openModal(`${sheetHeader("Renomear", IC.edit, escapeHtml(oldName))}<div class="field"><label>Novo nome</label><input id="inpRename" type="text" value="${escapeAttr(oldName)}" /></div><div class="sheet-foot"><button type="button" class="btn" onclick="closeModal()">Cancelar</button><button type="button" class="btn btn-primary" onclick="submitRename('${escapeAttr(oldName)}')">Salvar</button></div>`);
  }
  async function submitRename(oldName) {
    const newName = document.getElementById("inpRename").value.trim();
    if (!newName || newName === oldName) return;
    closeModal();
    try { const res = await api("/api/rename", "POST", { old_name: oldName, new_name: newName }); showToast(`Renomeado: ${res.new_name || newName}`); await loadAll(); } catch (e) { showToast(e.message); }
  }

  function estimateMemoryGB(modelBytes, numCtx) {
    const weightsGB = (modelBytes || 2.0 * (1024 ** 3)) / (1024 ** 3);
    const kTokens = Math.max(0.5, numCtx / 1024);
    return { totalGB: weightsGB + (kTokens / 8) * (0.55 + weightsGB * 0.14) + 0.45 };
  }

  function buildContextOptions(selectedK = 4) {
    return [0, 1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128].map(k => {
      const tokens = k === 0 ? 512 : k * 1024;
      return `<option value="${tokens}" data-k="${k}"${k === selectedK ? " selected" : ""}>${k === 0 ? "512" : `${k}K`}</option>`;
    }).join("");
  }

  function openTuneModal(source, sizeBytes) {
    window._tuneSource = source;
    window._tuneBytes = sizeBytes;
    window._tuneMode = hwSpecs.has_gpu ? "gpu" : "cpu";
    const [rawRepo, rawTag] = source.includes(":") ? source.split(":") : [source, "latest"];
    window._tuneBaseClean = rawRepo.replace(/-(gpu|cpu|vram|ram)(-\d+k)?$/i, "");
    window._tuneTag = rawTag || "latest";

    openModal(`
      ${sheetHeader("Ajustar Perfil do Modelo", IC.sliders, escapeHtml(source))}
      <div class="field">
        <label>Execução</label>
        <div class="seg">
          <button type="button" id="segGpu" class="${window._tuneMode === "gpu" ? "active" : ""}" onclick="setTuneMode('gpu')">GPU</button>
          <button type="button" id="segCpu" class="${window._tuneMode === "cpu" ? "active" : ""}" onclick="setTuneMode('cpu')">CPU</button>
        </div>
      </div>
      <div style="display:grid;grid-template-columns:1fr 1fr;gap:8px;">
        <div class="field"><label>Contexto</label><select id="selCtx" onchange="updateTuneUI()">${buildContextOptions(4)}</select></div>
        <div class="field"><label>Temperatura Padrão</label><input id="inpTuneTemp" type="number" step="0.05" min="0" max="2" value="0.7" /></div>
      </div>
      <div class="field"><label>System Prompt Embutido (opcional)</label><textarea id="inpTuneSys" rows="2" placeholder="Ex: Responda sempre de forma técnica e direta."></textarea></div>
      <div class="est-box" id="memEstimateBox"></div>
      <div class="field"><label>Nome do Perfil</label><input id="inpTuneName" type="text" value="${escapeAttr(window._tuneBaseClean)}-${window._tuneMode}:${escapeAttr(window._tuneTag)}" /></div>
      <div class="sheet-foot"><button type="button" class="btn" onclick="closeModal()">Cancelar</button><button type="button" class="btn btn-primary" onclick="submitTune()">Criar Perfil</button></div>
    `);
    updateTuneUI();
  }

  function setTuneMode(mode) {
    window._tuneMode = mode;
    document.getElementById("segGpu").classList.toggle("active", mode === "gpu");
    document.getElementById("segCpu").classList.toggle("active", mode === "cpu");
    updateTuneUI();
  }

  function updateTuneUI() {
    const mode = window._tuneMode || "gpu";
    const selEl = document.getElementById("selCtx");
    const ctx = parseInt(selEl.value, 10);
    const opt = selEl.options[selEl.selectedIndex];
    const kNum = opt && opt.dataset.k !== undefined ? parseInt(opt.dataset.k, 10) : Math.round(ctx / 1024);
    const kTag = kNum !== 4 ? `-${kNum}k` : "";
    document.getElementById("inpTuneName").value = `${window._tuneBaseClean}-${mode}${kTag}:${window._tuneTag}`;

    const est = estimateMemoryGB(window._tuneBytes, ctx);
    const userVram = hwSpecs.vram_total_gb || 0.1;
    const userRamFree = hwSpecs.ram_free_gb || 4.0;
    const isCpu = mode === "cpu" || !hwSpecs.has_gpu;
    const limit = isCpu ? userRamFree : userVram;
    const pct = Math.min(100, Math.round((est.totalGB / Math.max(0.1, limit)) * 100));
    let color = "var(--green)";
    let msg = `${isCpu ? "RAM livre" : "VRAM"}: ${est.totalGB.toFixed(2)} / ${limit.toFixed(1)} GB`;
    if (est.totalGB > limit) { color = "var(--red)"; msg = `Acima de ${isCpu ? "RAM livre" : "VRAM"} (${est.totalGB.toFixed(2)} / ${limit.toFixed(1)} GB)`; }
    else if (est.totalGB > limit * 0.85) { color = "var(--amber)"; msg = `Próximo do limite (${est.totalGB.toFixed(2)} / ${limit.toFixed(1)} GB)`; }

    document.getElementById("memEstimateBox").innerHTML = `<div class="est-row"><span>${kNum}K</span><span>~${est.totalGB.toFixed(2)} GB</span></div><div class="track"><div class="fill" style="width:${pct}%;background:${color};"></div></div><div class="est-msg" style="color:${color};">${msg}</div>`;
  }

  async function submitTune() {
    const newName = document.getElementById("inpTuneName").value.trim();
    const numCtx = parseInt(document.getElementById("selCtx").value, 10);
    const temp = parseFloat(document.getElementById("inpTuneTemp").value || "0.7");
    const sys = document.getElementById("inpTuneSys").value.trim();
    const numGpu = window._tuneMode === "gpu" ? 99 : 0;
    if (!newName) return;
    closeModal();
    try {
      const res = await api("/api/create-tuned", "POST", {
        from_model: window._tuneSource, name: newName, num_gpu: numGpu, num_ctx: numCtx, temperature: temp, system: sys
      });
      showToast(`Criado: ${res.name || newName}`);
      await loadAll();
    } catch (e) { showToast(e.message); }
  }

  function openExportModal(name) {
    openModal(`${sheetHeader("Exportar (.ZIP)", IC.export, escapeHtml(name))}<div class="field"><label>Pasta</label><input id="inpExportDir" type="text" value="${escapeAttr(normalizePathDisplay(defaultExportDir))}" oninput="this.value = normalizePathDisplay(this.value)" /></div><div class="sheet-foot"><button type="button" class="btn" onclick="closeModal()">Cancelar</button><button type="button" class="btn btn-primary" onclick="submitExport('${escapeAttr(name)}')">Exportar</button></div>`);
  }
  async function submitExport(name) {
    const destDir = normalizePathDisplay(document.getElementById("inpExportDir").value);
    if (!destDir) return;
    closeModal();
    try { const res = await api("/api/export", "POST", { name, dest_dir: destDir }); showToast(`Salvo: ${normalizePathDisplay(res.zip_path)}`); } catch (e) { showToast(e.message); }
  }

  function openImportModal() {
    openModal(`${sheetHeader("Importar", IC.download, ".ZIP ou .GGUF")}<div class="field"><label>Arquivo</label><input id="inpImportPath" type="text" placeholder="C:\\caminho\\modelo.gguf" oninput="this.value = normalizePathDisplay(this.value)" /></div><div class="field"><label>Nome (opcional)</label><input id="inpImportName" type="text" /></div><div class="sheet-foot"><button type="button" class="btn" onclick="closeModal()">Cancelar</button><button type="button" class="btn btn-primary" onclick="submitImport()">Importar</button></div>`);
  }
  async function submitImport() {
    const filePath = normalizePathDisplay(document.getElementById("inpImportPath").value);
    const customName = document.getElementById("inpImportName").value.trim();
    if (!filePath) return;
    closeModal();
    try { const res = await api("/api/import", "POST", { file_path: filePath, custom_name: customName }); showToast(`Importado: ${res.name}`); await loadAll(); } catch (e) { showToast(e.message); }
  }

  function openDeleteModal(name) {
    openModal(`${sheetHeader("Excluir", IC.trash, escapeHtml(name))}<div class="sheet-foot"><button type="button" class="btn" onclick="closeModal()">Cancelar</button><button type="button" class="btn btn-soft-red" onclick="submitDelete('${escapeAttr(name)}')">Excluir</button></div>`);
  }
  async function submitDelete(name) {
    closeModal();
    try { await api("/api/delete", "POST", { name }); showToast(`Excluído: ${name}`); await loadAll(); } catch (e) { showToast(e.message); }
  }

  function openConfigModal() {
    const currentDir = normalizePathDisplay(document.getElementById("modelsDirText").textContent || "");
    openModal(`${sheetHeader("OLLAMA_MODELS", IC.sliders)}<div class="field"><label>Diretório</label><input id="inpModelsDir" type="text" value="${escapeAttr(currentDir)}" oninput="this.value = normalizePathDisplay(this.value)" /></div><div class="sheet-foot"><button type="button" class="btn" onclick="closeModal()">Cancelar</button><button type="button" class="btn btn-primary" onclick="submitSaveConfig(false)">Salvar</button><button type="button" class="btn btn-soft-green" onclick="submitSaveConfig(true)">Salvar e Reiniciar</button></div>`);
  }
  async function submitSaveConfig(andRestart) {
    const modelsDir = normalizePathDisplay(document.getElementById("inpModelsDir").value);
    if (!modelsDir) return;
    closeModal();
    try {
      const res = await api("/api/config", "POST", { models_dir: modelsDir });
      document.getElementById("modelsDirText").textContent = normalizePathDisplay(res.models_dir);
      if (andRestart) await restartOllama();
      else { showToast(`Salvo: ${res.models_dir}`); await loadAll(); }
    } catch (e) { showToast(e.message); }
  }

  async function restartOllama() {
    const badge = document.getElementById("statusBadge");
    const statusText = document.getElementById("statusText");
    badge.classList.add("off"); statusText.textContent = "Reiniciando...";
    showToast("Reiniciando...");
    try { const res = await api("/api/restart", "POST", {}); showToast(res.message || "Reiniciado"); setTimeout(loadAll, 1200); }
    catch (e) { showToast(e.message); await loadAll(); }
  }

  window.addEventListener("DOMContentLoaded", () => {
    initTheme();
    renderBrowserTabs();
    loadAll();
  });

  /* Agente & Código */
  let agentSelectedFiles = new Set();
  let agentTreeCache = [];
  let agentParsedFiles = [];
  let agentAbortController = null;
  let lastTerminalError = "";

  function populateAgentModels() {
    const sel = document.getElementById("agentModelSelect");
    if (!sel) return;
    const prev = sel.value;
    const nonEmbed = modelsData.filter(m => !String(m.name || "").toLowerCase().includes("embed"));
    if (!nonEmbed.length) { sel.innerHTML = `<option value="">Nenhum modelo local</option>`; return; }
    sel.innerHTML = nonEmbed.map(m => `<option value="${escapeAttr(m.name)}">${escapeHtml(m.name)}</option>`).join("");
    if (prev && nonEmbed.some(m => m.name === prev)) sel.value = prev;
    else sel.value = (nonEmbed.find(m => m.name.toLowerCase().includes("coder")) || nonEmbed[0]).name;
  }

  async function loadAgentTree() {
    const dir = normalizePathDisplay(document.getElementById("agentProjectDir").value);
    if (!dir) return showToast("Informe a pasta do projeto.");
    try {
      const res = await api("/api/agent/tree", "POST", { project_dir: dir });
      agentTreeCache = res.files || [];
      agentSelectedFiles = new Set([...agentSelectedFiles].filter(p => agentTreeCache.some(f => f.path === p)));
      renderAgentTree();
      showToast(`${agentTreeCache.length} arquivos carregados`);
    } catch (e) { showToast(e.message); }
  }

  function setAgentPreset(kind) {
    const phaseEl = document.getElementById("agentPhaseSelect");
    const promptEl = document.getElementById("agentPromptBox");
    if (kind === "spec") { phaseEl.value = "spec"; promptEl.value = "Crie SPEC.md e TASKS.md detalhados e modulares."; }
    else if (kind === "next_task") { phaseEl.value = "implement"; promptEl.value = "Implemente a próxima tarefa pendente do TASKS.md com código 100% completo e sem placeholders."; }
    else if (kind === "review") { phaseEl.value = "fix"; promptEl.value = "Revise os arquivos marcados procurando bugs ou código incompleto e entregue a versão corrigida completa."; }
    promptEl.focus();
  }
  function setCmdPreset(cmd) { const el = document.getElementById("agentCmdInput"); if (el) { el.value = cmd; el.focus(); } }
  function setPipPreset(pkgs) { const el = document.getElementById("pipCachePkgs"); if (el) { el.value = pkgs; el.focus(); } }

  function renderAgentTree() {
    const box = document.getElementById("agentFileTree");
    const q = (document.getElementById("agentFileFilter")?.value || "").trim().toLowerCase();
    const visible = q ? agentTreeCache.filter(f => f.path.toLowerCase().includes(q)) : agentTreeCache;
    if (!visible.length) {
      box.innerHTML = `<div style="padding:12px;color:var(--muted);font-size:12px;text-align:center;">${agentTreeCache.length ? "Nenhum arquivo." : "Pasta vazia."}</div>`;
      updateAgentTokenBudget(); return;
    }
    box.innerHTML = visible.map(f => `
      <label class="file-tree-item">
        <span style="display:flex;align-items:center;gap:6px;min-width:0;">
          <input type="checkbox" class="chk-box" ${agentSelectedFiles.has(f.path) ? "checked" : ""} onchange="toggleAgentFile('${escapeAttr(f.path)}', this.checked)" />
          <span style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">${escapeHtml(f.path)}</span>
        </span>
        <span style="color:var(--muted);font-size:11px;flex-shrink:0;">${(Number(f.size || 0) / 1024).toFixed(1)} KB</span>
      </label>
    `).join("");
    updateAgentTokenBudget();
  }
  function toggleAgentFile(path, checked) { if (checked) agentSelectedFiles.add(path); else agentSelectedFiles.delete(path); updateAgentTokenBudget(); }
  function clearAgentFileSelection() { agentSelectedFiles.clear(); renderAgentTree(); }
  function updateAgentTokenBudget() {
    let bytes = 0;
    agentTreeCache.forEach(f => { if (agentSelectedFiles.has(f.path)) bytes += Number(f.size || 0); });
    document.getElementById("agentTokenBudget").textContent = `~${Math.round(bytes / 4)} tokens (${agentSelectedFiles.size} arq)`;
  }

  function parseAgentFileBlocks(text) {
    const regex = /<<<FILE:\s*([^\n>]+?)>>>\r?\n([\s\S]*?)<<<END_FILE>>>/g;
    const found = [];
    let match;
    while ((match = regex.exec(text)) !== null) found.push({ path: match[1].trim(), content: match[2] });
    return found;
  }

  async function runAgentTask() {
    const dir = normalizePathDisplay(document.getElementById("agentProjectDir").value);
    const model = document.getElementById("agentModelSelect").value;
    const numCtx = Number(document.getElementById("agentCtxSelect").value || 6144);
    const phase = document.getElementById("agentPhaseSelect").value;
    const userPrompt = (document.getElementById("agentPromptBox").value || "").trim();
    if (!model) return showToast("Selecione um modelo.");
    if (!userPrompt) return showToast("Descreva a tarefa.");

    let contextBlock = "";
    if (dir && agentSelectedFiles.size > 0) {
      try {
        const readRes = await api("/api/agent/read-files", "POST", { project_dir: dir, paths: [...agentSelectedFiles] });
        contextBlock = (readRes.files || []).map(f => `--- ARQUIVO: ${f.path} ---\n${f.content}`).join("\n\n");
      } catch (e) { showToast(e.message); }
    }

    const phaseInstructions = {
      spec: "Você é um Arquiteto de Software Sênior. Gere SPEC.md e TASKS.md completos. Use o formato:\n<<<FILE: SPEC.md>>>\nconteudo\n<<<END_FILE>>>\n<<<FILE: TASKS.md>>>\nconteudo\n<<<END_FILE>>>",
      implement: "Você é um Engenheiro de Software Sênior. Implemente de forma 100% COMPLETA, sem placeholders. Use:\n<<<FILE: caminho/arquivo.ext>>>\ncódigo completo aqui\n<<<END_FILE>>>",
      fix: "Corrija a causa raiz e entregue os arquivos completos usando:\n<<<FILE: caminho/arquivo.ext>>>\ncódigo completo aqui\n<<<END_FILE>>>"
    };

    const outBox = document.getElementById("agentOutputBox");
    const parsedBox = document.getElementById("agentParsedFilesBox");
    outBox.textContent = "Executando agente...";
    parsedBox.classList.add("hidden");
    agentParsedFiles = [];
    document.getElementById("btnAgentRun").classList.add("hidden");
    document.getElementById("btnAgentStop").classList.remove("hidden");

    agentAbortController = new AbortController();
    let fullText = "";

    try {
      const res = await fetch("/api/chat-stream", {
        method: "POST",
        headers: { "Content-Type": "application/json", "X-Studio-Token": STUDIO_TOKEN },
        signal: agentAbortController.signal,
        body: JSON.stringify({
          model,
          messages: [
            { role: "system", content: phaseInstructions[phase] || phaseInstructions.implement },
            { role: "user", content: [contextBlock ? `CONTEXTO:\n${contextBlock}` : "", `TAREFA:\n${userPrompt}`].filter(Boolean).join("\n\n") }
          ],
          options: { num_ctx: numCtx, temperature: 0.15 }
        })
      });
      if (!res.ok || !res.body) throw new Error(`HTTP ${res.status}`);
      const reader = res.body.getReader();
      const decoder = new TextDecoder("utf-8");
      let buffer = "";
      outBox.textContent = "";
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split("\n");
        buffer = lines.pop() || "";
        for (const rawLine of lines) {
          const line = rawLine.trim();
          if (!line) continue;
          let evt = null;
          try { evt = JSON.parse(line); } catch (_) { continue; }
          if (evt.error) throw new Error(evt.error);
          if (evt.token) { fullText += evt.token; outBox.textContent = fullText; outBox.scrollTop = outBox.scrollHeight; }
        }
      }
      agentParsedFiles = parseAgentFileBlocks(fullText);
      if (agentParsedFiles.length > 0) {
        document.getElementById("agentParsedTitle").textContent = `${agentParsedFiles.length} arquivo(s) pronto(s)`;
        document.getElementById("agentParsedFilesList").innerHTML = agentParsedFiles.map(f => `<div>• <code>${escapeHtml(f.path)}</code> (${f.content.split("\n").length} linhas)</div>`).join("");
        parsedBox.classList.remove("hidden");
      }
    } catch (e) {
      if (e.name !== "AbortError") { outBox.textContent += `\n\n[ERRO]: ${e.message}`; showToast(e.message); }
    } finally {
      agentAbortController = null;
      document.getElementById("btnAgentRun").classList.remove("hidden");
      document.getElementById("btnAgentStop").classList.add("hidden");
    }
  }
  function stopAgentTask() { if (agentAbortController) agentAbortController.abort(); }

  async function applyAgentFilesToDisk() {
    const dir = normalizePathDisplay(document.getElementById("agentProjectDir").value);
    if (!dir || !agentParsedFiles.length) return;
    try {
      const res = await api("/api/agent/write-files", "POST", { project_dir: dir, files: agentParsedFiles });
      showToast(`${(res.written || []).length} arquivo(s) gravado(s) com backup!`);
      await loadAgentTree();
    } catch (e) { showToast(e.message); }
  }

  async function runAgentTerminalCmd() {
    const dir = normalizePathDisplay(document.getElementById("agentProjectDir").value);
    const cmd = (document.getElementById("agentCmdInput").value || "").trim();
    if (!dir || !cmd) return showToast("Informe a pasta e o comando.");
    const outEl = document.getElementById("agentTerminalOut");
    outEl.textContent = `$ ${cmd}\nExecutando...`;
    try {
      const res = await api("/api/agent/run-cmd", "POST", { project_dir: dir, command: cmd });
      const combined = [res.stdout, res.stderr].filter(Boolean).join("\n");
      outEl.textContent = `$ ${cmd} (exit ${res.returncode})\n${combined || "(sem saída)"}`;
      lastTerminalError = res.returncode !== 0 ? `Comando: ${cmd}\nExit: ${res.returncode}\n${combined}` : "";
    } catch (e) { outEl.textContent = `Erro: ${e.message}`; }
  }

  function sendTerminalErrorToAgent() {
    const text = lastTerminalError || document.getElementById("agentTerminalOut").textContent;
    if (!text) return showToast("Nenhum erro no terminal.");
    document.getElementById("agentPhaseSelect").value = "fix";
    document.getElementById("agentPromptBox").value = `Corrija este erro:\n\n${text}`;
    runAgentTask();
  }

  async function launchAiderProject() {
    const dir = normalizePathDisplay(document.getElementById("agentProjectDir").value);
    const model = document.getElementById("agentModelSelect").value;
    if (!dir) return showToast("Informe a pasta do projeto.");
    try { const res = await api("/api/agent/launch-aider", "POST", { project_dir: dir, model }); showToast(res.message || "Aider iniciado!"); } catch (e) { showToast(e.message); }
  }

  async function loadOfflineAudit() {
    const grid = document.getElementById("offlineAuditGrid");
    if (!grid) return;
    try {
      const res = await api("/api/offline-audit");
      const tools = res.tools || {};
      const labels = { ollama: "Ollama", git: "Git", python: "Python", node: "Node.js", vscode: "VS Code", aider: "Aider CLI", nvidia_smi: "NVIDIA / CUDA" };
      let html = Object.entries(labels).map(([k, lbl]) => {
        const info = tools[k] || {};
        const ok = Boolean(info.installed);
        return `<div class="audit-card"><div style="display:flex;justify-content:space-between;align-items:center;"><strong style="font-size:12.5px;">${lbl}</strong><span class="chip ${ok ? "gpu" : "heavy"}">${ok ? "OK" : "Ausente"}</span></div><div style="font-size:11px;color:var(--muted);word-break:break-all;">${escapeHtml(info.path || "Não encontrado")}</div></div>`;
      }).join("");
      html += `<div class="audit-card"><div style="display:flex;justify-content:space-between;align-items:center;"><strong style="font-size:12.5px;">Continue.dev</strong><span class="chip ${res.continue_configured ? "gpu" : "cpu"}">${res.continue_configured ? "Configurado" : "Pendente"}</span></div><div style="font-size:11px;color:var(--muted);word-break:break-all;">${escapeHtml(res.continue_path || "")}</div></div>`;
      (res.disks || []).forEach(d => {
        html += `<div class="audit-card"><strong style="font-size:12.5px;">Disco Livre</strong><div style="font-size:13px;font-weight:700;">${d.free_gb} / ${d.total_gb} GB</div><div style="font-size:11px;color:var(--muted);word-break:break-all;">${escapeHtml(d.label)}</div></div>`;
      });
      grid.innerHTML = html;
      const pipDirEl = document.getElementById("pipCacheDir");
      if (pipDirEl && !pipDirEl.value) {
        const curModelsDir = normalizePathDisplay(document.getElementById("modelsDirText").textContent || "");
        pipDirEl.value = curModelsDir ? `${curModelsDir}\\offline_wheels` : "D:\\ollama\\offline_wheels";
      }
    } catch (e) { grid.innerHTML = `<div style="color:var(--red-text);">${escapeHtml(e.message)}</div>`; }
  }

  async function syncContinueOffline() {
    try {
      const res = await api("/api/offline/sync-continue", "POST", {});
      showToast(`Continue.dev configurado (${res.count} modelos)`);
      loadOfflineAudit();
    } catch (e) { showToast(e.message); }
  }

  async function downloadOfflinePip() {
    const dest_dir = normalizePathDisplay(document.getElementById("pipCacheDir").value);
    const packages = document.getElementById("pipCachePkgs").value;
    const outEl = document.getElementById("pipCacheOut");
    outEl.textContent = "Baixando pacotes Python...";
    try {
      const res = await api("/api/offline/pip-download", "POST", { dest_dir, packages });
      outEl.textContent = res.output || "Concluído.";
      showToast(res.ok ? `Pacotes salvos em ${res.dest_dir}` : "Erro ao baixar pacotes");
    } catch (e) { outEl.textContent = `Erro: ${e.message}`; showToast(e.message); }
  }
</script>
</body>
</html>
"""


class ReusableThreadingServer(socketserver.ThreadingTCPServer):
    allow_reuse_address = True


class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        print(f"[HTTP] {self.address_string()} - {format % args}")

    def _is_valid_host(self) -> bool:
        """Proteção contra DNS Rebinding: aceita apenas localhost / 127.0.0.1 na porta configurada."""
        host = (self.headers.get("Host") or "").strip().lower()
        return host in (f"127.0.0.1:{PORT}", f"localhost:{PORT}", "127.0.0.1", "localhost")

    def _is_authorized_post(self) -> bool:
        """Exige token de sessão e valida Origin/Referer para prevenir CSRF."""
        token = self.headers.get("X-Studio-Token", "")
        if not token or not secrets.compare_digest(token, SESSION_TOKEN):
            return False
        origin = (self.headers.get("Origin") or "").strip().lower()
        if origin:
            allowed = (f"http://127.0.0.1:{PORT}", f"http://localhost:{PORT}")
            if origin not in allowed:
                return False
        return True

    def _send_security_headers(self):
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; connect-src 'self'; frame-ancestors 'none';",
        )

    def _send_json(self, code: int, payload: dict):
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self._send_security_headers()
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _read_json(self) -> dict:
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            raise ValueError("Content-Length inválido.")
        if length < 0 or length > MAX_JSON_BODY_BYTES:
            raise ValueError("Payload excede o limite permitido.")
        if length == 0:
            return {}
        raw = self.rfile.read(length).decode("utf-8")
        data = json.loads(raw)
        if not isinstance(data, dict):
            raise ValueError("Corpo JSON deve ser um objeto.")
        return data

    def do_GET(self):
        if not self._is_valid_host():
            self._send_json(403, {"error": "Host não permitido"})
            return

        parsed_url = urllib.parse.urlparse(self.path)
        path = parsed_url.path
        query = urllib.parse.parse_qs(parsed_url.query)

        if path in ("/", "/index.html"):
            rendered_html = HTML_PAGE.replace("__STUDIO_TOKEN__", SESSION_TOKEN)
            raw = rendered_html.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self._send_security_headers()
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return

        if path == "/api/tags":
            code, data = ollama_request("GET", "/api/tags")
            if code < 400 and isinstance(data, dict) and isinstance(data.get("models"), list):
                data["models"] = enrich_installed_models(data["models"])
            self._send_json(code, data)
            return

        if path == "/api/ps":
            code, data = ollama_request("GET", "/api/ps")
            self._send_json(code, data)
            return

        if path == "/api/catalog":
            force_refresh = query.get("refresh", [""])[0] == "1"
            jobs_copy = get_pull_jobs_snapshot()
            catalog_live = get_live_library_catalog(force_refresh=force_refresh)
            self._send_json(200, {
                "catalog": catalog_live,
                "jobs": jobs_copy,
            })
            return

        if path == "/api/pull-status":
            self._send_json(200, {"jobs": get_pull_jobs_snapshot()})
            return

        if path == "/api/offline-audit":
            self._send_json(200, get_offline_audit())
            return

        if path == "/api/info":
            self._send_json(200, {
                "hardware": detect_hardware_specs(),
                "models_dir": format_clean_path(get_ollama_models_dir()),
                "default_export_dir": format_clean_path(Path.home() / "Desktop" / "OllamaExports"),
                "favorites": get_favorites_list(),
            })
            return

        self._send_json(404, {"error": "Rota não encontrada"})

    def do_POST(self):
        if not self._is_valid_host():
            self._send_json(403, {"error": "Host não permitido"})
            return
        if not self._is_authorized_post():
            self._send_json(403, {"error": "Token de sessão inválido ou ausente"})
            return

        parsed_url = urllib.parse.urlparse(self.path)
        path = parsed_url.path

        try:
            body = self._read_json()
        except Exception as e:
            self._send_json(400, {"error": f"JSON inválido: {e}"})
            return

        if path == "/api/favorites/toggle":
            name = str(body.get("name") or "").strip()
            if not name:
                self._send_json(400, {"error": "Modelo obrigatório"})
                return
            force_val = body.get("favorite") if "favorite" in body else None
            is_fav, fav_list = toggle_favorite_model(name, force_state=force_val)
            self._send_json(200, {"ok": True, "is_favorite": is_fav, "favorites": fav_list})
            return

        if path == "/api/run":
            try:
                model = validate_model_name(body.get("model") or "")
            except ValueError as e:
                self._send_json(400, {"error": str(e)})
                return
            keep_alive = str(body.get("keep_alive") or "30m").strip()
            code, data = ollama_request("POST", "/api/generate", {
                "model": model,
                "prompt": "",
                "keep_alive": keep_alive,
                "stream": False,
            })
            if code >= 400 or "error" in data:
                self._send_json(code if code >= 400 else 500, data)
                return
            self._send_json(200, {"ok": True, "model": model})
            return

        if path == "/api/unload":
            try:
                model = validate_model_name(body.get("model") or "")
            except ValueError as e:
                self._send_json(400, {"error": str(e)})
                return
            code, data = ollama_request("POST", "/api/generate", {
                "model": model,
                "prompt": "",
                "keep_alive": 0,
                "stream": False,
            })
            if code >= 400 or "error" in data:
                self._send_json(code if code >= 400 else 500, data)
                return
            self._send_json(200, {"ok": True, "model": model})
            return

        if path == "/api/chat":
            try:
                model = validate_model_name(body.get("model") or "")
            except ValueError as e:
                self._send_json(400, {"error": str(e)})
                return
            messages = body.get("messages") or []
            options = sanitize_ollama_options(body.get("options"))
            keep_alive = str(body.get("keep_alive") or "30m").strip()
            req_obj: dict = {
                "model": model,
                "messages": messages,
                "keep_alive": keep_alive,
                "stream": False,
            }
            if options:
                req_obj["options"] = options
            if body.get("format") == "json":
                req_obj["format"] = "json"

            code, data = ollama_request("POST", "/api/chat", req_obj, timeout=600)
            if code >= 400 or "error" in data:
                self._send_json(code if code >= 400 else 500, data)
                return
            msg_obj = data.get("message") or {}
            reply_text = msg_obj.get("content", "")
            eval_count = int(data.get("eval_count") or 0)
            eval_dur = int(data.get("eval_duration") or 0)
            total_dur = int(data.get("total_duration") or 0)
            tps = round(eval_count / (eval_dur / 1e9), 1) if eval_dur > 0 and eval_count > 0 else 0
            dur_sec = round(total_dur / 1e9, 2) if total_dur > 0 else 0
            self._send_json(200, {
                "ok": True,
                "reply": reply_text,
                "model": model,
                "metrics": {"tps": tps, "evalCount": eval_count, "durationSec": dur_sec},
            })
            return

        if path == "/api/chat-stream":
            try:
                model = validate_model_name(body.get("model") or "")
            except ValueError as e:
                self._send_json(400, {"error": str(e)})
                return
            messages = body.get("messages") or []
            options = sanitize_ollama_options(body.get("options"))
            keep_alive = str(body.get("keep_alive") or "30m").strip()

            url = f"{OLLAMA_HOST}/api/chat"
            req_obj: dict = {
                "model": model,
                "messages": messages,
                "keep_alive": keep_alive,
                "stream": True,
            }
            if options:
                req_obj["options"] = options
            if body.get("format") == "json":
                req_obj["format"] = "json"
            if body.get("think") is True:
                req_obj["think"] = True

            payload = json.dumps(req_obj).encode("utf-8")
            req = urllib.request.Request(
                url,
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )

            try:
                with urllib.request.urlopen(req, timeout=600) as resp:
                    self.send_response(200)
                    self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
                    self.send_header("Cache-Control", "no-store")
                    self._send_security_headers()
                    self.end_headers()

                    for raw_line in resp:
                        line = raw_line.decode("utf-8", errors="replace").strip()
                        if not line:
                            continue
                        try:
                            evt = json.loads(line)
                        except Exception:
                            continue

                        if "error" in evt:
                            err_chunk = (json.dumps({"error": evt["error"]}, ensure_ascii=False) + "\n").encode("utf-8")
                            try:
                                self.wfile.write(err_chunk)
                                self.wfile.flush()
                            except Exception:
                                pass
                            return

                        msg_obj = evt.get("message") or {}
                        token_piece = msg_obj.get("content", "")
                        thinking_piece = msg_obj.get("thinking", "")
                        done_flag = bool(evt.get("done"))

                        out_evt: dict = {}
                        if token_piece:
                            out_evt["token"] = token_piece
                        if thinking_piece:
                            out_evt["thinking"] = thinking_piece
                        if done_flag:
                            out_evt["done"] = True
                            eval_count = int(evt.get("eval_count") or 0)
                            eval_dur = int(evt.get("eval_duration") or 0)
                            total_dur = int(evt.get("total_duration") or 0)
                            tps = round(eval_count / (eval_dur / 1e9), 1) if eval_dur > 0 and eval_count > 0 else 0
                            dur_sec = round(total_dur / 1e9, 2) if total_dur > 0 else 0
                            out_evt["metrics"] = {"tps": tps, "evalCount": eval_count, "durationSec": dur_sec}

                        if out_evt:
                            out_line = (json.dumps(out_evt, ensure_ascii=False) + "\n").encode("utf-8")
                            try:
                                self.wfile.write(out_line)
                                self.wfile.flush()
                            except (BrokenPipeError, ConnectionResetError):
                                return
            except urllib.error.HTTPError as e:
                err_body = e.read().decode("utf-8", errors="replace")
                try:
                    msg = json.loads(err_body).get("error", err_body)
                except Exception:
                    msg = err_body or str(e)
                self._send_json(e.code, {"error": msg})
            except Exception as e:
                self._send_json(502, {"error": f"Erro em {OLLAMA_HOST}: {e}"})
            return

        if path == "/api/pull":
            try:
                name = validate_model_name(body.get("name") or "")
            except ValueError as e:
                self._send_json(400, {"error": str(e)})
                return
            mode = (body.get("mode") or "auto").strip().lower()
            job = start_pull_job(name, mode)
            self._send_json(200, {"ok": True, "job": job})
            return

        if path == "/api/pull-control":
            action = str(body.get("action") or "").strip().lower()
            job_id = str(body.get("job_id") or "").strip()
            model_name = str(body.get("model") or "").strip()

            if action == "pause":
                job = pause_pull_job(job_id=job_id, model_name=model_name)
                if not job:
                    self._send_json(404, {"error": "Download não encontrado"})
                    return
                self._send_json(200, {"ok": True, "job": job, "jobs": get_pull_jobs_snapshot()})
                return

            if action == "resume":
                job = resume_pull_job(job_id=job_id, model_name=model_name)
                if not job:
                    self._send_json(404, {"error": "Download não encontrado"})
                    return
                self._send_json(200, {"ok": True, "job": job, "jobs": get_pull_jobs_snapshot()})
                return

            if action == "remove":
                removed = remove_pull_job(job_id=job_id, model_name=model_name)
                if not removed:
                    self._send_json(404, {"error": "Download não encontrado"})
                    return
                self._send_json(200, {"ok": True, "jobs": get_pull_jobs_snapshot()})
                return

            self._send_json(400, {"error": "Ação de download inválida"})
            return

        if path == "/api/copy":
            try:
                source = validate_model_name(body.get("source") or "")
                dest = validate_model_name(body.get("destination") or "")
            except ValueError as e:
                self._send_json(400, {"error": str(e)})
                return
            code, data = ollama_request("POST", "/api/copy", {"source": source, "destination": dest})
            if code < 400 and "error" not in data:
                data["name"] = dest
                sync_favorite_on_model_change(source, dest, keep_old=True)
            self._send_json(code, data)
            return

        if path == "/api/rename":
            try:
                old_name = validate_model_name(body.get("old_name") or "")
                new_name = validate_model_name(body.get("new_name") or "")
            except ValueError as e:
                self._send_json(400, {"error": str(e)})
                return
            if old_name == new_name:
                self._send_json(400, {"error": "Nome igual ao atual"})
                return

            code, data = ollama_request("POST", "/api/copy", {"source": old_name, "destination": new_name})
            if code >= 400 or "error" in data:
                self._send_json(code if code >= 400 else 500, data)
                return

            installed = list_installed_names()
            if new_name not in installed:
                self._send_json(500, {"error": f"Falha ao verificar '{new_name}'."})
                return

            del_code, del_data = ollama_request("DELETE", "/api/delete", {"name": old_name})
            if del_code >= 400 or "error" in del_data:
                self._send_json(del_code if del_code >= 400 else 500, del_data)
                return

            sync_favorite_on_model_change(old_name, new_name, keep_old=False)
            self._send_json(200, {"ok": True, "new_name": new_name})
            return

        if path == "/api/create-tuned":
            try:
                from_model = validate_model_name(body.get("from_model") or "")
                name = validate_model_name(body.get("name") or "")
            except ValueError as e:
                self._send_json(400, {"error": str(e)})
                return
            params = sanitize_ollama_options({
                "num_gpu": body.get("num_gpu", 99),
                "num_ctx": body.get("num_ctx", 4096),
                "temperature": body.get("temperature"),
            })
            payload: dict = {
                "model": name,
                "from": from_model,
                "parameters": params,
                "stream": False,
            }
            sys_prompt = str(body.get("system") or "").strip()
            if sys_prompt:
                payload["system"] = sys_prompt
            code, data = ollama_request("POST", "/api/create", payload)
            if code < 400 and "error" not in data:
                data["name"] = name
                sync_favorite_on_model_change(from_model, name, keep_old=True)
            self._send_json(code, data)
            return

        if path == "/api/export":
            try:
                name = validate_model_name(body.get("name") or "")
            except ValueError as e:
                self._send_json(400, {"error": str(e)})
                return
            dest_dir = normalize_backslashes(str(body.get("dest_dir") or ""))
            if not dest_dir:
                self._send_json(400, {"error": "Pasta de destino obrigatória"})
                return
            try:
                zip_path = export_model_zip(name, dest_dir)
                self._send_json(200, {"ok": True, "zip_path": zip_path})
            except Exception as e:
                self._send_json(500, {"error": str(e)})
            return

        if path == "/api/import":
            file_path = normalize_backslashes(str(body.get("file_path") or ""))
            custom_name = str(body.get("custom_name") or "").strip()
            if not file_path:
                self._send_json(400, {"error": "Caminho obrigatório"})
                return
            try:
                imported_name = import_model_from_path(file_path, custom_name)
                self._send_json(200, {"ok": True, "name": imported_name})
            except Exception as e:
                self._send_json(500, {"error": str(e)})
            return

        if path == "/api/delete":
            try:
                name = validate_model_name(body.get("name") or "")
            except ValueError as e:
                self._send_json(400, {"error": str(e)})
                return
            code, data = ollama_request("DELETE", "/api/delete", {"name": name})
            if code < 400 and "error" not in data:
                toggle_favorite_model(name, force_state=False)
            self._send_json(code, data)
            return

        if path == "/api/config":
            models_dir = normalize_backslashes(str(body.get("models_dir") or ""))
            try:
                saved_dir = set_models_directory(models_dir)
                self._send_json(200, {"ok": True, "models_dir": saved_dir})
            except Exception as e:
                self._send_json(400, {"error": str(e)})
            return

        if path == "/api/restart":
            try:
                result = restart_ollama_service()
                self._send_json(200, result)
            except Exception as e:
                self._send_json(500, {"error": f"Falha ao reiniciar: {e}"})
            return

        if path == "/api/agent/tree":
            try:
                files = list_project_tree(body.get("project_dir") or "")
                self._send_json(200, {"ok": True, "files": files})
            except Exception as e:
                self._send_json(400, {"error": str(e)})
            return

        if path == "/api/agent/read-files":
            try:
                data = read_project_files(body.get("project_dir") or "", body.get("paths") or [])
                self._send_json(200, data)
            except Exception as e:
                self._send_json(400, {"error": str(e)})
            return

        if path == "/api/agent/write-files":
            try:
                written = write_project_files(body.get("project_dir") or "", body.get("files") or [])
                self._send_json(200, {"ok": True, "written": written})
            except Exception as e:
                self._send_json(400, {"error": str(e)})
            return

        if path == "/api/agent/run-cmd":
            try:
                res = run_project_command(body.get("project_dir") or "", body.get("command") or "")
                self._send_json(200, res)
            except Exception as e:
                self._send_json(400, {"error": str(e)})
            return

        if path == "/api/agent/launch-aider":
            try:
                res = launch_aider_for_project(body.get("project_dir") or "", body.get("model") or "")
                self._send_json(200, res)
            except Exception as e:
                self._send_json(400, {"error": str(e)})
            return

        if path == "/api/offline/sync-continue":
            try:
                res = sync_continue_config_from_installed()
                self._send_json(200, res)
            except Exception as e:
                self._send_json(400, {"error": str(e)})
            return

        if path == "/api/offline/pip-download":
            try:
                res = download_offline_pip_wheels(body.get("dest_dir") or "", body.get("packages") or "")
                self._send_json(200, res)
            except Exception as e:
                self._send_json(400, {"error": str(e)})
            return

        self._send_json(404, {"error": "Rota não encontrada"})


def main():
    apply_persisted_models_dir()
    url = f"http://127.0.0.1:{PORT}"
    print(f"Servidor rodando em {url} (Ollama em {OLLAMA_HOST})")
    try:
        webbrowser.open(url)
    except Exception:
        pass
    with ReusableThreadingServer(("127.0.0.1", PORT), Handler) as httpd:
        httpd.serve_forever()


if __name__ == "__main__":
    main()
# Ollama Studio

Aplicativo web local para conversar com modelos do Ollama e gerenciar modelos e
configurações. O repositório inclui duas versões independentes:

- `ollama_studios_pro.py` — versão Pro.
- `ollama_studios_max.py` — versão Max, com opções adicionais de inicialização.

## Requisitos

- Python 3.10 ou superior.
- [Ollama](https://ollama.com/download) instalado e acessível em
  `http://127.0.0.1:11434`.

As aplicações usam apenas a biblioteca padrão do Python; não é necessário
instalar dependências com `pip`.

## Executar

No terminal, a partir desta pasta:

```powershell
python ollama_studios_max.py
```

Ou execute a versão Pro:

```powershell
python ollama_studios_pro.py
```

Ambas iniciam o painel local na porta `8765` e tentam abrir o navegador. A
versão Max também aceita:

```powershell
python ollama_studios_max.py --port 8766 --ollama http://127.0.0.1:11434 --no-browser
```

Use `python ollama_studios_max.py --help` para ver todas as opções.

## Segurança e dados locais

O painel foi projetado para acesso local. Não exponha a porta do aplicativo à
rede pública. Configurações e dados de execução são mantidos localmente e
ignorados pelo Git.

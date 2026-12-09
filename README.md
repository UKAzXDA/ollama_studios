# Ollama Studio

Aplicativo web local para conversar com modelos do Ollama e gerenciar modelos e
configurações. Os arquivos Python **não são apenas scripts de terminal**: cada
um inicia um servidor local e inclui uma interface gráfica web que abre no
navegador. O repositório inclui duas versões independentes:

- `ollama_studios_pro.py` — versão Pro.
- `ollama_studios_max.py` — versão Max, com opções adicionais de inicialização.

## Interface gráfica

As telas abaixo mostram a interface real do aplicativo. A versão Max inclui
conversa e gerenciamento de modelos; a versão Pro também oferece biblioteca de
modelos.

| Max — conversa | Max — modelos |
|---|---|
| ![Tela de conversa do Ollama Studio Max](max-conversa.png) | ![Modelos no Ollama Studio Max](max-modelos.png) |

| Pro — modelos locais | Pro — biblioteca |
|---|---|
| ![Modelos locais do Ollama Studio Pro](pro-modelos-locais.png) | ![Biblioteca do Ollama Studio Pro](pro-biblioteca.png) |

## Requisitos

- Python 3.10 ou superior.
- [Ollama](https://ollama.com/download) instalado e acessível em
  `http://127.0.0.1:11434`.

As aplicações usam apenas a biblioteca padrão do Python; não é necessário
instalar dependências com `pip`.

## Executar a interface

No terminal, a partir desta pasta, execute um dos arquivos. O painel será
aberto no navegador; mantenha o terminal aberto enquanto estiver usando o
aplicativo.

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

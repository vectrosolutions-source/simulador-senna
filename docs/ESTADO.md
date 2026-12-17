# Estado técnico · Simulador Senna

- **Data:** 17/12/2026
- **Diretório local do repositório:** `/Users/caioibrahim/Documents/Antigravity/Simulador Senna` (Git local inicializado em `main`; remoto GitHub pendente de URL)
- **Documentação principal e fila de tarefas (Vectro Central):** `/Users/caioibrahim/Documents/Vectro Central/projetos/simulador-senna/`
- **Situação atual:**
  - `D00` (integração documental na Central): validada.
  - `T01` (auditoria do gateway `evolution-go-calls`, SHA `213771949a29269431f7450f5a8be7e8fe41fa75`): validada.
  - `T02` (inventário somente leitura da VPS `194.163.185.185`, configuração isolada em `lab/` e plano de remoção): validada.
  - `T03` (simulador offline Python): **validada (simulado)** — `.venv/bin/python -m pytest -q` passou (`8 passed in 0.86s`, sem rede ou chaves). Nenhum teste real em aparelho/WhatsApp foi executado.
- **Próximas tarefas liberadas (em ordem numérica):**
  - `T04` (Provar mídia no telefone — depende de build/subida do gateway isolado e número dedicado de teste)
  - `T05` (Persistir eventos e entregas — independente de WhatsApp/aparelho)
  - `T07` (Construir núcleo de conversa — independente de WhatsApp/aparelho)
  - `T09` (Selecionar STT e TTS) e `T13` (Curar fontes históricas)

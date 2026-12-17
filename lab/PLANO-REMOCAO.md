# Plano de Remoção e Isolamento · Laboratório Simulador Senna (T02)

## Escopo de isolamento (VPS 194.163.185.185 ou Mac local)
- **Projeto Compose:** `senna-lab` (`lab/docker-compose.lab.yml`)
- **Contêineres:** `senna-lab-gateway`, `senna-lab-postgres`
- **Rede dedicada:** `senna_lab_net` (bridge local; sem conexão com `easypanel`, `easypanel-disparos`, `easypanel-capital-premios` ou redes `supabase-*`)
- **Volume dedicado:** `senna_lab_pg_data` (ZERO compartilhamento com `evolution_evolution-api_instances` ou qualquer volume existente)
- **Exposição de porta:** apenas `127.0.0.1:18080` (nunca `0.0.0.0`, especialmente na VPS 194 onde `ufw` está inativo)
- **Diretório proposto na VPS 194 (quando T04 for autorizado):** `/opt/senna-lab` (fora de `/etc/easypanel` e de qualquer stack de produção)

## Como remover completamente o laboratório (sem afetar outros serviços)
1. **Desconectar/revogar sessão de teste (se pareada):**
   - Chamar logout da instância de teste no gateway (`DELETE /instance/logout`) ou desvincular o dispositivo no aparelho de teste.
2. **Parar e remover apenas os contêineres, rede e volumes do projeto `senna-lab`:**
   ```bash
   docker compose -p senna-lab -f lab/docker-compose.lab.yml down -v --remove-orphans
   ```
3. **Remover a imagem customizada construída para o laboratório (opcional):**
   ```bash
   docker rmi senna-lab/evolution-go-calls:21377194
   ```
4. **Remover arquivos temporários e `.env` do diretório de laboratório:**
   ```bash
   rm -rf /opt/senna-lab   # somente se implantado na VPS 194
   ```
5. **Validar que nenhum serviço existente foi afetado:**
   ```bash
   docker ps --format "table {{.Names}}\t{{.Status}}"
   docker volume ls | grep -E "senna_lab|evolution_evolution-api_instances"
   ```
   Confirmar que `senna_lab_*` não existe mais e que `evolution_evolution-api_instances` e os contêineres de `disparos`/`supabase-crm`/`easypanel` permanecem intactos.

## Aviso de licença (Evolution Go)
Em cumprimento à cláusula 1.b da licença da Evolution Go (`LICENSE`), este laboratório declara explicitamente para administradores que utiliza o fork **Evolution Go Calls** (`goippro-main/evolution-go-calls`, derivado de Evolution Go sob Apache License 2.0 + condições adicionais) e `meowcaller` (MIT).

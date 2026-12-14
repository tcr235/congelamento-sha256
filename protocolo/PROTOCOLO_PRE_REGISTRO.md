# Protocolo pré-registrado — etapa final do projeto

**Projeto:** Plano de edição e reranqueamento para refinamento de código com CodeT5
**Autor:** Thiago Conte Rocha (CIn/UFPE) — disciplina de Deep Learning, prof. Cleber Zanchettin
**Data do registro:** 23/11/2026, antes de qualquer experimento descrito abaixo
**Entrega final:** 14/12/2026

Este documento fixa, antes de rodar os experimentos finais, as hipóteses, os experimentos, as métricas, os testes estatísticos e as regras de decisão. Qualquer mudança posterior entra na seção 10 (Desvios), com data e motivo. Todos os resultados das hipóteses confirmatórias serão reportados, favoráveis ou não.

---

## 1. O que já é conhecido (transparência)

O método foi desenvolvido olhando os resultados abaixo, inclusive no conjunto de teste. Por isso, **nenhum deles conta como evidência confirmatória**: são resultados de desenvolvimento.

| Resultado já visto | Conjunto | Semente |
|---|---|---|
| E0–E4 (replicação e melhorias do Draft 2), varredura de decodificação | small | 1234 |
| E5 (plano de edição) e E6 (controle), 10 épocas | small | 1234 |
| Reranqueamento E5 + E6 (Eq. 2 do relatório) e ablação | small | 1234 |
| E5m e E6m, 8 épocas, e reranqueamento | medium | 1234 |
| Piloto de refatoração (MaRV) | — | 1234 |

A evidência confirmatória virá **apenas de sementes novas**, nunca vistas: **42, 7 e 2026**.

---

## 2. Dados e partições

- **small** e **medium** do CodeXGLUE *code refinement* (`google/code_x_glue_cc_code_refinement`), partições oficiais: small 46.680 / 5.835 / 5.835; medium 52.364 / 6.546 / 6.545.
- **Validação** (seleção de checkpoint e de qualquer escolha de método): subconjuntos fixos sorteados com `random.Random(0)`: 1.000 exemplos para a EM por época; 2.000 (small) ou 1.000 (medium) para as escolhas do reranqueamento.
- **Teste:** usado **uma única vez por configuração final**, depois de todas as escolhas feitas na validação. Nenhum hiperparâmetro, critério ou modelo será escolhido olhando o teste.

---

## 3. Configurações fixas

| Item | Valor |
|---|---|
| Modelo | `Salesforce/codet5-base` (e `codet5-small` só em H6) |
| E5 (plano de edição) | alvo = `plano <code> método`; até 130 subpalavras na entrada e 200 na saída (medium: 240 / 400) |
| E6 (controle) | alvo = método corrigido; 130 / 120 (medium: 240 / 240) |
| Otimização | AdamW, lr 5e-5, aquecimento 10% (**plano cluster: 1.000 passos, ver desvio 1**), decaimento linear, lote efetivo 32, *clipping* 1,0, sem *weight decay* |
| Épocas | **Plano Kaggle:** 10 (small). **Plano cluster:** até 50 com paciência 5 na EM da validação (mesmo orçamento do artigo) |
| Checkpoint | melhor EM na validação (1.000 ex., decodificação gulosa) |
| Avaliação de modelo único | *beam search*, 5 feixes, length penalty 1,0 |
| Reranqueamento | 10 candidatos por modelo (10 feixes); nota = log-probabilidade **total** de cada modelo (alvo não truncado ao pontuar, ver desvio 2); escolha = soma das notas dos dois juízes (Eq. 2); sem nenhum ajuste por semente |
| Sementes confirmatórias | 42, 7, 2026 (a ordem dos dados e o *dropout* dependem da semente) |

**Mudança de código antes de rodar:** o modo `nbest` passará a salvar também a saída bruta (plano + código), necessária para a variável de consistência da H5. Nada mais muda no treino.

---

## 4. Hipóteses confirmatórias (família principal, small)

As 5 hipóteses abaixo formam **uma família** com correção de Holm (α = 0,05). Para cada semente *s* ∈ {42, 7, 2026}, treinam-se E5ₛ e E6ₛ.

| | Hipótese | Comparação | Estatística primária |
|---|---|---|---|
| **H1** | O plano de edição supera o controle com o mesmo orçamento | E5ₛ × E6ₛ | diferença da EM média nas 3 sementes |
| **H2** | O reranqueamento supera o melhor modelo único | Rerank(E5ₛ, E6ₛ) × E5ₛ | idem |
| **H3** | O reranqueamento supera o artigo (21,61%) | Rerank(E5ₛ, E6ₛ) × 21,61 | EM média nas 3 sementes |
| **H4** | O ganho vem da complementaridade dos formatos, não do número de modelos | Rerank(E5ₛ, E6ₛ) × melhor entre Rerank(E5ₛ, E5ₛ₊₁) e Rerank(E6ₛ, E6ₛ₊₁) | idem (mesmo nº de modelos dos dois lados; ₛ₊₁ = próxima semente, em ciclo) |
| **H5** | Um reranqueador treinado supera a soma das notas | Treinado(E5ₛ, E6ₛ) × Rerank(E5ₛ, E6ₛ) | idem |

**Teste e regra de decisão (H1, H2, H4, H5):** *bootstrap* pareado sobre os exemplos do teste (10.000 reamostragens; em cada reamostragem, a mesma amostra de exemplos para todas as sementes, e a diferença é a média sobre as sementes). O valor-p unilateral é a fração das reamostragens com diferença ≤ 0. A hipótese é **suportada** se, após Holm, p < 0,05 **e** a diferença tiver o mesmo sinal em pelo menos 2 das 3 sementes. Complementarmente, reportam-se o McNemar exato por semente, a média ± desvio-padrão entre sementes e o IC 95%.

**H3:** o valor do artigo é tratado como constante. Valor-p unilateral = fração das reamostragens da EM média ≤ 21,61. Suportada se p < 0,05 após Holm.

**Especificação da H5 (fixada agora):** regressão logística com penalidade L2 sobre os candidatos da validação (rótulo: candidato = referência). Variáveis:
- log-probabilidade total e média por token de cada juiz;
- posição do candidato no *beam* de cada modelo (11 se ausente);
- presença em uma ou nas duas listas;
- tamanho do candidato / tamanho da entrada;
- se o candidato é idêntico à entrada;
- tipo de edição entrada → candidato (remoção, substituição, inserção, mista);
- consistência entre o plano gerado e o código gerado (o código é a aplicação do plano à entrada).

A regularização C ∈ {0,01; 0,1; 1; 10} é escolhida por validação cruzada em 5 partes, agrupada por exemplo, maximizando a EM. O modelo final é ajustado em toda a validação e aplicado ao teste uma vez por semente.

---

## 5. Hipóteses do medium (família separada)

- **H1m, H2m, H3m:** as mesmas H1–H3 no medium (artigo: 13,96%), com Holm dentro da família.
- **Se houver cluster:** 3 sementes novas, até 50 épocas com paciência 5 → **confirmatório**.
- **Se só houver Kaggle:** continuação dos checkpoints de 8 épocas (semente 1234) por +4 épocas, com lr começando em 0,5 × 5e-5 e caindo linearmente até 0, sem aquecimento, a mesma para E5m e E6m → **exploratório**, rotulado assim no relatório (é a semente de desenvolvimento).

---

## 6. Análises de robustez (pré-especificadas, reportadas em qualquer caso)

1. **Vazamento treino → teste.** Um exemplo de teste é *duplicado* se sua entrada, com espaços normalizados, aparece igual no treino; é *duplicado de par* se entrada e saída aparecem iguais. Todas as métricas principais são reportadas no teste completo (análise primária) e no teste sem duplicados (robustez).
2. **Avaliador oficial.** BLEU-4 e EM das predições finais recalculados com o `evaluator/bleu.py` e a EM do repositório oficial do CodeT5. Se diferirem dos nossos na 2ª casa decimal, reportam-se os oficiais.
3. **Variação entre sementes:** média ± desvio-padrão de todas as métricas.
4. **EM por tipo de correção** (remoção, substituição, inserção, mista), com IC 95%.

---

## 7. Análises exploratórias (rotuladas como exploratórias)

- **H6:** plano de edição no CodeT5-small (E5 × E6 small), semente 42 no Kaggle; 3 sementes se houver cluster.
- **Juízes com várias sementes:** somar as notas de 3 sementes por formato (6 modelos).
- **Mais candidatos:** k = 20.
- **Comparação com o orçamento do artigo:** se houver cluster.
- Qualquer ideia nova que surgir depois deste registro.

---

## 8. Análise qualitativa (cega)

- **Amostra:** 60 exemplos do teste, sorteados com semente 0, entre os que pelo menos um de {E5₄₂, E6₄₂, Rerank₄₂} erra.
- **Anotação cega:** as três saídas de cada exemplo são apresentadas embaralhadas, sem indicar qual sistema gerou cada uma.
- **Categorias:**
  1. correta;
  2. equivalente à referência;
  3. quase certa (≤ 2 tokens);
  4. remoção indevida;
  5. edição em outro lugar;
  6. mesma região, edição diferente;
  7. idêntica à entrada.

  A identidade dos sistemas só é revelada depois de toda a anotação feita.
- **Exemplos para o relatório:** 30 exemplos em que o reranqueamento acerta e os dois modelos erram, e 30 em que o reranqueamento erra e algum modelo acerta, também sorteados com semente 0.

---

## 9. Regras de conduta

1. Teste avaliado **uma vez por configuração final**; nenhuma decisão tomada olhando o teste.
2. **Nenhuma semente é descartada.** Execução que falhar por erro técnico é repetida com a mesma semente; se não puder ser concluída, isso é reportado.
3. **Registro de execuções:** cada execução (inclusive as que falharem) vai para uma planilha com data, configuração, semente, plataforma e resultado.
4. Hipóteses não entram nem saem da família confirmatória depois deste registro.
5. Se até 06/12/2026 só existirem 2 sementes novas, a análise confirmatória usa 2 sementes, com a regra "mesmo sinal nas 2", e isso é declarado como desvio.
6. O relatório separa explicitamente: resultados de desenvolvimento (semente 1234), confirmatórios (sementes novas) e exploratórios.

---

## 10. Desvios

Todos os itens abaixo foram registrados em 24/11/2026, depois do teste rápido no cluster (64 exemplos, sem valor
de resultado) e **antes de qualquer resultado de validação ou de teste das execuções confirmatórias ter sido
examinado**. As execuções iniciadas com a configuração anterior são canceladas e apagadas (logs guardados em
`logs/antigos/`, que entram no registro de execuções da regra 3) e recomeçam do zero.

| # | Data | Desvio ou esclarecimento | Motivo |
|---|---|---|---|
| 1 | 24/11/2026 | **Aquecimento no plano cluster: 1.000 atualizações** (em vez de 10% do cronograma). | O plano cluster pretendia usar o regime do artigo. O script oficial do CodeT5 (`sh/run_exp.py` + `exp_with_args.sh`) usa `warmup=1000` para o refinamento; 10% de 50 épocas dariam cerca de 5 épocas de aquecimento (7.295 atualizações no *small*). |
| 2 | 24/11/2026 | **Score:** grava log-probabilidade total, média por token e nº de tokens; o alvo não é truncado ao pontuar (limite 512 subpalavras, com registro de truncamento). | A versão anterior gravava só a média, e a Eq. 2 e a H5 usam o total. O truncamento no limite do treino (120 no *small*) cortava candidatos longos e removia o EOS, o que favorece candidatos longos na soma. Correção de implementação; o método não muda. |
| 3 | 24/11/2026 | **Plataforma:** GPUs do Apuana; o tipo varia por nó e fica registrado em `run_info_*.json` e no CSV de resultados. Micro-lote ajustado à memória da GPU (≥ 30 GB: 32 × 1 no *small*; 24 GB: 8 × 4 no *small* e 4 × 8 no *medium*), com **lote efetivo sempre 32**; *autocast* bf16 quando a GPU suporta. | O desenvolvimento rodou em T4 (Kaggle) em fp32. Acumular gradientes é matematicamente equivalente ao lote inteiro, mas a GPU e a precisão de cada execução são reportadas, porque E5ₛ e E6ₛ podem cair em nós diferentes. |
| 4 | 24/11/2026 | **Retomada:** checkpoint de retomada gravado de forma atômica, com o estado dos geradores aleatórios; retomada com configuração diferente é recusada; cada submissão usa uma cópia congelada do código. Em 25/11/2026: corrigido um defeito dos scripts `.sbatch` (`nvidia-smi | head -1` com `pipefail` encerrava o job em silêncio, sem treinar, em 3 execuções, repetidas com a mesma semente) e acrescentado um vigia que reenfileira o job após 60 min sem saída no log (uma execução travou na época 15 e foi retomada do checkpoint). Também corrigida a medição de memória da GPU: numa fatia MIG (A100 1g.10gb, `cluster-node6`) o `nvidia-smi` informava 80 GB, o micro-lote de 32 estourou a memória e a retomada falhou antes de salvar; a memória passou a ser medida pelo PyTorch e o nó foi excluído das submissões seguintes (lote efetivo inalterado). | Robustez a reenfileiramento, preempção e falhas de infraestrutura. Não muda o treino de uma execução sem interrupção. |
| 5 | 24/11/2026 | **Esclarecimento H4:** o "melhor" entre Rerank(E5ₛ, E5ₛ₊₁) e Rerank(E6ₛ, E6ₛ₊₁) é escolhido, por semente, pela EM na validação (2.000 ex. no *small*); empate → o de formato de edição. | O texto original não dizia como escolher; escolher no teste violaria a regra 1 da seção 9. |
| 6 | 24/11/2026 | **Esclarecimento H5:** para candidatos sem plano gerado (que só o E6 propôs), a variável de consistência vale 0 e entra um indicador binário "sem plano gerado". | O texto original não definia a variável nesse caso. |
| 7 | 24/11/2026 | **Diferenças restantes para o regime oficial, mantidas como pré-registradas** (não são desvios, ficam documentadas): seleção e paciência pela EM gulosa em 1.000 exemplos fixos (oficial: BLEU+EM com 10 feixes em 5.000 exemplos sorteados a cada época, parada só quando BLEU+EM **e** perplexidade passam de 5 épocas sem melhora); *clipping* 1,0 (oficial: argumento existe, mas não é aplicado no `run_gen.py`); teste com 5 feixes (oficial: 10); bf16 (oficial: fp32). | Mudá-las agora seria alterar o método depois do registro sem necessidade. |
| 8 | 24/11/2026 | **Código de análise congelado às 22:24 (-03)**, antes de qualquer resultado confirmatório: hashes SHA-256 em `analise/CONGELADO.sha256` (`confirmatorio.py`: `aca5949c…`). O relatório de cada análise diz se o código ainda é o congelado. Detalhes que o texto original não fixava, decididos agora (lista completa em `analise/README.md`): EM token a token; Holm sobre os p brutos; reamostragens com `default_rng(0)`, as mesmas para todas as hipóteses; empate no reranqueamento → primeiro candidato da união; "sem duplicados" = entrada presente no treino; H5 com partes da validação cruzada sorteadas com `default_rng(0)` e empate → menor C; embaralhamento da anotação cega com `random.Random(0)`. | Fixar a análise inteira antes dos dados, e não só as hipóteses. Qualquer mudança posterior nesses arquivos entra nesta tabela. |
| 9 | 26/11/2026 | **Formato da anotação qualitativa.** Antes de qualquer categoria ser atribuída, a amostra cega (60 exemplos × 3 saídas, mesma ordem e mesmas letras) foi passada para uma planilha com duas colunas calculadas mecanicamente, em linguagem simples: o que a referência muda e o que a predição muda em relação à entrada, e a diferença em tokens entre predição e referência. As categorias 1 (igual à referência) e 7 (igual à entrada), que são igualdade exata, foram preenchidas automaticamente (29 e 1 saídas); as outras 150 são decididas pelo anotador, seguindo as perguntas da aba de instruções na ordem 2 → 3 → 4 → 5 → 6. Nenhuma coluna depende da identidade do sistema; a anotação continua cega. | Linhas longas de código tornavam a comparação lenta e sujeita a erro; o julgamento humano fica concentrado onde a automação não alcança (equivalência de comportamento e conferência da região). |
| 10 | 01/12/2026 | **Anotação qualitativa feita por um modelo de linguagem, e não pelo autor.** As 150 saídas que não eram igualdade exata foram classificadas pelo Gemini 4 Neon, no nível de raciocínio "High", a partir da planilha do desvio 9 (abas de anotação e de instruções), sem acesso à chave nem às predições por sistema: a anotação continua cega à identidade dos sistemas. Verificação mecânica: 180 categorias válidas, as 30 pré-preenchidas intactas e nenhuma escolha contrária à ordem de decisão; distribuição nas 150: 1 equivalente (a saída usada como exemplo nas instruções), 15 quase certas, 64 remoções indevidas, 25 edições em outro lugar e 45 na mesma região com edição diferente; 16 observações. Anotação feita em 01/12/2026; o pedido ao modelo foi só o envio da planilha com a frase "Preencha a planilha com base na aba de instruções.". **Verificação prevista (fixada em 01/12/2026, antes da revelação):** o autor classifica, sem ver as categorias do modelo, 30 saídas sorteadas com `random.Random(0)` entre as 149 classificadas pelo modelo, excluída a 1A, que é o exemplo resolvido nas instruções (5B, 6A, 8A, 10B, 10C, 14A, 14C, 16B, 19A, 23A, 25B, 26C, 27B, 29C, 30A, 31C, 32A, 33A, 33C, 35C, 38A, 41A, 42C, 44A, 50B, 51A, 53B, 53C, 56B, 57B); reportam-se a concordância simples e o κ de Cohen. Até essa verificação, o autor não abre a chave, o `exemplos_relatorio.jsonl` nem as predições da semente 42. | Falta de tempo do autor na semana da anotação. Consequência: a seção 8 previa anotação pelo autor; o artigo reporta o anotador, o modelo e o nível de raciocínio usados, e trata a análise qualitativa com essa ressalva. |
| 11 | 01/12/2026 | **Análise qualitativa do medium (exploratória, não prevista na seção 8).** Mesmo procedimento do small, com o script congelado `amostra_qualitativa.py` aplicado às saídas do medium: 60 exemplos sorteados com `random.Random(0)` entre os 6.067 em que pelo menos um de E5m₄₂, E6m₄₂ e Rerank₄₂ erra, saídas embaralhadas e chave guardada à parte; mesma planilha e mesmas instruções do desvio 9 (20 saídas exatas preenchidas automaticamente, 160 para classificar). Anotador previsto: o mesmo modelo de linguagem do desvio 10. Verificação do autor fixada agora, antes de qualquer classificação: 30 saídas sorteadas com `random.Random(0)` entre as 160 (4B, 7B, 9B, 9C, 13A, 13C, 20B, 21B, 24B, 25A, 27B, 29B, 30A, 30B, 31C, 34A, 34B, 36C, 39A, 41A, 42B, 46B, 47A, 48A, 50A, 50B, 52B, 53A, 56A, 57A). Classificação feita pelo modelo em 01/12/2026, com o mesmo pedido do desvio 10: 180 categorias válidas, as 20 pré-preenchidas intactas e nenhuma escolha contrária à ordem de decisão; distribuição nas 160: 2 equivalentes (ambas justificadas na observação), 10 quase certas, 51 remoções indevidas, 60 edições em outro lugar e 37 na mesma região com edição diferente; 23 observações. | Decisão do autor de estender a análise qualitativa ao medium; reportada como exploratória. |

---

## 11. Cronograma

| Período | Atividade |
|---|---|
| 23–29/11 | Vazamento + avaliador oficial (CPU); E5/E6 small sementes 42 e 7 (Kaggle) |
| 30/11–06/12 | Semente 2026; candidatos e notas; reranqueamentos (H2–H4); H5; medium (cluster ou continuação); H6 |
| 07–13/12 | Análise qualitativa cega; relatório final (6–8 páginas); código; vídeo (≤ 7 min) |
| 14/12 | Entrega |

**Prioridade se faltar tempo de GPU (acrescentado em 24/11/2026):** H1–H3 (*small*) → H4 → H5 → família *medium* → H6.
A ordem só define o que roda primeiro; não muda a família confirmatória nem a correção de Holm. Se uma hipótese
não puder ser testada até a entrega, isso é reportado (seção 9, regra 2).

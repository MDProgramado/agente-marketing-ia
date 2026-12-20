# Grupos de destino e categorias de busca

O mapeamento fica todo em [`config/routing.py`](../config/routing.py). Lá estão:

- **os grupos**, que são os destinos. Cada um tem um canal no Telegram
  (`TELEGRAM_CHANNELS`) e, se quiser, um grupo no WhatsApp (`WHATSAPP_GROUPS`).
- **as categorias**, que dizem o que buscar e para quais grupos vai cada oferta.
  A taxonomia é a mesma no Mercado Livre e na Shopee.
- **as buscas próprias de cada grupo** (`GROUP_SEARCHES`), além das categorias
  que levam a ele (seção "Buscas próprias dos grupos").

## Os 7 grupos

| Grupo | Nome público | Escopo |
|---|---|---|
| `grupo_mulher` | Promo Delas | Promo Delas (beleza e cuidado pessoal), moda, saúde, academia e automotivo |
| `grupo_tecnologia` | Achadinhos do Mundo Tec | Hardware, periféricos gamer, eletrônicos e decoração de setup |
| `grupo_pet` | Promo dos Pets | Cães, gatos e pets em geral |
| `grupo_homem` | Promo Deles | Esporte, ferramentas, saúde, academia, moda masculina e bônus masculino (barbeadores, perfumes) |
| `grupo_maternidade_auto` | Promo dos Babys | Maternidade, bebês e itens automotivos para bebês e família |
| `grupo_casa` | Promo da Casa | Casa e decoração, pet, ferramentas e automotivo |
| `grupo_eletrodomesticos` | Promo dos Eletrodomésticos | Eletrodomésticos: air fryer, aspiradores, cafeteiras, liquidificadores, ventiladores |

O nome público é o dos grupos no Telegram e no WhatsApp (`GROUP_LABELS`). Ele sai
no título dos lotes do WhatsApp.

## Categorias e destinos

| Categoria | Mercado Livre | Grupos | Refino pelo título |
|---|---|---|---|
| `beleza` | MLB1246 | mulher | barbeador, aparador, "masculino" → só homem (não "Homem-Aranha") |
| `masculino` | (só Shopee) | homem | unissex/feminino → só mulher; bebê/infantil → só maternidade_auto (barbeador, aparador, máquina e perfume ficam no homem) |
| `moda` | MLB1430 | mulher | "masculino" → só homem (unissex fica no mulher); bebê/infantil → só maternidade_auto |
| `saude` | MLB264586 | mulher, homem | "masculino" → só homem; "feminino" → só mulher; os dois → os dois |
| `fitness` | MLB1276 | mulher, homem | igual à saúde |
| `esporte` | (só Shopee) | homem | |
| `ferramentas` | MLB263532 | homem, casa | |
| `automotivo` | MLB5672 | mulher, casa | bebê, infantil, cadeirinha → só maternidade_auto |
| `automotivo_bebe` | MLB420409 (Passeio do Bebê), MLB271308 (Espelhos para Carros) | maternidade_auto | |
| `maternidade` | MLB1384 | maternidade_auto | |
| `pet` | MLB1071 | pet, casa | |
| `casa` | MLB1574 | casa | gamer, setup, RGB → só tecnologia |
| `eletrodomesticos` | MLB5726 | eletrodomesticos | |
| `informatica` | MLB1648 | tecnologia | |
| `eletronicos` | MLB1000, MLB196208 (Fones de Ouvido) | tecnologia | |
| `setup` | (só Shopee) | tecnologia | |

Whey e creatina aparecem nas duas categorias do ML (MLB1276 e MLB264586). O
dedup cuida da repetição. Os ids MLB1385 e MLB3697 do pedido original não existem
na API do ML; no lugar deles entraram MLB420409 + MLB271308 e MLB196208.

As palavras do refino casam inteiras ("barba" não casa "barbante"); com `*` no
fim, casam o começo da palavra (`masculin*` casa "masculino" e "masculina").
Se mais de um refino casar, a oferta vai para a soma dos grupos deles.

### Oferta que chega sem categoria

Relâmpago, watchlist e cupom do canal do ML chegam sem categoria. O agente
compara o título com as keywords da Shopee (`category_for_title`). A categoria
só vale se o título tiver uma keyword **inteira** dela ou pelo menos **2 palavras**
em comum com as keywords. Uma palavra solta ("celular") não decide, e empate
também não. Sem categoria, o cupom pergunta ao LLM e as outras fontes pulam a
oferta.

## Estoque por grupo: buscar em lote, publicar aos poucos

Com `CICLO_MODO=estoque` (o padrão), o ciclo não publica na hora. Ele enche um
estoque de candidatas por grupo, e um laço próprio publica aos poucos, para
bater a meta de cada grupo ao longo do dia. Cupons e `/ml` continuam publicando
direto.

**Ciclo de busca** (a cada `CYCLE_INTERVAL_HOURS`):

1. Os grupos com canal são ordenados pelo estoque em relação à meta. O mais
   atrasado vem primeiro; no empate, o que está há mais tempo sem busca. Grupo
   sem estoque ganha prioridade no próximo ciclo.
   **Garantia mínima:** o grupo há mais de `GROUP_MAX_HOURS_WITHOUT_SEARCH` horas
   sem busca (padrão 6), ou que nunca buscou, passa na frente de todos (do mais
   antigo para o mais novo) e busca mesmo com o estoque cheio. Assim, um grupo
   que nunca acha nada não prende os outros. Quem buscou no ciclo anterior
   nunca está atrasado: com `CYCLE_INTERVAL_HOURS` de 6 h ou mais, todos
   passariam do limite em todo ciclo, e a meta deixaria de decidir. O log avisa:
   `📦 Grupo grupo_casa sem busca há mais de 6 h: passa na frente`.
2. O primeiro grupo sempre recebe até `SEARCHES_PER_CYCLE` buscas (padrão 4).
   Os seguintes também, enquanto o estoque deles estiver abaixo da meta (ou
   pela garantia mínima) e o ciclo não passar de `MAX_SEARCHES_PER_CYCLE`
   buscas (padrão 16). Assim, um ciclo enche vários grupos de uma vez.
3. Em cada fonte, as buscas do grupo alternam as buscas próprias dele
   (`GROUP_SEARCHES`, que começam) e as das categorias que levam a ele, cada
   lista no seu rodízio (seções "Buscas próprias dos grupos" e "Rodízio das
   buscas"). Shopee e Mercado Livre também se alternam quando os dois estão em
   `DISCOVERY_SOURCES`, começando pela que o grupo usou há mais tempo. Uma
   busca já feita no ciclo, por esse ou outro grupo, não roda de novo: a
   oferta achada já foi para todos os grupos de destino. Se a fonte da vez não
   tem busca nova, vai a outra; sem nenhuma, o grupo para antes. Cada busca
   pede `SEARCH_RESULTS_PER_QUERY` resultados (padrão 50, o máximo da Shopee).
4. Cada resultado passa pelos passos 1 a 3 da próxima seção (histórico de preço,
   filtros, `reclassify` e grupos) e pelo dedup/cooldown de cada grupo. O que
   passa vira **candidata**: uma linha por oferta e grupo de destino, com
   score, preço e validade (`ESTOQUE_TTL_HOURS`, padrão 24). Ainda sem link de
   afiliado e sem legenda. A mesma oferta achada de novo renova a candidata. O
   grupo de destino pode não ser o da busca: o título decide.
5. O log de cada grupo:
   `📦 Grupo grupo_pet: 4 buscas, 23 candidatas novas, estoque 41; +9 para outros grupos`.
   As candidatas novas e o estoque são do grupo; o fim conta as que as mesmas
   buscas mandaram para outros grupos (a categoria pet também vai ao Casa).

**Publicação** (laço a cada `STOCK_TICK_SECONDS`, padrão 60):

1. A meta do grupo é `TELEGRAM_TARGET_PER_GROUP_PER_DAY` (padrão 30), até o
   teto `MAX_POSTS_PER_CHANNEL_PER_DAY`. Contam os posts normais do Telegram
   que saíram (ou podem ter saído) desde o início da janela; relâmpago não
   conta. Numa janela que vira a noite (ex.: 20–02), os posts de antes e de
   depois da meia-noite somam na mesma meta.
2. O intervalo do grupo é o tempo que falta na janela
   (`PUBLISH_START_HOUR`–`PUBLISH_END_HOUR`, padrão 8–23 no `TIMEZONE`)
   dividido pelos posts que faltam para a meta. Quando chega a vez, sai a
   melhor candidata válida, a de maior score.
3. Na hora de publicar, a candidata passa de novo pelo dedup e pelo
   quase-duplicado. Na Shopee, o preço também é conferido de novo: se subiu
   desde a busca, ela é descartada e a próxima é testada. Depois segue o fluxo
   de sempre (link de afiliado, legenda, Telegram e item do WhatsApp). Uma
   falha passageira (a conferência do preço, o link de afiliado ou o preparo
   do post deram erro) não descarta a candidata: o grupo espera 5 min e tenta
   de novo. Depois de 3 falhas seguidas, a candidata sai do estoque.
4. Enquanto o grupo tiver post pendente no Telegram, o laço não cria outro. O
   scheduler continua respeitando `MAX_POSTS_PER_CHANNEL_PER_DAY` e
   `MIN_MINUTES_BETWEEN_POSTS`. Se eles não deixam bater a meta, o agente avisa
   ao iniciar ("Meta de 30 posts por grupo por dia inalcançável…"). Com meta
   30 numa janela de 15 h, use `MIN_MINUTES_BETWEEN_POSTS=30` ou menos.

O `get_stats` (MCP) e o dashboard mostram, por grupo, as candidatas no
estoque, as publicadas hoje contra a meta e a última busca. Os dois contam
como o agente: desde o início da janela. Para isso precisam da meta e da
janela do `.env` (`TELEGRAM_TARGET_PER_GROUP_PER_DAY`,
`MAX_POSTS_PER_CHANNEL_PER_DAY`, `TIMEZONE` e
`PUBLISH_START_HOUR`/`PUBLISH_END_HOUR`):

- o `docker-compose.yml` passa ao dashboard os valores do `.env`, também com o
  nome antigo `POSTING_HOURS_*`. Depois de mudar um deles, rode
  `docker compose up -d` para o dashboard pegar o valor novo;
- o `get_stats` lê os valores do `env:` do `config.yaml` do Hermes
  (`docs/HERMES.md`). Copie para lá os mesmos valores do `.env`.

Com
`CICLO_MODO=direto`, volta o ciclo antigo: uma busca por ciclo, publicada na
hora (até `MAX_POSTS_PER_CYCLE`).

### Buscas próprias dos grupos

`GROUP_SEARCHES` dá a cada grupo as keywords da Shopee (`shopee`) e, se quiser,
ids de categoria do ML (`ml`, vazio por enquanto: os ids das categorias já
entram). Elas valem só no estoque.

| Grupo | Buscas próprias (Shopee) |
|---|---|
| `grupo_mulher` | secador de cabelo, chapinha, escova secadora, máscara capilar, perfume feminino, bolsa feminina, legging, tênis feminino, kit maquiagem, sérum facial |
| `grupo_homem` | perfume masculino, barbeador elétrico, máquina de cortar cabelo, relógio masculino, tênis masculino, chuteira, whey protein, creatina, parafusadeira, jogo de chaves |
| `grupo_casa` | organizador de cozinha, jogo de cama, panela antiaderente, potes herméticos, cortina blackout, luminária led, tapete sala, toalha de banho |
| `grupo_eletrodomesticos` | air fryer, robô aspirador, aspirador vertical, cafeteira, liquidificador, ventilador, sanduicheira, purificador de água |
| `grupo_tecnologia` | fone bluetooth, smartwatch, ssd, mouse gamer, teclado mecânico, carregador portátil, caixa de som bluetooth, headset gamer |
| `grupo_pet` | ração, tapete higiênico, antipulgas, arranhador, cama pet, fonte para gato, brinquedo para cachorro, coleira peitoral |
| `grupo_maternidade_auto` | fralda, lenço umedecido, mamadeira, babá eletrônica, bolsa maternidade, cadeirinha para carro, bebê conforto, kit higiene bebê |

- **Categoria-base.** Cada busca do grupo ganha uma categoria, para o
  `reclassify` e os refinos pelo título. É a categoria do grupo com a mesma
  busca; senão, a que tem uma busca que a contém ("ssd" → `informatica`, por
  "ssd nvme"); senão, a que tem um refino pelo título que leva ao grupo
  ("legging" → `moda`); senão, a principal do grupo (`GROUP_MAIN_CATEGORY`:
  "fralda" → `maternidade`).
- **Sem repetir.** Uma keyword que é busca do grupo e também de uma categoria
  dele ("ração") roda só como busca do grupo. O rodízio é o mesmo
  (`search_rotation:<fonte>:<busca>`).
- **Título de outro grupo.** A oferta passa pelo `reclassify` e pelos refinos,
  como nas buscas das categorias. As buscas dos grupos são mais genéricas, então
  um título claramente de pet ou de bebê vai para a categoria desse público:
  "Fralda Descartável para Cães", da busca "fralda" do Babys, vai para o
  estoque do Pets.
  - Decidem: cão, cães, filhote, felino, canino, pets, "para cachorro", "para
    gato", "cães e gatos"; bebê, recém-nascido.
  - Não decidem: gato, gatinho e cachorro sozinhos (estampa, "Orelha de Gato"),
    "cachorro quente", "pet" (garrafa PET), "dog" (hot dog), "cat"
    (Caterpillar) e "infantil".
  - Fica no grupo da busca se o título também for do público dele ("Mamadeira
    Bebê Estampa Gatinho"), se for dos dois públicos ou se a categoria já levar
    ao grupo do público. Se o grupo do público não tiver canal, vale o
    roteamento normal: o pet também vai ao Casa; sem nenhum canal, a oferta fica
    de fora.
- O log mostra a busca do grupo:
  `🔁 Rodízio: busca do grupo_pet / ração (última vez: nunca)`.

## Como uma oferta é publicada

No `CICLO_MODO=direto`, e na busca do estoque até a candidata:

1. O ciclo escolhe, em rodízio, uma categoria que tenha pelo menos um grupo
   com canal e, dentro dela, uma busca:
   - **Mercado Livre:** a página de ofertas da categoria, só Full
     (`/ofertas?category=ID&shipping=fulfillment`, pelo `ml_service`).
   - **Shopee:** uma keyword no `productOfferV2`, só ofertas AMS
     (`isAMSOffer: true`, `SHOPEE_AMS_ONLY`) e com desconto de pelo menos
     `SHOPEE_MIN_DISCOUNT_PCT` (10% por padrão).
2. A categoria da busca é conferida pelo título (`reclassify`). Ela é trocada
   quando o título aponta claramente para outra: tem uma keyword inteira da
   outra categoria e nenhuma da categoria da busca. Exemplo: a busca "suporte
   monitor" (`setup`) traz "Suporte de Babá Eletrônica…", que vai como
   `maternidade`. Não troca quando o título é de bebê, feminino ou pet e a busca já
   leva ao grupo desse público, nem quando o título tem 2 palavras em comum com
   a busca e a outra categoria só tem keyword de uma palavra ("Cooler Ventilador
   para Processador" continua em `informatica`). "Cabo USB C" sozinho também não
   troca: costuma ser só um acessório do produto. "Shampoo" e "condicionador"
   sozinhos também não: existem para pet, carro e roupa ("Shampoo Automotivo",
   "Condicionador de Tecidos" ficam na busca de origem). Na dúvida, ou se a outra categoria não leva a um grupo com
   canal, vale a da busca. O histórico de preço fica com a categoria da busca.
3. Cada oferta vai para os grupos da categoria, refinados pelo título. Grupo
   sem canal no `TELEGRAM_CHANNELS` fica de fora. Só entram no rodízio categorias
   cujos grupos padrão têm canal. O desconto mínimo da Shopee é aplicado depois
   de gravar o histórico de preço de todos os resultados.
4. Dois grupos com o mesmo canal (ou o mesmo grupo do WhatsApp) recebem a
   oferta uma vez só. O agente avisa no log ao iniciar.
5. Cada grupo recebe um post próprio, com link de afiliado próprio (o grupo vai
   no sub_id: `tg-pet-p42`, `tg-casa-p43`). No estoque, isso só acontece na
   hora de publicar.

### Rodízio das buscas

Em cada fonte, o ciclo busca a categoria que está há mais tempo sem busca (a
que nunca foi buscada vem primeiro) e, dentro dela, a keyword (ou o id do ML)
usada há mais tempo. Empates são sorteados. Assim, com N categorias ativas, N
ciclos buscam todas uma vez. O último uso de cada busca fica no banco
(`app_state`, chaves `search_rotation:<fonte>:<busca>`) e sobrevive a
reinícios. O log mostra a escolha:
`🔁 Rodízio: beleza / shampoo (última vez: 12/12 09:00)`. O dry-run não grava o
rodízio. No estoque, o rodízio vale dentro das categorias do grupo da vez, e as
buscas próprias do grupo têm um rodízio só delas: a usada há mais tempo, sem
olhar a categoria. Em cada fonte, a lista que começa é a usada há mais tempo
(empate: as buscas próprias). Assim, a alternância continua de um ciclo para o
outro, mesmo com uma busca por ciclo.

## Dedup por grupo

O controle de duplicidade é por **produto + grupo**:

- post do item já na fila do grupo;
- cooldown de republicação (`REPOST_COOLDOWN_DAYS`): o registro em
  `sent_product` tem a chave `itemId@grupo` (no ML, `mercadolivre:MLB...@grupo`);
- título quase duplicado de um post recente do grupo.

Publicar um produto no `grupo_pet` não bloqueia o mesmo produto no
`grupo_casa`.

**Transição:** os registros de antes desta mudança não têm grupo e bloqueiam
todos os grupos até o cooldown vencer. Os posts antigos guardam o nicho antigo,
então a fila e o quase-duplicado também comparam pelo **canal**: um post antigo
no canal que virou o `grupo_mulher` conta para o `grupo_mulher`.

O `/ml` e o relâmpago não são bloqueados por título parecido (o `/ml` só avisa),
como antes.

## Configurando

```env
TELEGRAM_CHANNELS={"grupo_mulher":"-100...","grupo_tecnologia":"-100...","grupo_pet":"-100...","grupo_homem":"-100...","grupo_maternidade_auto":"-100...","grupo_casa":"-100...","grupo_eletrodomesticos":"-100..."}
WHATSAPP_GROUPS={"grupo_mulher":"1203...@g.us","grupo_pet":"1203...@g.us"}
```

- A chave pode ir sem o prefixo (`"pet"` vale como `"grupo_pet"`, e
  `"eletrodomesticos"` como `"grupo_eletrodomesticos"`).
- Sem canal para o `grupo_eletrodomesticos`, as ofertas dessa categoria não são
  buscadas nem publicadas: elas não vão mais para o `grupo_casa`.
- Os **nichos antigos** (`beleza`, `moda`, `saude`, `esporte`, `automotivo`,
  `petshop`, …) não viram grupo sozinhos: são ignorados com aviso no log.
- Se `TELEGRAM_CHANNELS` só tiver nichos antigos, o agente não sobe e diz quais
  chaves trocar. Escolha qual canal existente vira qual grupo (ou crie canais
  novos) e troque as chaves.

### `/ml`

`/ml <categoria ou grupo> | <título> | <preço> | <link> | ...`

- **Com uma categoria** (ex.: `pet`): a oferta vai para os grupos dela, com o
  refino pelo título.
- **Com um grupo** (ex.: `grupo_pet`): vai só para ele.

### Cupons

- **Cupom do admin com escopo:** o escopo é o grupo (`niche` no `add_coupon`
  do MCP). Cupons antigos com escopo de nicho deixam de casar com os posts;
  cadastre de novo por grupo se precisar.
- **Cupom do `/ml`:** fica preso ao produto e vale em todos os grupos.
- **Cupons do canal do ML:** o agente classifica cada produto numa categoria
  (pelas keywords do título; na dúvida, pelo LLM) e publica nos grupos dela.

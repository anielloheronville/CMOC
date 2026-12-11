# Niobium Strategic Intelligence

[English](README.md) | **Português**

Dashboard de gestão operacional estratégica para uma operação de mineração e processamento de nióbio. Reúne mercado, logística, finanças, operações e ESG em um só lugar e incorpora modelos Prophet, Random Forest e XGBoost às páginas. Foi construído com Dash e usa uma base simulada com semente fixa, de 128 meses (jan/2015 – ago/2025).

## Visão geral

A liderança de uma operação de mineração precisa enxergar como as condições externas afetam o negócio. Neste dashboard, essas condições são o PMI industrial global, o preço spot do nióbio e o preço do diesel. As páginas mostram o efeito delas sobre demanda, produção, embarques, custos, lucro e indicadores ambientais.

A aplicação tem um layout de "mission control": uma página-resumo que leva a seis páginas de detalhe, cada uma com seu próprio filtro de período. O público-alvo são executivos, analistas de estratégia e planejamento e gerentes de operações.

A barra lateral identifica a operação como uma unidade de nióbio em Catalão, Goiás. A interface está em português do Brasil.

## Principais funcionalidades

A aplicação principal é o `dashboard_final_CMOC_ML.py`. Todas as páginas têm um filtro de período recolhível.

| Página (rota) | O que mostra |
|---|---|
| **Painel Principal** `/` | Seis cards de resumo, cada um com um minigráfico e um link para a página de detalhe: lucro líquido acumulado, preço spot médio do nióbio, volume distribuído por tipo de fluxo, minério movimentado, participação média de energia renovável (medidor) e demanda global por setor. |
| **Cenário Global** `/global` | Mapa das unidades operacionais (mina, planta química, porto). Cards de PMI, preço do nióbio e preço do diesel com mínimo/máximo. Produção total e PMI médio. Demanda global comparada ano a ano. Produção vs. PMI em dois eixos. Demanda total por setor. |
| **Logística** `/logistica` | KPIs de volume exportado vs. mercado interno. Mapa de rotas da planta química até cada destino, com espessura da linha proporcional ao volume (rota do porto em ciano, clientes nacionais em magenta). Volume por destino. |
| **Análise Financeira** `/financeiro` | Lucro total e receita média mensal. Controles deslizantes de cenário (±20 % no custo variável, ±20 % na receita) redesenham uma curva de lucro acumulado simulado ao lado da curva base. Uma previsão de lucro de 12 meses com **Prophet** e regressores externos (preço spot, PMI, preço do diesel, produção defasada em um mês) mostra a faixa de previsão e o R² dentro da amostra. A previsão exige pelo menos 24 meses no período selecionado. |
| **Otimização Operacional** `/operacional` | Minério movimentado e teor médio. Importância das variáveis por **Random Forest** para o custo operacional variável, usando massa de minério, horas de escavadeira, quilometragem de caminhões e diesel. Um modelo **XGBoost** de custo de manutenção, com divisão cronológica 80/20 entre treino e teste, plotado como real vs. previsto com o R² de teste. |
| **Sustentabilidade (ESG)** `/esg` | Emissões totais de CO₂ e participação média de renováveis. Gráfico de área das emissões mensais. Uma opção para alternar entre intensidade hídrica (m³ de água nova por tonelada de nióbio) e taxa de reciclagem de resíduos, ambas com média móvel de 12 meses. |
| **Demanda de Mercado** `/mercado` | Gráfico de pizza com a participação de mercado por setor de uso final (participações fixas). Gráfico de área empilhada da demanda mensal por setor. |

## Geração de dados sintéticos

As bases são criadas por scripts de simulação com semente fixa (`np.random.seed(42)`):

- **Fatores macroeconômicos.** PMI, preço do diesel e preço spot do nióbio seguem processos de Ornstein–Uhlenbeck com reversão à média.
- **Demanda.** São cinco setores de uso final: construção, óleo e gás, automotivo, aço inoxidável e químico. Os choques entre eles são correlacionados por meio de um fator de Cholesky. Cada setor tem sua própria sensibilidade ao PMI e sua própria elasticidade-preço.
- **Produção.** A produção acompanha a demanda. Em cada mês há 5 % de chance de um choque operacional que reduz a produção em 10–30 %. Em seguida, a produção de 2021 é ajustada para um total anual fixo.
- **Variáveis derivadas.** Minério movimentado, horas de escavadeira, km de caminhões, consumo de diesel e de eletricidade, água, resíduos, emissões, receita (mix de contrato e spot), custos variáveis, de manutenção e fixos, e lucro líquido.
- **Logística.** Cada mês tem de 2 a 5 rodadas de envio. 70 % da produção segue por ferrovia até um complexo portuário para exportação, e 30 % segue por rodovia para cinco clientes industriais no mercado interno.

## Stack tecnológica

- **Python**, **Dash 3**, **Dash Bootstrap Components** (tema Cyborg, ícones Font Awesome)
- **Plotly**: mapas Mapbox (`scattermapbox`), subplots e indicadores
- **pandas** e **NumPy**
- **Prophet** (previsão), **scikit-learn** (Random Forest, R²), **XGBoost**
- **SQLite** por meio do módulo `sqlite3` da biblioteca padrão
- **gunicorn** para servir o `server` em produção

## Modelo de dados (`niobio_final_db.sqlite`)

| Tabela | Granularidade | Campos principais |
|---|---|---|
| `dados_producao` | Uma linha por mês (128 linhas) | PMI, preços do diesel e spot, demanda por setor, produção, minério movimentado e teor, horas e km de equipamentos, energia/água/resíduos, receita, custos, lucro líquido, CO₂ |
| `locais_operacionais` | Uma linha por unidade (8 linhas) | Nome, cidade, tipo (mina, planta química, complexo portuário, cliente interno), latitude/longitude |
| `fluxo_logistico` | Uma linha por embarque (2.634 linhas) | ID do pedido, mês, origem, destino, tipo de fluxo (exportação/mercado interno), volume, modal (ferroviário/rodoviário), datas de pedido e envio |

## Estrutura do projeto

```
dashboard_final_CMOC_ML.py          # Aplicação principal (7 páginas, modelos de ML, expõe `server`)
generate_db_logistics.py            # Gera o niobio_final_db.sqlite (produção + unidades + embarques)
generate_db_econometric.py          # Gera o niobio_econometric_db.sqlite (produção + 3 unidades)
niobio_final_db.sqlite              # Dados usados pela aplicação principal
niobio_econometric_db.sqlite        # Dados usados pelas versões anteriores abaixo
dashboard_final_CMOC.py             # Versão anterior: Prophet sem regressores, XGBoost avaliado na amostra de treino
dashboard_final_enterprise.py       # Versão anterior: 6 páginas, mapa logístico animado
dashboard_final_enterprise_full.py  # Versão anterior: 6 páginas sobre o niobio_final_db.sqlite
python dashboard_mission_control.py # Versão anterior: 5 páginas, sem página de logística
assets/                             # Arquivos estáticos
requirements.txt
```

## Como executar

Requisitos: Python 3.11 ou mais recente (exigido pelo NumPy 2.3 fixado no projeto).

```bash
git clone https://github.com/anielloheronville/CMOC.git
cd CMOC
python -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python generate_db_logistics.py        # opcional: gera novamente o niobio_final_db.sqlite
python dashboard_final_CMOC_ML.py      # http://127.0.0.1:8050
```

- Execute os comandos a partir da raiz do repositório, porque o caminho do banco é relativo.
- Em Linux/macOS, você pode servir a aplicação com `gunicorn dashboard_final_CMOC_ML:server`.

## Dados

**Todos os dados são sintéticos.** Todas as séries vêm dos scripts geradores deste repositório, e não de registros operacionais. Nomes e coordenadas das unidades servem apenas para posicionar os fluxos simulados no mapa.

## Limitações e próximos passos

- **Modelos ajustados a dados sintéticos.** Os custos de manutenção e variáveis são gerados como funções determinísticas das mesmas entradas operacionais que os modelos usam. Por isso, valores altos de R² validam o pipeline, e não um poder preditivo no mundo real. O R² do Prophet é calculado dentro da amostra.
- **Entradas de previsão simplificadas.** Os valores futuros dos regressores repetem o último mês observado.
- **Base de cenário inconsistente.** A curva de cenário é a receita menos os custos variáveis e de manutenção e deixa de fora os custos fixos, então não coincide com a curva de lucro base em 0 %/0 %.
- **Interface incompleta e inconsistente.** Clicar em uma rota logística abre um modal que ainda não tem conteúdo. O card de lucro do painel principal mostra "R$", embora os dados estejam em USD. A pizza de participação de mercado usa participações fixas e ignora o filtro de período.
- **Atualização lenta das páginas.** Os modelos são treinados de novo a cada mudança de filtro, e três callbacks incluem um atraso artificial de um segundo.
- **Organização do repositório.** Há cinco variantes do dashboard, um `niobio_logistics_db.sqlite` vazio e um nome de arquivo com espaço. Consolidar tudo em uma única aplicação, com módulos por página, facilitaria a manutenção.
- **Lacunas de engenharia.** Não há testes automatizados nem autenticação.

## Autor

[anielloheronville](https://github.com/anielloheronville) no GitHub

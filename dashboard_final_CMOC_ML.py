# ==============================================================================
# SCRIPT FINAL, COMPLETO E DEFINITIVO: dashboard_final_enterprise.py
#
# DESCRIÇÃO:
# Versão definitiva e consolidada do Dashboard Estratégico de Nióbio.
# Este aplicativo Dash multi-página serve como um "Digital Twin" para a
# análise da operação, integrando dados simulados de forma econométrica
# com uma interface de usuário profissional no estilo "mission control".
#
# AUTOR: Gemini
# DATA: 12 de Setembro de 2025
# CONTEXTO: Catalão, GO
# ==============================================================================

# --- 1. IMPORTAÇÕES E SETUP INICIAL ---
import pandas as pd
import sqlite3
import dash
import dash_bootstrap_components as dbc
from dash import dcc, html
from dash.dependencies import Input, Output, State
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from prophet import Prophet
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score
import xgboost as xgb
import time
import numpy as np

# --- 2. CONFIGURAÇÕES E CARREGAMENTO DE DADOS ---
app = dash.Dash(__name__, external_stylesheets=[dbc.themes.CYBORG, dbc.icons.FONT_AWESOME], suppress_callback_exceptions=True)
server = app.server # LINHA ADICIONADA PARA DEPLOY
app.title = "Niobium Strategic Intelligence"
mapbox_access_token = "pk.eyJ1IjoiYW5pZWxsb2hlcm9uIiwiYSI6ImNtZmZnY3NyODA2a2wyam90Zzc4azJqMGUifQ.g2xobEKV_qdA9OLQ7i1bQQ"
px.set_mapbox_access_token(mapbox_access_token)
PLOTLY_DARK_TEMPLATE = 'plotly_dark'

DB_FILE = 'niobio_final_db.sqlite'
try:
    conn = sqlite3.connect(DB_FILE, check_same_thread=False)
    df_base_raw = pd.read_sql_query("SELECT * FROM dados_producao", conn)
    df_loc_raw = pd.read_sql_query("SELECT * FROM locais_operacionais", conn)
    df_log_raw = pd.read_sql_query("SELECT * FROM fluxo_logistico", conn)
    conn.close()
    df_base_raw['Ano_Mes'] = pd.to_datetime(df_base_raw['Ano_Mes'])
    df_log_raw['Ano_Mes'] = pd.to_datetime(df_log_raw['Ano_Mes'])
    df_base_raw['Ano'] = df_base_raw['Ano_Mes'].dt.year
    df_base_raw['Mes'] = df_base_raw['Ano_Mes'].dt.month
    print(f"Dados de '{DB_FILE}' carregados com sucesso.")
except Exception as e:
    print(f"ERRO: Não foi possível carregar o banco de dados '{DB_FILE}'. Execute o script 'generate_db_logistics_v2.py' primeiro.")
    exit()

# --- 3. FUNÇÃO AUXILIAR PARA CRIAR DATE PICKERS ---
def create_date_picker(picker_id):
    """Cria um componente DatePickerRange padronizado e corrigido."""
    return dcc.DatePickerRange(
        id=picker_id,
        min_date_allowed=df_base_raw['Ano_Mes'].min().date(),
        max_date_allowed=df_base_raw['Ano_Mes'].max().date(),
        start_date=df_base_raw['Ano_Mes'].min().date(),
        end_date=df_base_raw['Ano_Mes'].max().date(),
        display_format='DD/MM/YYYY',
        className="w-100"
    )

# ==============================================================================
# --- 4. SEÇÃO DE DEFINIÇÃO DAS PÁGINAS (COM LAYOUT ACCORDION) ---
# ==============================================================================

def build_main_control_panel():
    return html.Div([
        html.H3("Painel de Controle Principal"),
        dbc.Accordion([
            dbc.AccordionItem(create_date_picker('date-picker-main'), title="Filtros por Período")
        ], start_collapsed=True, className="mb-4"),
        dbc.Row([
            dbc.Col(dbc.Spinner(id='card-kpi-financeiro', spinner_class_name="h-100"), width=12, lg=4),
            dbc.Col(dbc.Spinner(id='card-kpi-risco-mercado', spinner_class_name="h-100"), width=12, lg=4),
            dbc.Col(dbc.Spinner(id='card-kpi-logistica', spinner_class_name="h-100"), width=12, lg=4),
        ], className="g-4 align-items-stretch"),
        dbc.Row([
            dbc.Col(dbc.Spinner(id='card-kpi-operacional', spinner_class_name="h-100"), width=12, lg=4),
            dbc.Col(dbc.Spinner(id='card-kpi-esg', spinner_class_name="h-100"), width=12, lg=4),
            dbc.Col(dbc.Spinner(id='card-kpi-demanda', spinner_class_name="h-100"), width=12, lg=4),
        ], className="g-4 align-items-stretch mt-4")
    ])

def build_macro_page():
    return html.Div([
        html.H3("Cenário Global e Inteligência de Mercado"),
        dbc.Accordion([
            dbc.AccordionItem(create_date_picker('date-picker-macro'), title="Filtros por Período")
        ], start_collapsed=True, className="mb-4"),
        dbc.Row([
            dbc.Col(
                dbc.Card(dbc.CardBody(dbc.Spinner(dcc.Graph(id='graph-map-main', style={'height': '45vh'}))), className="h-100"),
                width=12, lg=6
            ),
            dbc.Col([
                dbc.Row(dbc.Col(dbc.Spinner(id='indicator-cards-col'))),
                dbc.Row([
                    dbc.Col(dbc.Spinner(dbc.Card(dbc.CardBody(id='kpi-production'), className="mt-4 h-100"))),
                    dbc.Col(dbc.Spinner(dbc.Card(dbc.CardBody(id='kpi-pmi'), className="mt-4 h-100"))),
                ]),
            ], width=12, lg=6),
        ], className="g-4 mb-4"),
        dbc.Row([
            dbc.Col(dbc.Card(dbc.CardBody(dbc.Spinner(dcc.Graph(id='graph-yoy', style={'height': '35vh'})))), width=12, lg=5),
            dbc.Col(dbc.Card(dbc.CardBody(dbc.Spinner(dcc.Graph(id='graph-prod-vs-pmi', style={'height': '35vh'})))), width=12, lg=4),
            dbc.Col(dbc.Card(dbc.CardBody(dbc.Spinner(dcc.Graph(id='graph-sector-demand', style={'height': '35vh'})))), width=12, lg=3),
        ], className="g-4")
    ])

def build_logistics_page():
    return html.Div([
        html.H3("Painel de Controle da Cadeia de Suprimentos"),
        dbc.Accordion([
            dbc.AccordionItem(create_date_picker('date-picker-logistics'), title="Filtros por Período")
        ], start_collapsed=True, className="mb-4"),
        dbc.Row(id='kpi-logistics-row', className="g-4 mb-4 align-items-stretch"),
        dbc.Row([
            dbc.Col(dbc.Card(dbc.CardBody(dbc.Spinner(dcc.Graph(id='graph-map-logistics', style={'height': '60vh'})))), width=12, lg=8),
            dbc.Col(dbc.Card(dbc.CardBody(dbc.Spinner(dcc.Graph(id='graph-logistics-distribution', style={'height': '60vh'})))), width=12, lg=4),
        ], className="g-4"),
        dbc.Modal([
            dbc.ModalHeader(dbc.ModalTitle(id="modal-logistics-title")),
            dbc.ModalBody(id="modal-logistics-body"),
        ], id="modal-logistics", is_open=False),
    ])

def build_finance_page():
    return html.Div([
        html.H3("Análise Financeira e Simulação de Cenários"),
        dbc.Accordion([
            dbc.AccordionItem(create_date_picker('date-picker-finance'), title="Filtros por Período")
        ], start_collapsed=True, className="mb-4"),
        dbc.Row(id='kpi-finance-row', className="g-4 mb-4 align-items-stretch"),
        dbc.Row([
            dbc.Col(
                dbc.Card([
                    dbc.CardHeader("Simulação de Cenários Interativa"),
                    dbc.CardBody([
                        dbc.Label("Variação no Custo Variável (%)"), dcc.Slider(id='slider-cost-var', min=-20, max=20, step=5, value=0, marks={i: f'{i}%' for i in range(-20, 21, 5)}),
                        dbc.Label("Variação na Receita (%)", className="mt-3"), dcc.Slider(id='slider-revenue-var', min=-20, max=20, step=5, value=0, marks={i: f'{i}%' for i in range(-20, 21, 5)}),
                        dbc.Spinner(dcc.Graph(id='graph-scenarios-finance', style={'height': '50vh'}))
                    ])
                ], className="h-100"),
                width=12, lg=7
            ),
            dbc.Col(
                dbc.Card([
                    dbc.CardHeader(html.Div(["Previsão de Lucro (Prophet) ", html.I(id="info-prophet", className="fas fa-info-circle ms-2", style={"cursor": "pointer"})])),
                    dbc.CardBody(dbc.Spinner(dcc.Graph(id='graph-forecast', style={'height': '65vh'}))),
                    dbc.Modal([dbc.ModalHeader("Sobre a Previsão com Prophet"), dbc.ModalBody("Este modelo utiliza a biblioteca Prophet para prever o lucro líquido futuro, usando drivers de mercado e operacionais (preço, demanda, custo de diesel e volume defasado).")], id="modal-prophet", is_open=False)
                ], className="h-100"),
                width=12, lg=5
            ),
        ], className="g-4 align-items-stretch")
    ])

def build_operational_page():
    return html.Div([
        html.H3("Otimização Operacional e Preditiva"),
        dbc.Accordion([
            dbc.AccordionItem(create_date_picker('date-picker-ops'), title="Filtros por Período")
        ], start_collapsed=True, className="mb-4"),
        dbc.Row(id='kpi-ops-row', className="g-4 mb-4 align-items-stretch"),
        dbc.Row([
            dbc.Col(
                dbc.Card([
                    dbc.CardHeader(html.Div(["Drivers de Custo Operacional ", html.I(id="info-drivers", className="fas fa-info-circle ms-2", style={"cursor":"pointer"})])),
                    dbc.CardBody(dbc.Spinner(dcc.Graph(id='graph-cost-drivers', style={'height': '50vh'}))),
                    dbc.Modal([dbc.ModalHeader("Sobre os Drivers de Custo"), dbc.ModalBody("Este gráfico usa um modelo RandomForest para determinar o impacto de cada variável operacional no custo variável.")], id="modal-drivers", is_open=False)
                ], className="h-100"),
                width=12, lg=6
            ),
            dbc.Col(
                dbc.Card([
                    dbc.CardHeader("Previsão de Custo de Manutenção"),
                    dbc.CardBody(dbc.Spinner(dcc.Graph(id='graph-maintenance', style={'height': '50vh'}))),
                ], className="h-100"),
                width=12, lg=6
            ),
        ], className="g-4 align-items-stretch")
    ])

def build_esg_page():
    return html.Div([
        html.H3("Sustentabilidade e ESG"),
        dbc.Accordion([
            dbc.AccordionItem(create_date_picker('date-picker-esg'), title="Filtros por Período")
        ], start_collapsed=True, className="mb-4"),
        dbc.Row(id='kpi-esg-row', className="g-4 mb-4 align-items-stretch"),
        dbc.Row([
            dbc.Col(
                dbc.Card([
                    dbc.CardHeader(html.Div(["Emissões de Carbono ", html.I(id="info-emissions", className="fas fa-info-circle ms-2", style={"cursor": "pointer"})])),
                    dbc.CardBody(dbc.Spinner(dcc.Graph(id='graph-emissions-esg', style={'height': '50vh'}))),
                    dbc.Modal([dbc.ModalHeader("Sobre as Emissões"), dbc.ModalBody("Este gráfico mostra as emissões mensais de CO2 da operação.")], id="modal-emissions", is_open=False)
                ], className="h-100"),
                width=12, lg=7
            ),
            dbc.Col(
                dbc.Card([
                    dbc.CardHeader("Tendências de KPIs de Eficiência"),
                    dbc.CardBody([
                        dbc.RadioItems(id='kpi-selector-esg', options=[{'label': 'Água', 'value': 'agua'}, {'label': 'Reciclagem', 'value': 'reciclagem'}], value='agua', inline=True, className="mb-3"),
                        dbc.Spinner(dcc.Graph(id='graph-kpi-trends-esg', style={'height': '43vh'}))
                    ])
                ], className="h-100"),
                width=12, lg=5
            ),
        ], className="g-4 align-items-stretch")
    ])

def build_market_page():
    return html.Div([
        html.H3("Análise de Demanda de Mercado"),
        dbc.Accordion([
            dbc.AccordionItem(create_date_picker('date-picker-market'), title="Filtros por Período")
        ], start_collapsed=True, className="mb-4"),
        dbc.Row([
            dbc.Col(
                dbc.Card([
                    dbc.CardHeader("Participação de Mercado (Market Share)"),
                    dbc.CardBody(dbc.Spinner(dcc.Graph(id='graph-market-share-pie', style={'height': '50vh'})))
                ], className="h-100"),
                width=12, lg=4
            ),
            dbc.Col(
                dbc.Card([
                    dbc.CardHeader("Evolução da Demanda Setorial"),
                    dbc.CardBody(dbc.Spinner(dcc.Graph(id='graph-market-demand-series', style={'height': '50vh'})))
                ], className="h-100"),
                width=12, lg=8
            ),
        ], className="g-4 align-items-stretch")
    ])

# ==============================================================================
# --- 5. LAYOUT PRINCIPAL E CALLBACKS ---
# ==============================================================================
sidebar = html.Div([
    html.H2("Strategic Intelligence", className="display-6"),
    html.P("CMOC Nióbio - Catalão/GO", className="text-warning fs-5"),
    html.Hr(),
    dbc.Nav([
        dbc.NavLink([html.I(className="fas fa-home me-2"), "Painel Principal"], href="/", active="exact"),
        dbc.NavLink([html.I(className="fas fa-globe-americas me-2"), "Cenário Global"], href="/global", active="exact"),
        dbc.NavLink([html.I(className="fas fa-truck me-2"), "Logística"], href="/logistica", active="exact"),
        dbc.NavLink([html.I(className="fas fa-dollar-sign me-2"), "Análise Financeira"], href="/financeiro", active="exact"),
        dbc.NavLink([html.I(className="fas fa-cogs me-2"), "Otimização Operacional"], href="/operacional", active="exact"),
        dbc.NavLink([html.I(className="fas fa-leaf me-2"), "Sustentabilidade (ESG)"], href="/esg", active="exact"),
        dbc.NavLink([html.I(className="fas fa-chart-pie me-2"), "Demanda de Mercado"], href="/mercado", active="exact"),
    ], vertical=True, pills=True),
], className="p-4", style={"position": "fixed", "top": 0, "left": 0, "bottom": 0, "width": "22rem", "background-color": "#222"})

content = html.Div(id="page-content", style={"margin-left": "24rem", "margin-right": "2rem", "padding": "2rem 1rem"})
app.layout = html.Div([dcc.Location(id="url"), sidebar, content])

# --- Função Auxiliar para Filtragem de Datas ---
def filter_df_by_date(df, start_date, end_date):
    """Função auxiliar para filtrar DataFrames por data de forma robusta."""
    start = pd.to_datetime(start_date)
    end = pd.to_datetime(end_date)
    return df[(df['Ano_Mes'] >= start) & (df['Ano_Mes'] <= end)].copy()

# --- Callback de Roteamento ---
@app.callback(Output("page-content", "children"), Input("url", "pathname"))
def render_page_content(pathname):
    if pathname == "/": return build_main_control_panel()
    elif pathname == "/global": return build_macro_page()
    elif pathname == "/logistica": return build_logistics_page()
    elif pathname == "/financeiro": return build_finance_page()
    elif pathname == "/operacional": return build_operational_page()
    elif pathname == "/esg": return build_esg_page()
    elif pathname == "/mercado": return build_market_page()
    return html.Div(html.H1("404: Not found"))

# --- Callbacks de Atualização de Páginas ---

@app.callback(
    [Output('card-kpi-financeiro', 'children'), Output('card-kpi-risco-mercado', 'children'), Output('card-kpi-logistica', 'children'),
     Output('card-kpi-operacional', 'children'), Output('card-kpi-esg', 'children'), Output('card-kpi-demanda', 'children')],
    Input('date-picker-main', 'start_date'), Input('date-picker-main', 'end_date')
)
def update_main_control_panel(start_date, end_date):
    time.sleep(1)
    dff_prod = filter_df_by_date(df_base_raw, start_date, end_date)
    dff_log = filter_df_by_date(df_log_raw, start_date, end_date)
    if dff_prod.empty: return [dbc.Card(dbc.CardBody("Sem dados"), className="h-100")]*6

    lucro_total = dff_prod['Lucro_Liquido_USD'].sum(); fig_fin = go.Figure(go.Scatter(x=dff_prod['Ano_Mes'], y=dff_prod['Lucro_Liquido_USD'].cumsum(), mode='lines', fill='tozeroy')); fig_fin.update_layout(template=PLOTLY_DARK_TEMPLATE, height=150, margin=dict(t=5,b=5,l=5,r=5))
    card_fin = dbc.Card([dbc.CardHeader("Análise Financeira"), dbc.CardBody([html.H4(f"R$ {lucro_total/1e6:.2f} M", className="card-title"), html.P("Lucro Líquido Acumulado", className="card-text small"), dcc.Graph(figure=fig_fin, config={'displayModeBar': False})]), dbc.CardFooter(dbc.Button("Ver Análise Detalhada", color="primary", href="/financeiro", outline=True, size="sm", className="w-100"))], className="h-100")
    preco_medio = dff_prod['Preco_Niobio_Spot_USD_ton'].mean(); fig_risk = go.Figure(go.Scatter(x=dff_prod['Ano_Mes'], y=dff_prod['Preco_Niobio_Spot_USD_ton'], mode='lines', line=dict(color='red'))); fig_risk.update_layout(template=PLOTLY_DARK_TEMPLATE, height=150, margin=dict(t=5,b=5,l=5,r=5))
    card_risk = dbc.Card([dbc.CardHeader("Risco & Mercado"), dbc.CardBody([html.H4(f"$ {preco_medio/1e3:.2f}k /ton", className="card-title"), html.P("Preço Médio Spot", className="card-text small"), dcc.Graph(figure=fig_risk, config={'displayModeBar': False})]), dbc.CardFooter(dbc.Button("Ver Análise Detalhada", color="primary", href="/global", outline=True, size="sm", className="w-100"))], className="h-100")
    vol_total = dff_log['Volume_ton'].sum(); fig_log = go.Figure(go.Pie(labels=dff_log['Tipo_Fluxo'], values=dff_log['Volume_ton'], hole=0.5)); fig_log.update_layout(template=PLOTLY_DARK_TEMPLATE, height=150, margin=dict(t=5,b=5,l=5,r=5), showlegend=False)
    card_log = dbc.Card([dbc.CardHeader("Logística"), dbc.CardBody([html.H4(f"{vol_total/1e3:.1f}k Ton", className="card-title"), html.P("Volume Distribuído", className="card-text small"), dcc.Graph(figure=fig_log, config={'displayModeBar': False})]), dbc.CardFooter(dbc.Button("Ver Análise Detalhada", color="primary", href="/logistica", outline=True, size="sm", className="w-100"))], className="h-100")
    ore_moved = dff_prod['Massa_Minerio_Movimentada_toneladas'].sum(); fig_op = go.Figure(go.Bar(x=dff_prod['Ano_Mes'], y=dff_prod['Massa_Minerio_Movimentada_toneladas'])); fig_op.update_layout(template=PLOTLY_DARK_TEMPLATE, height=150, margin=dict(t=5,b=5,l=5,r=5))
    card_op = dbc.Card([dbc.CardHeader("Eficiência Operacional"), dbc.CardBody([html.H4(f"{ore_moved/1e6:.2f} M Ton", className="card-title"), html.P("Minério Movimentado", className="card-text small"), dcc.Graph(figure=fig_op, config={'displayModeBar': False})]), dbc.CardFooter(dbc.Button("Ver Análise Detalhada", color="primary", href="/operacional", outline=True, size="sm", className="w-100"))], className="h-100")
    avg_renewable = dff_prod['Energia_Renovavel_pct'].mean(); fig_esg = go.Figure(go.Indicator(mode = "gauge+number", value = avg_renewable * 100, gauge = {'axis': {'range': [None, 100]}, 'bar': {'color': "green"}})); fig_esg.update_layout(template=PLOTLY_DARK_TEMPLATE, height=120, margin=dict(t=20, b=20, l=30, r=30))
    card_esg = dbc.Card([dbc.CardHeader("Sustentabilidade (ESG)"), dbc.CardBody([html.H4(f"{avg_renewable:.1%}", className="card-title"), html.P("% Médio de Energia Renovável", className="card-text small"), dcc.Graph(figure=fig_esg, config={'displayModeBar': False})]), dbc.CardFooter(dbc.Button("Ver Análise Detalhada", color="primary", href="/esg", outline=True, size="sm", className="w-100"))], className="h-100")
    total_demand = dff_prod['Demanda_Global_toneladas'].sum(); demand_cols = [col for col in dff_prod.columns if col.startswith('Demanda_') and 'Global' not in col]; sector_demand = dff_prod[demand_cols].sum(); fig_dem = go.Figure(go.Bar(x=sector_demand.index.str.replace('Demanda_', '').str.replace('_ton', ''), y=sector_demand.values)); fig_dem.update_layout(template=PLOTLY_DARK_TEMPLATE, height=150, margin=dict(t=5,b=5,l=5,r=5))
    card_dem = dbc.Card([dbc.CardHeader("Demanda de Mercado"), dbc.CardBody([html.H4(f"{total_demand/1e3:.1f}k Ton", className="card-title"), html.P("Demanda Global Total", className="card-text small"), dcc.Graph(figure=fig_dem, config={'displayModeBar': False})]), dbc.CardFooter(dbc.Button("Ver Análise Detalhada", color="primary", href="/mercado", outline=True, size="sm", className="w-100"))], className="h-100")
    return card_fin, card_risk, card_log, card_op, card_esg, card_dem

@app.callback(
    [Output('graph-map-main', 'figure'), Output('indicator-cards-col', 'children'), Output('kpi-production', 'children'),
     Output('kpi-pmi', 'children'), Output('graph-yoy', 'figure'), Output('graph-prod-vs-pmi', 'figure'),
     Output('graph-sector-demand', 'figure')],
    Input('date-picker-macro', 'start_date'), Input('date-picker-macro', 'end_date')
)
def update_macro_page(start_date, end_date):
    time.sleep(1); dff = filter_df_by_date(df_base_raw, start_date, end_date)
    if dff.empty: empty_fig = go.Figure().update_layout(template=PLOTLY_DARK_TEMPLATE, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)'); return empty_fig, [], [], [], empty_fig, empty_fig, empty_fig
    fig_map = px.scatter_mapbox(df_loc_raw[df_loc_raw['Tipo'] != 'Cliente Interno'], lat="Latitude", lon="Longitude", color="Tipo", hover_name="Nome", zoom=4.5, center={"lat": -19.5, "lon": -47.0}); fig_map.update_layout(mapbox_style="dark", template=PLOTLY_DARK_TEMPLATE, margin={"r":0,"t":0,"l":0,"b":0})
    pmi_mean, pmi_min, pmi_max = dff['PMI_Global'].mean(), dff['PMI_Global'].min(), dff['PMI_Global'].max(); niobium_mean, niobium_min, niobium_max = dff['Preco_Niobio_Spot_USD_ton'].mean(), dff['Preco_Niobio_Spot_USD_ton'].min(), dff['Preco_Niobio_Spot_USD_ton'].max(); diesel_mean, diesel_min, diesel_max = dff['Preco_Diesel_USD_L'].mean(), dff['Preco_Diesel_USD_L'].min(), dff['Preco_Diesel_USD_L'].max()
    indicator_cards = dbc.CardGroup([dbc.Card(dbc.CardBody([html.H5("PMI Global"), html.P(f"{pmi_mean:.1f}", className="display-5"), html.P(f"Min: {pmi_min:.1f} | Max: {pmi_max:.1f}", className="small")])), dbc.Card(dbc.CardBody([html.H5("Preço Nióbio"), html.P(f"${niobium_mean/1e3:.1f}k", className="display-5"), html.P(f"Min: ${niobium_min/1e3:.1f}k | Max: ${niobium_max/1e3:.1f}k", className="small")])), dbc.Card(dbc.CardBody([html.H5("Preço Diesel"), html.P(f"${diesel_mean:.2f}", className="display-5"), html.P(f"Min: ${diesel_min:.2f} | Max: ${diesel_max:.2f}", className="small")]))])
    total_production, avg_pmi_kpi = dff['Producao_Niobio_toneladas'].sum(), dff['PMI_Global'].mean()
    kpi_prod_comp = [html.H5("Produção Total"), html.P(f"{total_production/1e3:.1f}k", className="display-4 text-warning"), html.P("toneladas no período")]; kpi_pmi_comp = [html.H5("PMI Médio Global"), html.P(f"{avg_pmi_kpi:.1f}", className=f"display-4 {'text-success' if avg_pmi_kpi >= 50 else 'text-danger'}"), html.P("pontos no período")]
    df_yoy = dff.pivot_table(index='Mes', columns='Ano', values='Demanda_Global_toneladas'); fig_yoy = px.line(df_yoy, y=df_yoy.columns, title=f"Demanda Global Ano a Ano ({pd.to_datetime(start_date).year}-{pd.to_datetime(end_date).year})"); fig_yoy.update_layout(template=PLOTLY_DARK_TEMPLATE, margin=dict(t=40), legend_title_text='Ano')
    fig_prod_pmi = make_subplots(specs=[[{"secondary_y": True}]]); fig_prod_pmi.add_trace(go.Bar(x=dff['Ano_Mes'], y=dff['Producao_Niobio_toneladas'], name='Produção'), secondary_y=False); fig_prod_pmi.add_trace(go.Scatter(x=dff['Ano_Mes'], y=dff['PMI_Global'], name='PMI Global', line=dict(color='cyan')), secondary_y=True); fig_prod_pmi.update_layout(title="Produção Mensal vs. PMI", template=PLOTLY_DARK_TEMPLATE, margin=dict(t=40))
    demand_cols = [col for col in dff.columns if col.startswith('Demanda_') and col.endswith('_ton') and 'Global' not in col]; sector_demand = dff[demand_cols].sum().sort_values(ascending=True); sector_demand.index = sector_demand.index.str.replace('Demanda_', '').str.replace('_ton', ''); fig_sector = px.bar(sector_demand, x=sector_demand.values, y=sector_demand.index, orientation='h', title="Demanda Total por Setor"); fig_sector.update_layout(template=PLOTLY_DARK_TEMPLATE, margin=dict(t=40), xaxis_title="Toneladas", yaxis_title=None)
    return fig_map, indicator_cards, kpi_prod_comp, kpi_pmi_comp, fig_yoy, fig_prod_pmi, fig_sector

@app.callback(
    [Output('kpi-logistics-row', 'children'), Output('graph-map-logistics', 'figure'), Output('graph-logistics-distribution', 'figure')],
    Input('date-picker-logistics', 'start_date'), Input('date-picker-logistics', 'end_date')
)
def update_logistics_page(start_date, end_date):
    time.sleep(1); dff_log = filter_df_by_date(df_log_raw, start_date, end_date)
    if dff_log.empty: return [], go.Figure(), go.Figure()
    vol_export, vol_interno = dff_log[dff_log['Tipo_Fluxo'] == 'Exportação']['Volume_ton'].sum(), dff_log[dff_log['Tipo_Fluxo'] == 'Mercado Interno']['Volume_ton'].sum()
    kpi_cards = [
        dbc.Col(dbc.Card(dbc.CardBody([html.H5("Volume Exportação"), html.P(f"{vol_export/1e3:.1f} k Ton", className="display-5 text-warning")]), className="h-100")),
        dbc.Col(dbc.Card(dbc.CardBody([html.H5("Volume Mercado Interno"), html.P(f"{vol_interno/1e3:.1f} k Ton", className="display-5 text-info")]), className="h-100")),
    ]
    fig_map = go.Figure(); fig_map.add_trace(go.Scattermapbox(mode="markers", lon=df_loc_raw['Longitude'], lat=df_loc_raw['Latitude'], marker={'size': df_loc_raw['Tipo'].apply(lambda x: 15 if x in ['Planta Química', 'Complexo Portuário'] else 10), 'allowoverlap': True}, text=df_loc_raw['Nome'], hoverinfo="text"))
    origem = df_loc_raw[df_loc_raw['Nome'] == 'Planta Química Ouvidor'].iloc[0]; routes = dff_log.groupby('Destino')['Volume_ton'].sum().reset_index(); max_volume_route = routes['Volume_ton'].max() if not routes.empty else 1
    for _, route in routes.iterrows():
        destino_info = df_loc_raw[df_loc_raw['Nome'] == route['Destino']]
        if destino_info.empty: continue
        destino = destino_info.iloc[0]; line_width = max(1.5, 8 * (route['Volume_ton'] / max_volume_route)); color = "cyan" if destino['Tipo'] == 'Complexo Portuário' else "magenta"
        fig_map.add_trace(go.Scattermapbox(mode="lines", lon=[origem['Longitude'], destino['Longitude']], lat=[origem['Latitude'], destino['Latitude']], line=dict(width=line_width, color=color), opacity=0.8, hoverinfo='none', customdata=[route['Destino']]))
    fig_map.update_layout(mapbox_style="dark", template=PLOTLY_DARK_TEMPLATE, margin={"r":0,"t":40,"l":0,"b":0}, title="Rede de Distribuição (Clique em uma Rota)", showlegend=False, mapbox_accesstoken=mapbox_access_token, mapbox=dict(center=dict(lat=-20.5, lon=-48), zoom=5))
    dist_data = dff_log.groupby('Destino')['Volume_ton'].sum().sort_values(ascending=False); fig_dist = px.bar(dist_data, x=dist_data.values, y=dist_data.index, orientation='h', title="Volume Total por Destino"); fig_dist.update_layout(template=PLOTLY_DARK_TEMPLATE, margin=dict(t=40), xaxis_title="Toneladas", yaxis_title=None)
    return kpi_cards, fig_map, fig_dist

@app.callback(
    [Output('kpi-finance-row', 'children'), Output('graph-scenarios-finance', 'figure'), Output('graph-forecast', 'figure')],
    [Input('date-picker-finance', 'start_date'), Input('date-picker-finance', 'end_date'), Input('slider-cost-var', 'value'), Input('slider-revenue-var', 'value')]
)
def update_finance_page(start_date, end_date, cost_variation, revenue_variation):
    dff = filter_df_by_date(df_base_raw, start_date, end_date)
    dff['Producao_Niobio_toneladas_lag1'] = dff['Producao_Niobio_toneladas'].shift(1)
    dff.dropna(inplace=True)
    if dff.empty: return [], go.Figure(), go.Figure()
    lucro_total = dff['Lucro_Liquido_USD'].sum(); receita_media = dff['Receita_Total_USD'].mean()
    kpi_cards = [
        dbc.Col(dbc.Card(dbc.CardBody([html.H4("Lucro Total"), html.P(f"${lucro_total/1e6:.2f} M")]), className="h-100")),
        dbc.Col(dbc.Card(dbc.CardBody([html.H4("Receita Média Mensal"), html.P(f"${receita_media/1e6:.2f} M")]), className="h-100"))
    ]
    dff['Custo_Total_Base'] = dff['Custo_Operacional_Variavel_USD'] + dff['Custo_Manutencao_USD']
    dff['Receita_Simulada'] = dff['Receita_Total_USD'] * (1 + revenue_variation / 100)
    dff['Custo_Total_Simulado'] = dff['Custo_Total_Base'] * (1 + cost_variation / 100)
    dff['Lucro_Simulado'] = dff['Receita_Simulada'] - dff['Custo_Total_Simulado']
    fig_scenarios = go.Figure(); fig_scenarios.add_trace(go.Scatter(x=dff['Ano_Mes'], y=dff['Lucro_Liquido_USD'].cumsum(), name='Lucro Acumulado Base')); fig_scenarios.add_trace(go.Scatter(x=dff['Ano_Mes'], y=dff['Lucro_Simulado'].cumsum(), name='Lucro Acumulado Simulado', line=dict(dash='dot', color='red', width=4))); fig_scenarios.update_layout(title='Simulação de Lucro Acumulado', template=PLOTLY_DARK_TEMPLATE, margin=dict(t=40), legend=dict(x=0.01, y=0.98))
    if len(dff) < 24: fig_forecast = go.Figure().update_layout(title="Dados insuficientes para previsão", template=PLOTLY_DARK_TEMPLATE)
    else:
        regressors = ['Preco_Niobio_Spot_USD_ton', 'PMI_Global', 'Preco_Diesel_USD_L', 'Producao_Niobio_toneladas_lag1']
        df_prophet = dff[['Ano_Mes', 'Lucro_Liquido_USD'] + regressors].rename(columns={'Ano_Mes': 'ds', 'Lucro_Liquido_USD': 'y'})
        model = Prophet(); [model.add_regressor(reg) for reg in regressors]; model.fit(df_prophet)
        future = model.make_future_dataframe(periods=12, freq='MS'); future = pd.merge(future, df_prophet[['ds'] + regressors], on='ds', how='left'); future[regressors] = future[regressors].fillna(method='ffill')
        forecast = model.predict(future); forecast_in_sample = forecast[forecast['ds'].isin(df_prophet['ds'])]; r2_in_sample = r2_score(df_prophet['y'], forecast_in_sample['yhat'])
        fig_forecast = go.Figure(); fig_forecast.add_trace(go.Scatter(x=forecast['ds'], y=forecast['yhat_upper'], fill=None, mode='lines', line_color='rgba(255,255,255,0.2)', name='Intervalo Superior')); fig_forecast.add_trace(go.Scatter(x=forecast['ds'], y=forecast['yhat_lower'], fill='tonexty', mode='lines', line_color='rgba(255,255,255,0.2)', name='Intervalo Inferior')); fig_forecast.add_trace(go.Scatter(x=df_prophet['ds'], y=df_prophet['y'], mode='markers', name='Real')); fig_forecast.add_trace(go.Scatter(x=forecast['ds'], y=forecast['yhat'], mode='lines', name='Previsão', line=dict(color='yellow'))); fig_forecast.update_layout(title=f"Previsão de Lucro (R² In-Sample: {r2_in_sample:.2f})", template=PLOTLY_DARK_TEMPLATE, margin=dict(t=40))
    return kpi_cards, fig_scenarios, fig_forecast

@app.callback(
    [Output('kpi-ops-row', 'children'), Output('graph-cost-drivers', 'figure'), Output('graph-maintenance', 'figure')],
    Input('date-picker-ops', 'start_date'), Input('date-picker-ops', 'end_date')
)
def update_operational_page(start_date, end_date):
    dff = filter_df_by_date(df_base_raw, start_date, end_date)
    if dff.empty: return [], go.Figure(), go.Figure()
    ore_moved = dff['Massa_Minerio_Movimentada_toneladas'].sum(); avg_concentration = dff['Concentracao_Niobio_pct'].mean()
    kpi_cards = [
        dbc.Col(dbc.Card(dbc.CardBody([html.H4("Total de Minério Movido"), html.P(f"{ore_moved/1e6:.2f} M Ton")]), className="h-100")),
        dbc.Col(dbc.Card(dbc.CardBody([html.H4("Concentração Média"), html.P(f"{avg_concentration:.4f}%")]), className="h-100"))
    ]
    features_c = ['Massa_Minerio_Movimentada_toneladas', 'Horas_Operacao_Escavadeiras', 'Kilometragem_Caminhoes_km', 'Consumo_Diesel_litros']; target_c = 'Custo_Operacional_Variavel_USD'
    model_rf = RandomForestRegressor(n_estimators=100, random_state=42).fit(dff[features_c], dff[target_c]); importance_df = pd.DataFrame({'Feature': features_c, 'Importance': model_rf.feature_importances_}).sort_values('Importance')
    fig_drivers = px.bar(importance_df, x='Importance', y='Feature', orientation='h'); fig_drivers.update_layout(title="Importância das Variáveis", template=PLOTLY_DARK_TEMPLATE, margin=dict(t=40))
    dff_maint = dff.copy(); dff_maint['KM_Anterior'] = dff_maint['Kilometragem_Caminhoes_km'].shift(1); dff_maint.dropna(subset=['KM_Anterior'], inplace=True)
    dff_maint['Ano'] = dff_maint['Ano_Mes'].dt.year; dff_maint['Mes'] = dff_maint['Ano_Mes'].dt.month
    features_m = ['Kilometragem_Caminhoes_km', 'KM_Anterior', 'Horas_Operacao_Escavadeiras', 'Massa_Minerio_Movimentada_toneladas', 'Ano', 'Mes']
    target_m = 'Custo_Manutencao_USD'
    if len(dff_maint) > 10:
        split_index = int(len(dff_maint) * 0.8); train_df = dff_maint.iloc[:split_index]; test_df = dff_maint.iloc[split_index:]
        X_train, y_train = train_df[features_m], train_df[target_m]
        X_test, y_test = test_df[features_m], test_df[target_m]
        model_xgb = xgb.XGBRegressor(objective='reg:squarederror', n_estimators=100, max_depth=4, learning_rate=0.05, reg_alpha=0.1, random_state=42).fit(X_train, y_train)
        dff_maint['Custo_Previsto'] = model_xgb.predict(dff_maint[features_m])
        test_predictions = model_xgb.predict(X_test); r2_test = r2_score(y_test, test_predictions)
        fig_maint = go.Figure(); fig_maint.add_trace(go.Scatter(x=dff_maint['Ano_Mes'], y=dff_maint[target_m], name='Custo Real', line=dict(color='blue'))); fig_maint.add_trace(go.Scatter(x=dff_maint['Ano_Mes'], y=dff_maint['Custo_Previsto'], name='Custo Previsto', line=dict(dash='dot', color='red')))
        fig_maint.add_vline(x=test_df['Ano_Mes'].iloc[0], line_width=2, line_dash="dash", line_color="grey"); fig_maint.add_annotation(x=test_df['Ano_Mes'].iloc[0], y=dff_maint[target_m].max(), text="Dados de Teste", showarrow=False, xshift=60)
        fig_maint.update_layout(title=f"Custo Real vs. Previsto (R² de Teste: {r2_test:.2f})", template=PLOTLY_DARK_TEMPLATE, margin=dict(t=40))
    else:
        fig_maint = go.Figure().update_layout(title="Custo Real vs. Previsto (Dados insuficientes)", template=PLOTLY_DARK_TEMPLATE, margin=dict(t=40))
    return kpi_cards, fig_drivers, fig_maint

@app.callback(
    [Output('kpi-esg-row', 'children'), Output('graph-emissions-esg', 'figure'), Output('graph-kpi-trends-esg', 'figure')],
    [Input('date-picker-esg', 'start_date'), Input('date-picker-esg', 'end_date'), Input('kpi-selector-esg', 'value')]
)
def update_esg_page(start_date, end_date, selected_kpi):
    dff = filter_df_by_date(df_base_raw, start_date, end_date)
    if dff.empty: return [], go.Figure(), go.Figure()
    total_emissions, avg_renewable = dff['Emissoes_Carbono_toneladas_CO2'].sum(), dff['Energia_Renovavel_pct'].mean()
    kpi_cards = [
        dbc.Col(dbc.Card(dbc.CardBody([html.H4("Emissões Totais"), html.P(f"{total_emissions/1e3:.2f} mil tCO2")]), className="h-100")),
        dbc.Col(dbc.Card(dbc.CardBody([html.H4("Renovável Média"), html.P(f"{avg_renewable:.2%}")]), className="h-100"))
    ]
    fig_emissions = go.Figure(); fig_emissions.add_trace(go.Scatter(x=dff['Ano_Mes'], y=dff['Emissoes_Carbono_toneladas_CO2'], name='Emissões', fill='tozeroy', mode='none')); fig_emissions.update_layout(title="Emissões Mensais (tCO2)", template=PLOTLY_DARK_TEMPLATE, margin=dict(t=40))
    if selected_kpi == 'agua': dff['KPI'] = dff['Agua_Nova_m3'] / dff['Producao_Niobio_toneladas']; title_kpi = 'Eficiência Hídrica (m³ Água / ton Nióbio)'
    else: dff['KPI'] = dff['Residuos_Reciclados_pct']; title_kpi = 'Taxa de Reciclagem de Resíduos'
    fig_kpi = go.Figure(); fig_kpi.add_trace(go.Scatter(x=dff['Ano_Mes'], y=dff['KPI'], mode='lines', name='Mensal', line=dict(color='grey'))); fig_kpi.add_trace(go.Scatter(x=dff['Ano_Mes'], y=dff['KPI'].rolling(12).mean(), mode='lines', name='Média Móvel', line=dict(color='cyan', width=3))); fig_kpi.update_layout(title=title_kpi, template=PLOTLY_DARK_TEMPLATE, margin=dict(t=40))
    return kpi_cards, fig_emissions, fig_kpi

@app.callback(
    [Output('graph-market-share-pie', 'figure'), Output('graph-market-demand-series', 'figure')],
    Input('date-picker-market', 'start_date'), Input('date-picker-market', 'end_date')
)
def update_market_page(start_date, end_date):
    dff = filter_df_by_date(df_base_raw, start_date, end_date)
    market_data = {'Setor': ['Construção Civil', 'Óleo e Gás', 'Automotivo', 'Aço Inoxidável', 'Química e Outras'], 'Participacao (%)': [34, 32, 20, 9, 5]};
    fig_pie = px.pie(pd.DataFrame(market_data), names='Setor', values='Participacao (%)', title='Market Share', hole=0.3);
    fig_pie.update_layout(legend_title_text='Setores', template=PLOTLY_DARK_TEMPLATE, margin=dict(t=40))
    if not dff.empty:
        demand_cols = [col for col in dff.columns if col.startswith('Demanda_') and col.endswith('_ton') and 'Global' not in col];
        fig_area = go.Figure()
        for col in demand_cols:
            fig_area.add_trace(go.Scatter(x=dff['Ano_Mes'], y=dff[col], name=col.replace('Demanda_', '').replace('_ton', ''), mode='lines', stackgroup='one'))
        fig_area.update_layout(title=f"Demanda Mensal por Setor ({pd.to_datetime(start_date).year}-{pd.to_datetime(end_date).year})", template=PLOTLY_DARK_TEMPLATE, margin=dict(t=40))
    else:
        fig_area = go.Figure().update_layout(title="Demanda Mensal por Setor (Dados insuficientes)", template=PLOTLY_DARK_TEMPLATE)
    return fig_pie, fig_area

# --- Callbacks de Interatividade dos Modais ---
@app.callback(
    Output("modal-logistics", "is_open"),
    Input('graph-map-logistics', 'clickData'),
    State("modal-logistics", "is_open")
)
def toggle_logistics_modal(clickData, is_open):
    if clickData:
        return not is_open
    return is_open

@app.callback(Output("modal-prophet", "is_open"), Input("info-prophet", "n_clicks"), State("modal-prophet", "is_open"))
def toggle_prophet_modal(n, is_open):
    if n:
        return not is_open
    return is_open

@app.callback(Output("modal-drivers", "is_open"), Input("info-drivers", "n_clicks"), State("modal-drivers", "is_open"))
def toggle_drivers_modal(n, is_open):
    if n:
        return not is_open
    return is_open

@app.callback(Output("modal-emissions", "is_open"), Input("info-emissions", "n_clicks"), State("modal-emissions", "is_open"))
def toggle_emissions_modal(n, is_open):
    if n:
        return not is_open
    return is_open

# ==============================================================================
# --- EXECUÇÃO DO SERVIDOR ---
# ==============================================================================
if __name__ == '__main__':
    app.run(debug=True)

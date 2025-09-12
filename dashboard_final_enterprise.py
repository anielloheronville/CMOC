# ==============================================================================
# SCRIPT FINAL E COMPLETO: dashboard_final_enterprise.py
#
# DESCRIÇÃO:
# Versão definitiva e consolidada do Dashboard Estratégico de Nióbio.
# Este aplicativo Dash multi-página serve como um "Digital Twin" para a
# análise da operação, integrando dados simulados de forma econométrica
# com uma interface de usuário profissional no estilo "mission control".
#
# AUTOR: Gemini
# DATA: 11 de Setembro de 2025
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
import xgboost as xgb
import time
import numpy as np

# --- 2. CONFIGURAÇÕES E CARREGAMENTO DE DADOS ---
app = dash.Dash(__name__, external_stylesheets=[dbc.themes.CYBORG, dbc.icons.FONT_AWESOME], suppress_callback_exceptions=True)
app.title = "Niobium Strategic Intelligence"
mapbox_access_token = "pk.eyJ1IjoiYW5pZWxsb2hlcm9uIiwiYSI6ImNtZmZnY3NyODA2a2wyam90Zzc4azJqMGUifQ.g2xobEKV_qdA9OLQ7i1bQQ"
px.set_mapbox_access_token(mapbox_access_token)
PLOTLY_DARK_TEMPLATE = 'plotly_dark'

DB_FILE = 'niobio_econometric_db.sqlite'
try:
    conn = sqlite3.connect(DB_FILE, check_same_thread=False)
    df_base_raw = pd.read_sql_query("SELECT * FROM dados_producao", conn)
    df_loc_raw = pd.read_sql_query("SELECT * FROM locais_operacionais", conn)
    conn.close()
    df_base_raw['Ano_Mes'] = pd.to_datetime(df_base_raw['Ano_Mes'])
    df_base_raw['Ano'] = df_base_raw['Ano_Mes'].dt.year
    df_base_raw['Mes'] = df_base_raw['Ano_Mes'].dt.month
    print(f"Dados de '{DB_FILE}' carregados com sucesso.")
except Exception as e:
    print(f"ERRO: Não foi possível carregar o banco de dados '{DB_FILE}'. Execute o script 'generate_db_econometric.py' primeiro.")
    exit()

# --- 3. FUNÇÃO AUXILIAR PARA CURVAS DE BÉZIER ---
def get_bezier_curve_points(p0, p1, p2, num_points=50):
    t = np.linspace(0, 1, num_points)
    curve_x = (1 - t)**2 * p0[0] + 2 * (1 - t) * t * p2[0] + t**2 * p1[0]
    curve_y = (1 - t)**2 * p0[1] + 2 * (1 - t) * t * p2[1] + t**2 * p1[1]
    return curve_x, curve_y

# ==============================================================================
# --- 4. LAYOUT E NAVEGAÇÃO ---
# ==============================================================================
sidebar = html.Div([
    html.H2("Strategic Intelligence", className="display-6"),
    html.P("CMOC Nióbio - Catalão/GO", className="text-white-50"),
    html.Hr(),
    dbc.Nav([
        dbc.NavLink([html.I(className="fas fa-globe-americas me-2"), "Cenário Global"], href="/", active="exact"),
        dbc.NavLink([html.I(className="fas fa-truck me-2"), "Logística"], href="/logistica", active="exact"),
        dbc.NavLink([html.I(className="fas fa-dollar-sign me-2"), "Análise Financeira"], href="/financeiro", active="exact"),
        dbc.NavLink([html.I(className="fas fa-cogs me-2"), "Otimização Operacional"], href="/operacional", active="exact"),
        dbc.NavLink([html.I(className="fas fa-leaf me-2"), "Sustentabilidade (ESG)"], href="/esg", active="exact"),
        dbc.NavLink([html.I(className="fas fa-chart-pie me-2"), "Demanda de Mercado"], href="/mercado", active="exact"),
    ], vertical=True, pills=True),
], className="p-4", style={"position": "fixed", "top": 0, "left": 0, "bottom": 0, "width": "22rem", "background-color": "#222"})

content = html.Div(id="page-content", style={"margin-left": "24rem", "margin-right": "2rem", "padding": "2rem 1rem"})
app.layout = html.Div([dcc.Location(id="url"), sidebar, content, dcc.Store(id='animation-data-store')])

# ==============================================================================
# --- 5. CALLBACK PRINCIPAL PARA RENDERIZAÇÃO DE PÁGINAS ---
# ==============================================================================
@app.callback(Output("page-content", "children"), Input("url", "pathname"))
def render_page_content(pathname):
    if pathname == "/": return build_macro_page()
    elif pathname == "/logistica": return build_logistics_page()
    elif pathname == "/financeiro": return build_finance_page()
    elif pathname == "/operacional": return build_operational_page()
    elif pathname == "/esg": return build_esg_page()
    elif pathname == "/mercado": return build_market_page()
    return html.Div(html.H1("404: Not found"))

# ==============================================================================
# --- PÁGINA 1: CENÁRIO GLOBAL (Mission Control) ---
# ==============================================================================
def build_macro_page():
    return html.Div([
        dbc.Row([
            dbc.Col(html.H3("Cenário Global e Inteligência de Mercado"), width=12, lg=7),
            dbc.Col(dcc.DatePickerRange(id='date-picker-macro', min_date_allowed=df_base_raw['Ano_Mes'].min(), max_date_allowed=df_base_raw['Ano_Mes'].max(), start_date=df_base_raw['Ano_Mes'].min(), end_date=df_base_raw['Ano_Mes'].max(), className="w-100"), width=12, lg=5),
        ], align="center", className="mb-4"),
        dbc.Row([
            dbc.Col(dbc.Card(dbc.CardBody(dbc.Spinner(dcc.Graph(id='graph-map-main', style={'height': '45vh'})))), width=12, lg=6),
            dbc.Col([
                dbc.Row(dbc.Col(dbc.Spinner(id='indicator-cards-col'))),
                dbc.Row([
                    dbc.Col(dbc.Spinner(dbc.Card(dbc.CardBody(id='kpi-production'), className="mt-4"))),
                    dbc.Col(dbc.Spinner(dbc.Card(dbc.CardBody(id='kpi-pmi'), className="mt-4"))),
                ]),
            ], width=12, lg=6),
        ], className="mb-4"),
        dbc.Row([
            dbc.Col(dbc.Card(dbc.CardBody(dbc.Spinner(dcc.Graph(id='graph-yoy', style={'height': '35vh'})))), width=12, lg=5),
            dbc.Col(dbc.Card(dbc.CardBody(dbc.Spinner(dcc.Graph(id='graph-prod-vs-pmi', style={'height': '35vh'})))), width=12, lg=4),
            dbc.Col(dbc.Card(dbc.CardBody(dbc.Spinner(dcc.Graph(id='graph-sector-demand', style={'height': '35vh'})))), width=12, lg=3),
        ])
    ])

@app.callback(
    [Output('graph-map-main', 'figure'), Output('indicator-cards-col', 'children'), Output('kpi-production', 'children'),
     Output('kpi-pmi', 'children'), Output('graph-yoy', 'figure'), Output('graph-prod-vs-pmi', 'figure'),
     Output('graph-sector-demand', 'figure')],
    Input('date-picker-macro', 'start_date'), Input('date-picker-macro', 'end_date')
)
def update_macro_page(start_date, end_date):
    time.sleep(1)
    dff = df_base_raw[(df_base_raw['Ano_Mes'] >= start_date) & (df_base_raw['Ano_Mes'] <= end_date)].copy()
    if dff.empty:
        empty_fig = go.Figure().update_layout(template=PLOTLY_DARK_TEMPLATE, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
        return empty_fig, [], [], [], empty_fig, empty_fig, empty_fig
    
    fig_map = px.scatter_mapbox(df_loc_raw, lat="Latitude", lon="Longitude", color="Tipo", hover_name="Nome", zoom=4.5, center={"lat": -19.5, "lon": -47.0})
    fig_map.update_layout(mapbox_style="dark", template=PLOTLY_DARK_TEMPLATE, margin={"r":0,"t":0,"l":0,"b":0})
    
    pmi_mean, pmi_min, pmi_max = dff['PMI_Global'].mean(), dff['PMI_Global'].min(), dff['PMI_Global'].max()
    niobium_mean, niobium_min, niobium_max = dff['Preco_Niobio_Spot_USD_ton'].mean(), dff['Preco_Niobio_Spot_USD_ton'].min(), dff['Preco_Niobio_Spot_USD_ton'].max()
    diesel_mean, diesel_min, diesel_max = dff['Preco_Diesel_USD_L'].mean(), dff['Preco_Diesel_USD_L'].min(), dff['Preco_Diesel_USD_L'].max()
    indicator_cards = dbc.CardGroup([
        dbc.Card(dbc.CardBody([html.H5("PMI Global"), html.P(f"{pmi_mean:.1f}", className="display-5"), html.P(f"Min: {pmi_min:.1f} | Max: {pmi_max:.1f}", className="small")])),
        dbc.Card(dbc.CardBody([html.H5("Preço Nióbio"), html.P(f"${niobium_mean/1e3:.1f}k", className="display-5"), html.P(f"Min: ${niobium_min/1e3:.1f}k | Max: ${niobium_max/1e3:.1f}k", className="small")])),
        dbc.Card(dbc.CardBody([html.H5("Preço Diesel"), html.P(f"${diesel_mean:.2f}", className="display-5"), html.P(f"Min: ${diesel_min:.2f} | Max: ${diesel_max:.2f}", className="small")])),
    ])
    
    total_production, avg_pmi_kpi = dff['Producao_Niobio_toneladas'].sum(), dff['PMI_Global'].mean()
    kpi_prod_comp = [html.H5("Produção Total"), html.P(f"{total_production/1e3:.1f}k", className="display-4 text-warning"), html.P("toneladas no período")]
    kpi_pmi_comp = [html.H5("PMI Médio Global"), html.P(f"{avg_pmi_kpi:.1f}", className=f"display-4 {'text-success' if avg_pmi_kpi >= 50 else 'text-danger'}"), html.P("pontos no período")]
    
    df_yoy = dff.pivot_table(index='Mes', columns='Ano', values='Demanda_Global_toneladas')
    fig_yoy = px.line(df_yoy, y=df_yoy.columns, title=f"Demanda Global Ano a Ano ({start_date[:4]}-{end_date[:4]})")
    fig_yoy.update_layout(template=PLOTLY_DARK_TEMPLATE, margin=dict(t=40), legend_title_text='Ano')
    
    fig_prod_pmi = make_subplots(specs=[[{"secondary_y": True}]])
    fig_prod_pmi.add_trace(go.Bar(x=dff['Ano_Mes'], y=dff['Producao_Niobio_toneladas'], name='Produção'), secondary_y=False)
    fig_prod_pmi.add_trace(go.Scatter(x=dff['Ano_Mes'], y=dff['PMI_Global'], name='PMI Global', line=dict(color='cyan')), secondary_y=True)
    fig_prod_pmi.update_layout(title="Produção Mensal vs. PMI", template=PLOTLY_DARK_TEMPLATE, margin=dict(t=40))
    
    demand_cols = [col for col in dff.columns if col.startswith('Demanda_') and col.endswith('_ton') and 'Global' not in col]
    sector_demand = dff[demand_cols].sum().sort_values(ascending=True)
    sector_demand.index = sector_demand.index.str.replace('Demanda_', '').str.replace('_ton', '')
    fig_sector = px.bar(sector_demand, x=sector_demand.values, y=sector_demand.index, orientation='h', title="Demanda Total por Setor")
    fig_sector.update_layout(template=PLOTLY_DARK_TEMPLATE, margin=dict(t=40), xaxis_title="Toneladas", yaxis_title=None)

    return fig_map, indicator_cards, kpi_prod_comp, kpi_pmi_comp, fig_yoy, fig_prod_pmi, fig_sector

# ==============================================================================
# --- PÁGINA 2: LOGÍSTICA PREDITIVA ---
# ==============================================================================
def build_logistics_page():
    return html.Div([
        dbc.Row([
            dbc.Col(html.H3("Painel de Controle de Logística"), width=12, lg=7),
            dbc.Col(dcc.DatePickerRange(id='date-picker-logistics', min_date_allowed=df_base_raw['Ano_Mes'].min(), max_date_allowed=df_base_raw['Ano_Mes'].max(), start_date=df_base_raw['Ano_Mes'].min(), end_date=df_base_raw['Ano_Mes'].max(), className="w-100"), width=12, lg=5),
        ], align="center", className="mb-4"),
        dbc.Row(id='kpi-logistics-row', className="mb-4"),
        dbc.Row([
            dbc.Col(
                html.Div([
                    dbc.Spinner(dcc.Graph(id='graph-map-logistics-base', style={'height': '60vh'})),
                    dcc.Graph(id='graph-map-logistics-animation', style={'position': 'absolute', 'top': 0, 'left': 0, 'width': '100%', 'height': '60vh'})
                ], style={'position': 'relative'}),
                width=12, lg=7
            ),
            dbc.Col(dbc.Card(dbc.CardBody(dbc.Spinner(dcc.Graph(id='graph-logistics-vs-demand', style={'height': '60vh'})))), width=12, lg=5),
        ]),
        dcc.Interval(id='animation-interval', interval=150, n_intervals=0)
    ])

@app.callback(
    [Output('kpi-logistics-row', 'children'), Output('graph-map-logistics-base', 'figure'), Output('animation-data-store', 'data')],
    Input('date-picker-logistics', 'start_date'), Input('date-picker-logistics', 'end_date')
)
def update_logistics_static_layer(start_date, end_date):
    time.sleep(1)
    dff = df_base_raw[(df_base_raw['Ano_Mes'] >= start_date) & (df_base_raw['Ano_Mes'] <= end_date)].copy()
    if dff.empty: return [], go.Figure(), {}
    
    vol_mina_planta, vol_planta_porto = dff['Massa_Minerio_Movimentada_toneladas'].sum(), dff['Producao_Niobio_toneladas'].sum()
    custo_total_logistica = (vol_mina_planta * 25 * 0.15) + (vol_planta_porto * 750 * 0.22)
    kpi_cards = [
        dbc.Col(dbc.Card(dbc.CardBody([html.H5("Fluxo Mina -> Planta"), html.P(f"{vol_mina_planta/1e6:.2f} M Ton", className="display-5 text-info")]))),
        dbc.Col(dbc.Card(dbc.CardBody([html.H5("Fluxo Planta -> Porto"), html.P(f"{vol_planta_porto/1e3:.1f} k Ton", className="display-5 text-warning")]))),
        dbc.Col(dbc.Card(dbc.CardBody([html.H5("Custo Logístico Estimado"), html.P(f"${custo_total_logistica/1e6:.2f} M", className="display-5 text-success")]))),
    ]

    mina, planta, porto = df_loc_raw.iloc[0], df_loc_raw.iloc[1], df_loc_raw.iloc[2]
    control_point1, control_point2 = [planta['Longitude'] - 1.5, planta['Latitude'] + 0.5], [porto['Longitude'] + 2.0, porto['Latitude'] + 2.0]
    lon_curve1, lat_curve1 = get_bezier_curve_points([mina['Longitude'], mina['Latitude']], [planta['Longitude'], planta['Latitude']], control_point1)
    lon_curve2, lat_curve2 = get_bezier_curve_points([planta['Longitude'], planta['Latitude']], [porto['Longitude'], porto['Latitude']], control_point2)
    animation_data = {'lon1': list(lon_curve1), 'lat1': list(lat_curve1), 'lon2': list(lon_curve2), 'lat2': list(lat_curve2)}
    
    fig_map_base = go.Figure()
    fig_map_base.add_trace(go.Scattermapbox(mode="lines", lon=lon_curve1, lat=lat_curve1, line=dict(width=2, color='#636EFA')))
    fig_map_base.add_trace(go.Scattermapbox(mode="lines", lon=lon_curve2, lat=lat_curve2, line=dict(width=2, color='#FFA15A')))
    fig_map_base.add_trace(go.Scattermapbox(mode="markers", lon=df_loc_raw['Longitude'], lat=df_loc_raw['Latitude'], marker={'size': 15}, text=df_loc_raw['Nome'], hoverinfo="text"))
    fig_map_base.update_layout(mapbox_style="dark", template=PLOTLY_DARK_TEMPLATE, margin={"r":0,"t":0,"l":0,"b":0}, showlegend=False, mapbox_accesstoken=mapbox_access_token, mapbox=dict(center=dict(lat=-20, lon=-47), zoom=5))
    
    return kpi_cards, fig_map_base, animation_data

@app.callback(
    Output('graph-map-logistics-animation', 'figure'),
    Input('animation-interval', 'n_intervals'),
    State('animation-data-store', 'data')
)
def update_logistics_animation_layer(n, animation_data):
    if not animation_data: raise dash.exceptions.PreventUpdate
    
    idx = n % len(animation_data['lon1'])
    
    fig_animation = go.Figure()
    fig_animation.add_trace(go.Scattermapbox(mode="markers", lon=[animation_data['lon1'][idx]], lat=[animation_data['lat1'][idx]], marker={'size': 10, 'color': 'cyan', 'opacity': 0.8}))
    fig_animation.add_trace(go.Scattermapbox(mode="markers", lon=[animation_data['lon2'][idx]], lat=[animation_data['lat2'][idx]], marker={'size': 10, 'color': 'yellow', 'opacity': 0.8}))
    
    fig_animation.update_layout(mapbox_style="dark", template=PLOTLY_DARK_TEMPLATE, margin={"r":0,"t":0,"l":0,"b":0}, showlegend=False, mapbox_accesstoken=mapbox_access_token, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', mapbox=dict(center=dict(lat=-20, lon=-47), zoom=5))
    return fig_animation

@app.callback(
    Output('graph-logistics-vs-demand', 'figure'),
    Input('date-picker-logistics', 'start_date'), Input('date-picker-logistics', 'end_date')
)
def update_logistics_correlation_graph(start_date, end_date):
    dff = df_base_raw[(df_base_raw['Ano_Mes'] >= start_date) & (df_base_raw['Ano_Mes'] <= end_date)].copy()
    if dff.empty: return go.Figure()
    fig_corr = px.scatter(dff, x="Demanda_Global_toneladas", y="Producao_Niobio_toneladas", trendline="ols", trendline_color_override="red", title="Envio de Produto vs. Demanda de Mercado")
    fig_corr.update_layout(template=PLOTLY_DARK_TEMPLATE, margin={"r":0,"t":40,"l":0,"b":0})
    return fig_corr

# ==============================================================================
# --- PÁGINA 3: ANÁLISE FINANCEIRA ---
# ==============================================================================
def build_finance_page():
    return html.Div([
        dbc.Row(dbc.Col(html.H3("Análise Financeira e Simulação de Cenários"))),
        dbc.Card(dbc.CardBody(dcc.DatePickerRange(id='date-picker-finance', min_date_allowed=df_base_raw['Ano_Mes'].min(), max_date_allowed=df_base_raw['Ano_Mes'].max(), start_date=df_base_raw['Ano_Mes'].min(), end_date=df_base_raw['Ano_Mes'].max(), className="w-100")), className="mb-4"),
        dbc.Row(id='kpi-finance-row', className="mb-4"),
        dbc.Row([
            dbc.Col(dbc.Card([
                dbc.CardHeader("Simulação de Cenários Interativa"),
                dbc.CardBody([
                    dbc.Label("Variação no Custo Variável (%)"), dcc.Slider(id='slider-cost-var', min=-20, max=20, step=5, value=0, marks={i: f'{i}%' for i in range(-20, 21, 5)}),
                    dbc.Label("Variação na Receita (%)"), dcc.Slider(id='slider-revenue-var', min=-20, max=20, step=5, value=0, marks={i: f'{i}%' for i in range(-20, 21, 5)}),
                    dbc.Spinner(dcc.Graph(id='graph-scenarios-finance'))
                ])
            ]), width=12, lg=7),
            dbc.Col(dbc.Card([
                dbc.CardHeader(html.Div(["Previsão de Lucro (Prophet) ", html.I(id="info-prophet", className="fas fa-info-circle ms-2", style={"cursor": "pointer"})])),
                dbc.CardBody(dbc.Spinner(dcc.Graph(id='graph-forecast'))),
                dbc.Modal([dbc.ModalHeader("Sobre a Previsão com Prophet"), dbc.ModalBody("Este modelo utiliza a biblioteca Prophet para prever o lucro líquido futuro.")], id="modal-prophet", is_open=False)
            ]), width=12, lg=5),
        ])
    ])

@app.callback(
    [Output('kpi-finance-row', 'children'), Output('graph-scenarios-finance', 'figure'), Output('graph-forecast', 'figure')],
    [Input('date-picker-finance', 'start_date'), Input('date-picker-finance', 'end_date'), Input('slider-cost-var', 'value'), Input('slider-revenue-var', 'value')]
)
def update_finance_page(start_date, end_date, cost_variation, revenue_variation):
    dff = df_base_raw[(df_base_raw['Ano_Mes'] >= start_date) & (df_base_raw['Ano_Mes'] <= end_date)].copy()
    if dff.empty: return [], go.Figure(), go.Figure()
    lucro_total, receita_media = dff['Lucro_Liquido_USD'].sum(), dff['Receita_Total_USD'].mean()
    kpi_cards = [dbc.Col(dbc.Card(dbc.CardBody([html.H4("Lucro Total"), html.P(f"${lucro_total/1e6:.2f} M")])), width=6), dbc.Col(dbc.Card(dbc.CardBody([html.H4("Receita Média Mensal"), html.P(f"${receita_media/1e6:.2f} M")])), width=6)]
    dff['Custo_Total_Base'] = dff['Custo_Operacional_Variavel_USD'] + dff['Custo_Manutencao_USD']
    dff['Receita_Simulada'] = dff['Receita_Total_USD'] * (1 + revenue_variation / 100)
    dff['Custo_Total_Simulado'] = dff['Custo_Total_Base'] * (1 + cost_variation / 100)
    dff['Lucro_Simulado'] = dff['Receita_Simulada'] - dff['Custo_Total_Simulado']
    fig_scenarios = go.Figure(); fig_scenarios.add_trace(go.Scatter(x=dff['Ano_Mes'], y=dff['Lucro_Liquido_USD'].cumsum(), name='Lucro Acumulado Base')); fig_scenarios.add_trace(go.Scatter(x=dff['Ano_Mes'], y=dff['Lucro_Simulado'].cumsum(), name='Lucro Acumulado Simulado', line=dict(dash='dot', color='red', width=4)))
    fig_scenarios.update_layout(title='Simulação de Lucro Acumulado', template=PLOTLY_DARK_TEMPLATE, margin=dict(t=40), legend=dict(x=0.01, y=0.98))
    if len(dff) < 24: fig_forecast = go.Figure().update_layout(title="Dados insuficientes para previsão", template=PLOTLY_DARK_TEMPLATE)
    else:
        df_prophet = dff[['Ano_Mes', 'Lucro_Liquido_USD']].rename(columns={'Ano_Mes': 'ds', 'Lucro_Liquido_USD': 'y'})
        model = Prophet().fit(df_prophet); future = model.make_future_dataframe(periods=12, freq='MS'); forecast = model.predict(future)
        fig_forecast = go.Figure(); fig_forecast.add_trace(go.Scatter(x=forecast['ds'], y=forecast['yhat_upper'], fill=None, mode='lines', line_color='rgba(255,255,255,0.2)')); fig_forecast.add_trace(go.Scatter(x=forecast['ds'], y=forecast['yhat_lower'], fill='tonexty', mode='lines', line_color='rgba(255,255,255,0.2)')); fig_forecast.add_trace(go.Scatter(x=df_prophet['ds'], y=df_prophet['y'], mode='markers', name='Real')); fig_forecast.add_trace(go.Scatter(x=forecast['ds'], y=forecast['yhat'], mode='lines', name='Previsão', line=dict(color='yellow'))); fig_forecast.update_layout(template=PLOTLY_DARK_TEMPLATE, margin=dict(t=20))
    return kpi_cards, fig_scenarios, fig_forecast

@app.callback(Output("modal-prophet", "is_open"), Input("info-prophet", "n_clicks"), State("modal-prophet", "is_open"))
def toggle_prophet_modal(n, is_open): return not is_open if n else is_open

# ==============================================================================
# --- PÁGINA 4: OTIMIZAÇÃO OPERACIONAL ---
# ==============================================================================
def build_operational_page():
    return html.Div([
        dbc.Row(dbc.Col(html.H3("Otimização Operacional e Preditiva"))),
        dbc.Card(dbc.CardBody(dcc.DatePickerRange(id='date-picker-ops', min_date_allowed=df_base_raw['Ano_Mes'].min(), max_date_allowed=df_base_raw['Ano_Mes'].max(), start_date=df_base_raw['Ano_Mes'].min(), end_date=df_base_raw['Ano_Mes'].max(), className="w-100")), className="mb-4"),
        dbc.Row(id='kpi-ops-row', className="mb-4"),
        dbc.Row([
            dbc.Col(dbc.Card([
                dbc.CardHeader(html.Div(["Drivers de Custo Operacional ", html.I(id="info-drivers", className="fas fa-info-circle ms-2", style={"cursor":"pointer"})])),
                dbc.CardBody(dbc.Spinner(dcc.Graph(id='graph-cost-drivers'))),
                dbc.Modal([dbc.ModalHeader("Sobre os Drivers de Custo"), dbc.ModalBody("Este gráfico usa um modelo RandomForest para determinar o impacto de cada variável operacional no custo variável.")], id="modal-drivers", is_open=False)
            ]), width=12, lg=6),
            dbc.Col(dbc.Card([
                dbc.CardHeader("Previsão de Custo de Manutenção"),
                dbc.CardBody(dbc.Spinner(dcc.Graph(id='graph-maintenance'))),
            ]), width=12, lg=6),
        ])
    ])

@app.callback(
    [Output('kpi-ops-row', 'children'), Output('graph-cost-drivers', 'figure'), Output('graph-maintenance', 'figure')],
    Input('date-picker-ops', 'start_date'), Input('date-picker-ops', 'end_date')
)
def update_operational_page(start_date, end_date):
    dff = df_base_raw[(df_base_raw['Ano_Mes'] >= start_date) & (df_base_raw['Ano_Mes'] <= end_date)].copy()
    if dff.empty: return [], go.Figure(), go.Figure()

    ore_moved, avg_concentration = dff['Massa_Minerio_Movimentada_toneladas'].sum(), dff['Concentracao_Niobio_pct'].mean()
    kpi_cards = [dbc.Col(dbc.Card(dbc.CardBody([html.H4("Total de Minério Movido"), html.P(f"{ore_moved/1e6:.2f} M Ton")])), width=6), dbc.Col(dbc.Card(dbc.CardBody([html.H4("Concentração Média"), html.P(f"{avg_concentration:.4f}%")])), width=6)]
    
    features_c = ['Massa_Minerio_Movimentada_toneladas', 'Horas_Operacao_Escavadeiras', 'Kilometragem_Caminhoes_km', 'Consumo_Diesel_litros']
    target_c = 'Custo_Operacional_Variavel_USD'
    model_rf = RandomForestRegressor(n_estimators=100, random_state=42).fit(dff[features_c], dff[target_c])
    importance_df = pd.DataFrame({'Feature': features_c, 'Importance': model_rf.feature_importances_}).sort_values('Importance')
    fig_drivers = px.bar(importance_df, x='Importance', y='Feature', orientation='h')
    fig_drivers.update_layout(title="Importância das Variáveis", template=PLOTLY_DARK_TEMPLATE, margin=dict(t=40))

    dff_maint = dff.copy(); dff_maint['KM_Anterior'] = dff_maint['Kilometragem_Caminhoes_km'].shift(1); dff_maint.dropna(inplace=True)
    features_m, target_m = ['Kilometragem_Caminhoes_km', 'KM_Anterior'], 'Custo_Manutencao_USD'
    if len(dff_maint) > 1:
        model_xgb = xgb.XGBRegressor(objective='reg:squarederror', n_estimators=100).fit(dff_maint[features_m], dff_maint[target_m])
        dff_maint['Custo_Previsto'] = model_xgb.predict(dff_maint[features_m]); fig_maint = go.Figure()
        fig_maint.add_trace(go.Scatter(x=dff_maint['Ano_Mes'], y=dff_maint[target_m], name='Custo Real')); fig_maint.add_trace(go.Scatter(x=dff_maint['Ano_Mes'], y=dff_maint['Custo_Previsto'], name='Custo Previsto', line=dict(dash='dot')))
    else: fig_maint = go.Figure()
    fig_maint.update_layout(title="Custo Real vs. Previsto", template=PLOTLY_DARK_TEMPLATE, margin=dict(t=40))
    return kpi_cards, fig_drivers, fig_maint

@app.callback(Output("modal-drivers", "is_open"), Input("info-drivers", "n_clicks"), State("modal-drivers", "is_open"))
def toggle_drivers_modal(n, is_open): return not is_open if n else is_open

# ==============================================================================
# --- PÁGINA 5: SUSTENTABILIDADE (ESG) ---
# ==============================================================================
def build_esg_page():
    return html.Div([
        dbc.Row(dbc.Col(html.H3("Sustentabilidade e ESG"))),
        dbc.Card(dbc.CardBody(dcc.DatePickerRange(id='date-picker-esg', min_date_allowed=df_base_raw['Ano_Mes'].min(), max_date_allowed=df_base_raw['Ano_Mes'].max(), start_date=df_base_raw['Ano_Mes'].min(), end_date=df_base_raw['Ano_Mes'].max(), className="w-100")), className="mb-4"),
        dbc.Row(id='kpi-esg-row', className="mb-4"),
        dbc.Row([
            dbc.Col(dbc.Card([
                dbc.CardHeader(html.Div(["Emissões de Carbono ", html.I(id="info-emissions", className="fas fa-info-circle ms-2", style={"cursor": "pointer"})])),
                dbc.CardBody(dbc.Spinner(dcc.Graph(id='graph-emissions-esg'))),
                dbc.Modal([dbc.ModalHeader("Sobre as Emissões"), dbc.ModalBody("Este gráfico mostra as emissões mensais de CO2 da operação.")], id="modal-emissions", is_open=False)
            ]), width=12, lg=7),
            dbc.Col(dbc.Card([
                dbc.CardHeader("Tendências de KPIs de Eficiência"),
                dbc.CardBody([dbc.RadioItems(id='kpi-selector-esg', options=[{'label': 'Água', 'value': 'agua'}, {'label': 'Reciclagem', 'value': 'reciclagem'}], value='agua', inline=True, className="mb-3"), dbc.Spinner(dcc.Graph(id='graph-kpi-trends-esg'))])
            ]), width=12, lg=5),
        ])
    ])

@app.callback(
    [Output('kpi-esg-row', 'children'), Output('graph-emissions-esg', 'figure'), Output('graph-kpi-trends-esg', 'figure')],
    [Input('date-picker-esg', 'start_date'), Input('date-picker-esg', 'end_date'), Input('kpi-selector-esg', 'value')]
)
def update_esg_page(start_date, end_date, selected_kpi):
    dff = df_base_raw[(df_base_raw['Ano_Mes'] >= start_date) & (df_base_raw['Ano_Mes'] <= end_date)].copy()
    if dff.empty: return [], go.Figure(), go.Figure()
    total_emissions, avg_renewable = dff['Emissoes_Carbono_toneladas_CO2'].sum(), dff['Energia_Renovavel_pct'].mean()
    kpi_cards = [dbc.Col(dbc.Card(dbc.CardBody([html.H4("Emissões Totais"), html.P(f"{total_emissions/1e3:.2f} mil tCO2")])), width=6), dbc.Col(dbc.Card(dbc.CardBody([html.H4("Renovável Média"), html.P(f"{avg_renewable:.2%}")])), width=6)]
    
    fig_emissions = go.Figure(); fig_emissions.add_trace(go.Scatter(x=dff['Ano_Mes'], y=dff['Emissoes_Carbono_toneladas_CO2'], name='Emissões', fill='tozeroy', mode='none'))
    fig_emissions.update_layout(title="Emissões Mensais (tCO2)", template=PLOTLY_DARK_TEMPLATE, margin=dict(t=40))

    if selected_kpi == 'agua': dff['KPI'] = dff['Agua_Nova_m3'] / dff['Producao_Niobio_toneladas']; title_kpi = 'Eficiência Hídrica (m³ Água / ton Nióbio)'
    else: dff['KPI'] = dff['Residuos_Reciclados_pct']; title_kpi = 'Taxa de Reciclagem de Resíduos'
    fig_kpi = go.Figure(); fig_kpi.add_trace(go.Scatter(x=dff['Ano_Mes'], y=dff['KPI'], mode='lines', name='Mensal', line=dict(color='grey'))); fig_kpi.add_trace(go.Scatter(x=dff['Ano_Mes'], y=dff['KPI'].rolling(12).mean(), mode='lines', name='Média Móvel', line=dict(color='cyan', width=3)))
    fig_kpi.update_layout(title=title_kpi, template=PLOTLY_DARK_TEMPLATE, margin=dict(t=40))
    return kpi_cards, fig_emissions, fig_kpi

@app.callback(Output("modal-emissions", "is_open"), Input("info-emissions", "n_clicks"), State("modal-emissions", "is_open"))
def toggle_emissions_modal(n, is_open): return not is_open if n else is_open

# ==============================================================================
# --- PÁGINA 6: DEMANDA DE MERCADO ---
# ==============================================================================
def build_market_page():
    return html.Div([
        dbc.Row(dbc.Col(html.H3("Análise de Demanda de Mercado"))),
        dbc.Card(dbc.CardBody(dcc.DatePickerRange(id='date-picker-market', min_date_allowed=df_base_raw['Ano_Mes'].min(), max_date_allowed=df_base_raw['Ano_Mes'].max(), start_date=df_base_raw['Ano_Mes'].min(), end_date=df_base_raw['Ano_Mes'].max(), className="w-100")), className="mb-4"),
        dbc.Row([
            dbc.Col(dbc.Card([
                dbc.CardHeader("Participação de Mercado (Market Share)"),
                dbc.CardBody(dbc.Spinner(dcc.Graph(id='graph-market-share-pie')))
            ]), width=12, lg=4),
            dbc.Col(dbc.Card([
                dbc.CardHeader("Evolução da Demanda Setorial"),
                dbc.CardBody(dbc.Spinner(dcc.Graph(id='graph-market-demand-series')))
            ]), width=12, lg=8),
        ], className="mt-4")
    ])

@app.callback(
    [Output('graph-market-share-pie', 'figure'), Output('graph-market-demand-series', 'figure')],
    Input('date-picker-market', 'start_date'), Input('date-picker-market', 'end_date')
)
def update_market_page(start_date, end_date):
    market_data = {'Setor': ['Construção Civil', 'Óleo e Gás', 'Automotivo', 'Aço Inoxidável', 'Química e Outras'], 'Participacao (%)': [34, 32, 20, 9, 5]}
    df_market = pd.DataFrame(market_data)
    fig_pie = px.pie(df_market, names='Setor', values='Participacao (%)', title='Market Share', hole=0.3)
    fig_pie.update_layout(legend_title_text='Setores', template=PLOTLY_DARK_TEMPLATE, margin=dict(t=40))

    dff = df_base_raw[(df_base_raw['Ano_Mes'] >= start_date) & (df_base_raw['Ano_Mes'] <= end_date)].copy()
    demand_cols = [col for col in dff.columns if col.startswith('Demanda_') and col.endswith('_ton') and 'Global' not in col]
    fig_area = go.Figure()
    for col in demand_cols:
        fig_area.add_trace(go.Scatter(x=dff['Ano_Mes'], y=dff[col], name=col.replace('Demanda_', '').replace('_ton', ''), mode='lines', stackgroup='one'))
    fig_area.update_layout(title=f"Demanda Mensal por Setor ({start_date[:4]}-{end_date[:4]})", template=PLOTLY_DARK_TEMPLATE, margin=dict(t=40))
    
    return fig_pie, fig_area

# ==============================================================================
# --- EXECUÇÃO DO SERVIDOR ---
# ==============================================================================
if __name__ == '__main__':
    app.run(debug=True)
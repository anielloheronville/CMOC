# ==============================================================================
# SCRIPT FINAL E CONSOLIDADO: generate_final_database.py
#
# DESCRIÇÃO:
# Este script único gera a base de dados completa a partir do zero.
# Ele executa a simulação econométrica, a geração de dados operacionais,
# a modelagem de locais e a criação de transações logísticas,
# salvando tudo no arquivo 'niobio_final_db.sqlite'.
#
# AUTOR: Gemini
# DATA: 11 de Setembro de 2025
# CONTEXTO: Catalão, GO
# ==============================================================================

import pandas as pd
import numpy as np
import sqlite3
from datetime import timedelta

print("Iniciando a geração da base de dados final e consolidada...")

# --- 1. CONFIGURAÇÕES GERAIS E FUNÇÕES DO MODELO ---
start_date = pd.to_datetime("2015-01-01")
end_date = pd.to_datetime("2025-08-31")
date_range = pd.date_range(start_date, end_date, freq='MS')
num_months = len(date_range)
np.random.seed(42)

def simulate_ornstein_uhlenbeck(initial_value, theta, alpha, sigma, n_steps):
    dt = 1/12
    x = np.zeros(n_steps)
    x[0] = initial_value
    for t in range(1, n_steps):
        dW = np.random.normal(0, np.sqrt(dt))
        dx = alpha * (theta - x[t-1]) * dt + sigma * dW
        x[t] = x[t-1] + dx
    return x

# --- 2. SIMULAÇÃO DOS FATORES EXTERNOS ---
print("Simulando fatores macroeconômicos e de mercado...")
pmi_global = simulate_ornstein_uhlenbeck(51.0, 50.5, 0.8, 2.5, num_months)
diesel_price_per_liter = simulate_ornstein_uhlenbeck(1.5, 1.6, 0.5, 0.4, num_months)
niobium_spot_price = simulate_ornstein_uhlenbeck(38000, 42000, 0.3, 6000, num_months)
long_term_price_mean = 42000

# --- 3. SIMULAÇÃO DA DEMANDA SETORIAL ---
print("Simulando demanda setorizada correlacionada...")
anchor_year, anchor_production = 2021, 8576
sectors = {
    'Construcao': {'share': 0.34, 'base_mu': 0.025, 'pmi_beta': 0.002, 'elasticity': -0.1},
    'OleoGas':    {'share': 0.32, 'base_mu': 0.03,  'pmi_beta': 0.001, 'elasticity': -0.05},
    'Automotivo': {'share': 0.20, 'base_mu': 0.04,  'pmi_beta': 0.004, 'elasticity': -0.2},
    'Inox':       {'share': 0.09, 'base_mu': 0.02,  'pmi_beta': 0.002, 'elasticity': -0.1},
    'Quimica':    {'share': 0.05, 'base_mu': 0.06,  'pmi_beta': 0.003, 'elasticity': -0.15}
}
corr_matrix = np.array([[1.0,0.4,0.7,0.6,0.5],[0.4,1.0,0.3,0.5,0.2],[0.7,0.3,1.0,0.6,0.6],[0.6,0.5,0.6,1.0,0.4],[0.5,0.2,0.6,0.4,1.0]])
random_shocks = np.random.normal(0, 0.1, (num_months, 5)) @ np.linalg.cholesky(corr_matrix).T

df_demand = pd.DataFrame(index=date_range)
for i, (sector, props) in enumerate(sectors.items()):
    anchor_demand_sector = anchor_production * props['share']
    current_demand = anchor_demand_sector / 12 * ((1+props['base_mu'])**(date_range[0].year - anchor_year))
    monthly_demand = []
    for t in range(num_months):
        dynamic_mu = props['base_mu']/12 + props['pmi_beta'] * (pmi_global[t] - 50) / 100
        shock = np.exp(random_shocks[t, i]); price_effect = (niobium_spot_price[t] / long_term_price_mean) ** props['elasticity']
        current_demand *= (1 + dynamic_mu) * shock
        monthly_demand.append(current_demand * price_effect)
    df_demand[f'Demanda_{sector}_ton'] = monthly_demand
df_demand['Demanda_Global_toneladas'] = df_demand.sum(axis=1)

# --- 4. SIMULAÇÃO DA PRODUÇÃO COM CHOQUES OPERACIONAIS ---
print("Simulando produção com choques operacionais...")
production_niobium_monthly = df_demand['Demanda_Global_toneladas'].values.copy()
for t in range(num_months):
    if np.random.rand() < 0.05:
        shock_magnitude = np.random.uniform(0.7, 0.9)
        production_niobium_monthly[t] *= shock_magnitude
indices_2021 = (date_range.year == 2021)
production_niobium_monthly[indices_2021] *= (anchor_production / production_niobium_monthly[indices_2021].sum())

# --- 5. GERAÇÃO DAS DEMAIS VARIÁVEIS DETALHADAS ---
print("Calculando variáveis operacionais, de ESG e financeiras...")
niobium_concentration = np.round(np.random.normal(0.025, 0.002, num_months), 4)
ore_moved = np.round(production_niobium_monthly / niobium_concentration, 2)
excavator_hours = np.round(ore_moved * np.random.normal(0.01, 0.001, num_months), 2)
truck_km = np.round(ore_moved * np.random.normal(0.5, 0.05, num_months), 2)
diesel_consumption = np.round((truck_km * 0.4) + (excavator_hours * 15), 2)
electricity_consumption_monthly = np.round(production_niobium_monthly * 400 * 100, 2)
renewable_energy_pct = np.clip(np.random.normal(0.4, 0.05, num_months) + 0.002 * np.arange(num_months), 0.3, 0.9)
water_reused_pct = np.clip(np.random.normal(0.7, 0.05, num_months), 0.6, 0.9)
water_new_m3 = np.round(ore_moved * np.random.normal(1.2, 0.1, num_months) * (1 - water_reused_pct), 2)
waste_generated_total = np.round(ore_moved * np.random.normal(0.1, 0.02, num_months), 2)
waste_recycled_pct = np.clip(np.random.normal(0.2, 0.05, num_months), 0.1, 0.5)
niobium_contract_price = np.round(long_term_price_mean * 0.98 * (1 + 0.01 * np.arange(num_months) / 12), 2)
total_revenue = (production_niobium_monthly * 0.6 * niobium_contract_price) + (production_niobium_monthly * 0.4 * niobium_spot_price)
variable_costs = np.round((electricity_consumption_monthly * 0.1 + diesel_consumption * diesel_price_per_liter + ore_moved * 0.5), 2)
maintenance_cost = np.round((excavator_hours * 500 + truck_km * 0.5), 2)
fixed_costs = np.round(np.random.normal(500000, 50000, num_months) * (anchor_production / 10000))
net_profit = total_revenue - (variable_costs + maintenance_cost + fixed_costs)
emissions_carbon = (electricity_consumption_monthly * 0.07 + diesel_consumption * 2.68) / 1000

# --- 6. MONTAGEM DO DATAFRAME DE PRODUÇÃO FINAL ---
df_producao = pd.DataFrame({
    'Ano_Mes': [d.strftime('%Y-%m') for d in date_range], 'PMI_Global': pmi_global, 'Preco_Diesel_USD_L': diesel_price_per_liter,
    'Preco_Niobio_Spot_USD_ton': niobium_spot_price, **df_demand, 'Producao_Niobio_toneladas': production_niobium_monthly,
    'Massa_Minerio_Movimentada_toneladas': ore_moved, 'Concentracao_Niobio_pct': niobium_concentration,
    'Horas_Operacao_Escavadeiras': excavator_hours, 'Kilometragem_Caminhoes_km': truck_km,
    'Consumo_Diesel_litros': diesel_consumption, 'Consumo_Eletrico_kWh': electricity_consumption_monthly,
    'Energia_Renovavel_pct': renewable_energy_pct, 'Agua_Nova_m3': water_new_m3, 'Agua_Reutilizada_pct': water_reused_pct,
    'Residuos_Gerados_toneladas': waste_generated_total, 'Residuos_Reciclados_pct': waste_recycled_pct,
    'Receita_Total_USD': total_revenue, 'Custo_Operacional_Variavel_USD': variable_costs,
    'Custo_Manutencao_USD': maintenance_cost, 'Lucro_Liquido_USD': net_profit,
    'Emissoes_Carbono_toneladas_CO2': emissions_carbon
}).round(4)

# --- 7. GERAÇÃO DAS TABELAS DE LOCAIS E LOGÍSTICA ---
print("Gerando dados de locais e transações logísticas...")
df_locais_base = pd.DataFrame({
    'Nome': ['Mina Boa Vista', 'Planta Química Ouvidor', 'Complexo Cubatão'],
    'Cidade': ['Catalão, GO', 'Ouvidor, GO', 'Cubatão, SP'], 'Tipo': ['Mina', 'Planta Química', 'Complexo Portuário'],
    'Latitude': [-18.16, -18.23, -23.89], 'Longitude': [-47.94, -47.85, -46.41]
})
clientes_internos = {
    'Usiminas Ipatinga': {'cidade': 'Ipatinga, MG', 'share': 0.20, 'lat': -19.47, 'lon': -42.53},
    'CSN Volta Redonda': {'cidade': 'Volta Redonda, RJ', 'share': 0.25, 'lat': -22.52, 'lon': -44.10},
    'Gerdau Aços Especiais SP': {'cidade': 'Mogi das Cruzes, SP', 'share': 0.35, 'lat': -23.52, 'lon': -46.18},
    'Polo Metalmecânico RS': {'cidade': 'Caxias do Sul, RS', 'share': 0.10, 'lat': -29.16, 'lon': -51.17},
    'Indústria de Tubos MG': {'cidade': 'Belo Horizonte, MG', 'share': 0.10, 'lat': -19.91, 'lon': -43.93}
}
df_clientes = pd.DataFrame([{'Nome': nome, 'Cidade': props['cidade'], 'Tipo': 'Cliente Interno', 'Latitude': props['lat'], 'Longitude': props['lon']} for nome, props in clientes_internos.items()])
df_locais_final = pd.concat([df_locais_base, df_clientes], ignore_index=True)

logistics_transactions = []
planta_origem = df_locais_final[df_locais_final['Tipo'] == 'Planta Química'].iloc[0]
porto_exportacao = df_locais_final[df_locais_final['Tipo'] == 'Complexo Portuário'].iloc[0]
for index, row in df_producao.iterrows():
    ano_mes, producao_total_mes = pd.to_datetime(row['Ano_Mes']), row['Producao_Niobio_toneladas']
    num_envios_mes = np.random.randint(2, 6)
    for i in range(num_envios_mes):
        # CORREÇÃO APLICADA AQUI
        dias_pedido = np.random.randint(1, 20)
        dias_envio = dias_pedido + np.random.randint(2, 7)
        
        data_pedido, data_envio = (ano_mes + timedelta(days=dias_pedido-1)).strftime('%Y-%m-%d'), (ano_mes + timedelta(days=dias_envio-1)).strftime('%Y-%m-%d')
        logistics_transactions.append({'ID_Pedido': f"PED-{ano_mes.strftime('%Y%m')}-{i+1}-EXP", 'Ano_Mes': ano_mes, 'Origem': planta_origem['Nome'], 'Destino': porto_exportacao['Nome'], 'Cidade_Destino': porto_exportacao['Cidade'], 'Tipo_Fluxo': 'Exportação', 'Volume_ton': (producao_total_mes * 0.7) / num_envios_mes, 'Modal': 'Ferroviário', 'Data_Pedido': data_pedido, 'Data_Envio': data_envio})
        for nome_cliente, props in clientes_internos.items():
            logistics_transactions.append({'ID_Pedido': f"PED-{ano_mes.strftime('%Y%m')}-{i+1}-{nome_cliente.split(' ')[0]}", 'Ano_Mes': ano_mes, 'Origem': planta_origem['Nome'], 'Destino': nome_cliente, 'Cidade_Destino': props['cidade'], 'Tipo_Fluxo': 'Mercado Interno', 'Volume_ton': (producao_total_mes * 0.3 * props['share']) / num_envios_mes, 'Modal': 'Rodoviário', 'Data_Pedido': data_pedido, 'Data_Envio': data_envio})
df_logistica = pd.DataFrame(logistics_transactions)

# --- 8. SALVAR TUDO NO BANCO DE DADOS ---
db_file = 'niobio_final_db.sqlite'
conn = sqlite3.connect(db_file)
df_producao.to_sql('dados_producao', conn, if_exists='replace', index=False)
df_locais_final.to_sql('locais_operacionais', conn, if_exists='replace', index=False)
df_logistica.to_sql('fluxo_logistico', conn, if_exists='replace', index=False)
conn.close()

print(f"\nBase de dados '{db_file}' com todas as tabelas foi gerada com sucesso.")


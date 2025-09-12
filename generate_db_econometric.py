import pandas as pd
import numpy as np
import sqlite3

print("Iniciando a geração da base de dados ECONOMÉTRICA (final e completa)...")

# ==============================================================================
# --- 1. CONFIGURAÇÕES GERAIS E FUNÇÕES DO MODELO ---
# ==============================================================================
start_date = pd.to_datetime("2015-01-01")
end_date = pd.to_datetime("2025-08-31")
date_range = pd.date_range(start_date, end_date, freq='MS')
num_months = len(date_range)
np.random.seed(42)

def simulate_ornstein_uhlenbeck(initial_value, theta, alpha, sigma, n_steps):
    """
    Simula um processo de Ornstein-Uhlenbeck (reversão à média).
    - theta: valor médio de longo prazo
    - alpha: velocidade de reversão
    - sigma: volatilidade
    """
    dt = 1/12
    x = np.zeros(n_steps)
    x[0] = initial_value
    for t in range(1, n_steps):
        dW = np.random.normal(0, np.sqrt(dt))
        dx = alpha * (theta - x[t-1]) * dt + sigma * dW
        x[t] = x[t-1] + dx
    return x

# ==============================================================================
# --- 2. SIMULAÇÃO DOS FATORES EXTERNOS (O "MUNDO") ---
# ==============================================================================
print("Simulando fatores macroeconômicos e de mercado...")

# Simulação de um Índice PMI Global (reverte à média de 50.5)
pmi_global = simulate_ornstein_uhlenbeck(initial_value=51.0, theta=50.5, alpha=0.8, sigma=2.5, n_steps=num_months)

# Simulação do Preço do Diesel (volátil e com reversão à média)
diesel_price_per_liter = simulate_ornstein_uhlenbeck(initial_value=1.5, theta=1.6, alpha=0.5, sigma=0.4, n_steps=num_months)

# Simulação do Preço Spot do Nióbio (com reversão à média)
niobium_spot_price = simulate_ornstein_uhlenbeck(initial_value=38000, theta=42000, alpha=0.3, sigma=6000, n_steps=num_months)
long_term_price_mean = 42000 # theta

# ==============================================================================
# --- 3. SIMULAÇÃO DA DEMANDA SETORIAL CORRELACIONADA E ELÁSTICA ---
# ==============================================================================
print("Simulando demanda setorizada correlacionada e sensível ao PMI...")
anchor_year = 2021
anchor_production = 8576
sectors = {
    'Construcao': {'share': 0.34, 'base_mu': 0.025, 'pmi_beta': 0.002, 'elasticity': -0.1},
    'OleoGas':    {'share': 0.32, 'base_mu': 0.03,  'pmi_beta': 0.001, 'elasticity': -0.05},
    'Automotivo': {'share': 0.20, 'base_mu': 0.04,  'pmi_beta': 0.004, 'elasticity': -0.2},
    'Inox':       {'share': 0.09, 'base_mu': 0.02,  'pmi_beta': 0.002, 'elasticity': -0.1},
    'Quimica':    {'share': 0.05, 'base_mu': 0.06,  'pmi_beta': 0.003, 'elasticity': -0.15}
}

# Matriz de correlação para os choques de demanda
corr_matrix = np.array([
    [1.0, 0.4, 0.7, 0.6, 0.5], [0.4, 1.0, 0.3, 0.5, 0.2], [0.7, 0.3, 1.0, 0.6, 0.6],
    [0.6, 0.5, 0.6, 1.0, 0.4], [0.5, 0.2, 0.6, 0.4, 1.0]
])
chol = np.linalg.cholesky(corr_matrix)
random_shocks = np.random.normal(0, 0.1, (num_months, 5)) @ chol.T # Gera choques correlacionados

df_demand = pd.DataFrame(index=date_range)
for i, (sector, props) in enumerate(sectors.items()):
    anchor_demand_sector = anchor_production * props['share']
    monthly_demand = []
    # Inicia a demanda no passado com base na tendência
    current_demand = anchor_demand_sector / 12 * ((1+props['base_mu'])**(date_range[0].year - anchor_year))
    for t in range(num_months):
        dynamic_mu = props['base_mu']/12 + props['pmi_beta'] * (pmi_global[t] - 50) / 100
        shock = np.exp(random_shocks[t, i])
        current_demand *= (1 + dynamic_mu) * shock
        price_effect = (niobium_spot_price[t] / long_term_price_mean) ** props['elasticity']
        final_demand = current_demand * price_effect
        monthly_demand.append(final_demand)
    df_demand[f'Demanda_{sector}_ton'] = monthly_demand
df_demand['Demanda_Global_toneladas'] = df_demand.sum(axis=1)

# ==============================================================================
# --- 4. SIMULAÇÃO DA PRODUÇÃO COM CHOQUES OPERACIONAIS ---
# ==============================================================================
print("Simulando produção com choques operacionais aleatórios...")
production_niobium_monthly = df_demand['Demanda_Global_toneladas'].values.copy()
# Choques operacionais aleatórios
for t in range(num_months):
    if np.random.rand() < 0.05: # 5% de chance de um evento
        shock_magnitude = np.random.uniform(0.7, 0.9) # Redução de 10-30%
        production_niobium_monthly[t] *= shock_magnitude
        print(f"Alerta: Choque operacional em {date_range[t].strftime('%Y-%m')}, produção reduzida em {1-shock_magnitude:.1%}.")

# Ajuste final para garantir a ancoragem de 2021
indices_2021 = (date_range.year == 2021)
production_niobium_monthly[indices_2021] *= (anchor_production / production_niobium_monthly[indices_2021].sum())

# ==============================================================================
# --- 5. GERAÇÃO DAS DEMAIS VARIÁVEIS DETALHADAS ---
# ==============================================================================
print("Calculando variáveis operacionais, de ESG e financeiras...")
niobium_concentration = np.round(np.random.normal(0.025, 0.002, num_months), 4)
ore_moved = np.round(production_niobium_monthly / niobium_concentration, 2)
excavator_hours = np.round(ore_moved * np.random.normal(0.01, 0.001, num_months), 2)
truck_km = np.round(ore_moved * np.random.normal(0.5, 0.05, num_months), 2)
diesel_consumption = np.round((truck_km * np.random.normal(0.4, 0.05, num_months)) + (excavator_hours * np.random.normal(15, 2, num_months)), 2)
electricity_consumption_monthly = np.round(production_niobium_monthly * np.random.normal(400, 50, num_months) * 100, 2)
renewable_energy_pct = np.clip(np.random.normal(0.4, 0.05, num_months) + 0.002 * np.arange(num_months), 0.3, 0.9)

water_consumption_gross = np.round(ore_moved * np.random.normal(1.2, 0.1, num_months), 2)
water_reused_pct = np.clip(np.random.normal(0.7, 0.05, num_months) + 0.001 * np.arange(num_months), 0.6, 0.9)
water_new_m3 = water_consumption_gross * (1 - water_reused_pct)
waste_generated_total = np.round(ore_moved * np.random.normal(0.1, 0.02, num_months), 2)
waste_recycled_pct = np.clip(np.random.normal(0.2, 0.05, num_months) + 0.0015 * np.arange(num_months), 0.1, 0.5)

volume_contract = np.round(production_niobium_monthly * 0.6, 2)
volume_spot = production_niobium_monthly - volume_contract
niobium_contract_price = np.round(long_term_price_mean * 0.98 * (1 + 0.01 * np.arange(num_months) / 12), 2)
total_revenue = (volume_contract * niobium_contract_price + volume_spot * niobium_spot_price)

variable_costs = np.round((electricity_consumption_monthly * 0.1 + diesel_consumption * diesel_price_per_liter + ore_moved * 0.5), 2)
maintenance_cost = np.round((excavator_hours * np.random.normal(500, 50, num_months) + truck_km * np.random.normal(0.5, 0.05, num_months)), 2)
fixed_costs = np.round(np.random.normal(500000, 50000, num_months) * (anchor_production / 10000))
total_costs = fixed_costs + variable_costs + maintenance_cost
net_profit = total_revenue - total_costs

emissions_carbon = (electricity_consumption_monthly * 0.07 + diesel_consumption * 2.68) / 1000

# ==============================================================================
# --- 6. CRIAÇÃO E SALVAMENTO DO BANCO DE DADOS ---
# ==============================================================================
data = {
    'Ano_Mes': [d.strftime('%Y-%m') for d in date_range],
    'PMI_Global': pmi_global,
    'Preco_Diesel_USD_L': diesel_price_per_liter,
    'Preco_Niobio_Spot_USD_ton': niobium_spot_price,
    'Demanda_Construcao_ton': df_demand['Demanda_Construcao_ton'],
    'Demanda_OleoGas_ton': df_demand['Demanda_OleoGas_ton'],
    'Demanda_Automotivo_ton': df_demand['Demanda_Automotivo_ton'],
    'Demanda_Inox_ton': df_demand['Demanda_Inox_ton'],
    'Demanda_Quimica_ton': df_demand['Demanda_Quimica_ton'],
    'Demanda_Global_toneladas': df_demand['Demanda_Global_toneladas'],
    'Producao_Niobio_toneladas': production_niobium_monthly,
    'Massa_Minerio_Movimentada_toneladas': ore_moved, 'Concentracao_Niobio_pct': niobium_concentration,
    'Horas_Operacao_Escavadeiras': excavator_hours, 'Kilometragem_Caminhoes_km': truck_km,
    'Consumo_Diesel_litros': diesel_consumption, 'Consumo_Eletrico_kWh': electricity_consumption_monthly,
    'Energia_Renovavel_pct': renewable_energy_pct, 'Agua_Nova_m3': water_new_m3,
    'Agua_Reutilizada_pct': water_reused_pct, 'Residuos_Gerados_toneladas': waste_generated_total,
    'Residuos_Reciclados_pct': waste_recycled_pct, 'Receita_Total_USD': total_revenue,
    'Custo_Operacional_Variavel_USD': variable_costs, 'Custo_Manutencao_USD': maintenance_cost,
    'Lucro_Liquido_USD': net_profit, 'Emissoes_Carbono_toneladas_CO2': emissions_carbon
}
df_final = pd.DataFrame(data).round(4)

db_file = 'niobio_econometric_db.sqlite'
conn = sqlite3.connect(db_file)
df_final.to_sql('dados_producao', conn, if_exists='replace', index=False)
print(f"\nTabela 'dados_producao' salva em '{db_file}'.")

locais_data = {
    'Nome': ['Mina Boa Vista', 'Planta Química Ouvidor', 'Complexo Cubatão'],
    'Cidade': ['Catalão, GO', 'Ouvidor, GO', 'Cubatão, SP'],
    'Tipo': ['Mina', 'Planta Química', 'Complexo Portuário'],
    'Latitude': [-18.16, -18.23, -23.89], 'Longitude': [-47.94, -47.85, -46.41]
}
df_locais = pd.DataFrame(locais_data)
df_locais.to_sql('locais_operacionais', conn, if_exists='replace', index=False)
print("Tabela 'locais_operacionais' salva no mesmo banco de dados.")
conn.close()

# ==============================================================================
# --- 7. VERIFICAÇÃO FINAL ---
# ==============================================================================
conn = sqlite3.connect(db_file)
df_verify = pd.read_sql_query("SELECT Ano_Mes, Producao_Niobio_toneladas FROM dados_producao", conn)
conn.close()
df_verify['Ano_Mes'] = pd.to_datetime(df_verify['Ano_Mes'])
df_verify['Ano'] = df_verify['Ano_Mes'].dt.year
annual_production = df_verify.groupby('Ano')['Producao_Niobio_toneladas'].sum()
print("\n--- Verificação Final da Produção Anual (toneladas) ---")
print(annual_production.round(2).to_string())
print("-----------------------------------------------------")
sum_2021_final = annual_production.loc[2021]
print(f"Produção total verificada para 2021: {sum_2021_final:.2f} toneladas.")
if np.isclose(sum_2021_final, anchor_production):
    print(">>> SUCESSO: O valor corresponde exatamente ao alvo de 8576 toneladas.")
else:
    print(f">>> ATENÇÃO: O valor ({sum_2021_final:.2f}) não corresponde ao alvo ({anchor_production}).")
print("-----------------------------------------------------")
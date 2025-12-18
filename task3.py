import pandas as pd
import numpy as np
import scipy.stats as stats

df = pd.read_csv('14water.txt', sep='\t')
df.columns = ['location', 'town', 'mortality', 'hardness']

# 1) Описательные статистики для северных и южных городов
north = df[df['location'] == 'Nort']
south = df[df['location'] == 'Sout']

print("Описательные статистики для северных городов:")
print(north[['mortality', 'hardness']].describe())
print("\nОписательные статистики для южных городов:")
print(south[['mortality', 'hardness']].describe())

print("\nСредняя смертность:")
print(f"Север: {north['mortality'].mean():.2f}")
print(f"Юг: {south['mortality'].mean():.2f}")

print("\nСредняя жёсткость воды:")
print(f"Север: {north['hardness'].mean():.2f}")
print(f"Юг: {south['hardness'].mean():.2f}")

# 2) 95% доверительные интервалы для смертности
def confidence_interval(data, confidence=0.95):
    n = len(data)
    mean = np.mean(data)
    se = stats.sem(data)
    h = se * stats.t.ppf((1 + confidence) / 2., n-1)
    return mean - h, mean + h

ci_north_mort = confidence_interval(north['mortality'])
ci_south_mort = confidence_interval(south['mortality'])

print("\n95% ДИ для смертности:")
print(f"Север: ({ci_north_mort[0]:.2f}, {ci_north_mort[1]:.2f})")
print(f"Юг: ({ci_south_mort[0]:.2f}, {ci_south_mort[1]:.2f})")

# 3) 95% доверительные интервалы для жёсткости воды
ci_north_hard = confidence_interval(north['hardness'])
ci_south_hard = confidence_interval(south['hardness'])

print("\n95% ДИ для жёсткости воды:")
print(f"Север: ({ci_north_hard[0]:.2f}, {ci_north_hard[1]:.2f})")
print(f"Юг: ({ci_south_hard[0]:.2f}, {ci_south_hard[1]:.2f})")
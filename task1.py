import math
import statistics
import numpy as np
import scipy.stats
import pandas as pd

print("=" * 80)
print("РАСЧЕТ ОПИСАТЕЛЬНОЙ СТАТИСТИКИ")
print("=" * 80)

# 2) Создание списков данных
print("\n1. СОЗДАНИЕ ИСХОДНЫХ ДАННЫХ")
print("-" * 40)

x = [10.0, 2, 2.5, 5, 26.0]
x_with_nan = [10.0, 2, 2.5, math.nan, 5, 26.0]
print(f'Исходные данные в списке x: {x}')
print(f'Исходные данные в списке x_with_nan: {x_with_nan}')

# 3) Создание объектов np.ndarray и pd.Series
print("\n2. ПРЕОБРАЗОВАНИЕ В ДРУГИЕ ФОРМАТЫ ДАННЫХ")
print("-" * 40)

y, y_with_nan = np.array(x), np.array(x_with_nan)
z, z_with_nan = pd.Series(x), pd.Series(x_with_nan)
print(f'Данные в массиве NumPy y: {y}')
print(f'Данные в массиве NumPy y_with_nan: {y_with_nan}')
print(f'\nДанные в Series Pandas z:\n{z}')
print(f'\nДанные в Series Pandas z_with_nan:\n{z_with_nan}')

# 4) Расчет среднего значения
print("\n3. РАСЧЕТ СРЕДНЕГО ЗНАЧЕНИЯ")
print("-" * 40)

# Чистый Python
mean_1 = sum(x) / len(x)
print(f'1. Чистый Python (sum/len): {mean_1:.2f}')

# Стандартная библиотека statistics
mean_2 = statistics.mean(x)
print(f'2. statistics.mean(x): {mean_2:.2f}')

mean_3 = statistics.fmean(x)
print(f'3. statistics.fmean(x): {mean_3:.2f}')

mean_4 = statistics.mean(x_with_nan)
print(f'4. statistics.mean(x_with_nan): {mean_4}')

# NumPy
mean_5 = np.mean(y)
print(f'5. NumPy np.mean(y): {mean_5:.2f}')

mean_6 = np.nanmean(y_with_nan)
print(f'6. NumPy np.nanmean(y_with_nan): {mean_6:.2f}')

# Pandas
mean_7 = z.mean()
print(f'7. Pandas z.mean(): {mean_7:.2f}')

mean_8 = z_with_nan.mean()
print(f'8. Pandas z_with_nan.mean(): {mean_8:.2f}')

# 5) Расчет средневзвешенного значения
print("\n4. РАСЧЕТ СРЕДНЕВЗВЕШЕННОГО ЗНАЧЕНИЯ")
print("-" * 40)

x_weighted = [6.0, 1, 2.5, 6, 25.0]
w = [0.1, 0.2, 0.3, 0.25, 0.15]

# Чистый Python с range()
wmean_1 = sum(w[i] * x_weighted[i] for i in range(len(x_weighted))) / sum(w)
print(f'1. Чистый Python с range(): {wmean_1:.2f}')

# Чистый Python с zip()
wmean_2 = sum(x_ * w_ for (x_, w_) in zip(x_weighted, w)) / sum(w)
print(f'2. Чистый Python с zip(): {wmean_2:.2f}')

# NumPy
y_weighted, w_np = np.array(x_weighted), np.array(w)
wmean_3 = np.average(y_weighted, weights=w_np)
print(f'3. NumPy np.average(): {wmean_3:.2f}')

wmean_4 = (w_np * y_weighted).sum() / w_np.sum()
print(f'4. NumPy поэлементное умножение: {wmean_4:.2f}')

# 6) Расчет гармонического среднего
print("\n5. РАСЧЕТ ГАРМОНИЧЕСКОГО СРЕДНЕГО")
print("-" * 40)

hmean_1 = len(x) / sum(1 / item for item in x)
print(f'1. Чистый Python: {hmean_1:.4f}')

hmean_2 = statistics.harmonic_mean(x)
print(f'2. statistics.harmonic_mean(): {hmean_2:.4f}')

hmean_3 = statistics.harmonic_mean(x_with_nan)
print(f'3. statistics.harmonic_mean(x_with_nan): {hmean_3}')

# SciPy
hmean_4 = scipy.stats.hmean(y)
print(f'4. SciPy scipy.stats.hmean(): {hmean_4:.4f}')

# 7) Расчет среднего геометрического
print("\n6. РАСЧЕТ СРЕДНЕГО ГЕОМЕТРИЧЕСКОГО")
print("-" * 40)

# Чистый Python
gmean_1 = 1
for item in x:
    gmean_1 *= item
gmean_1 **= 1 / len(x)
print(f'1. Чистый Python: {gmean_1:.4f}')

# Проверка версии Python для statistics.geometric_mean()
import sys
if sys.version_info >= (3, 8):
    gmean_2 = statistics.geometric_mean(x)
    print(f'2. statistics.geometric_mean() (Python 3.8+): {gmean_2:.4f}')
else:
    print("2. statistics.geometric_mean(): требуется Python 3.8+")

# SciPy
gmean_3 = scipy.stats.gmean(y)
print(f'3. SciPy scipy.stats.gmean(): {gmean_3:.4f}')

# 8) Расчет медианы
print("\n7. РАСЧЕТ МЕДИАНЫ")
print("-" * 40)

# Чистый Python
n = len(x)
if n % 2:
    median_1 = sorted(x)[round(0.5*(n-1))]
else:
    x_ord, index = sorted(x), round(0.5 * n)
    median_1 = 0.5 * (x_ord[index-1] + x_ord[index])
print(f'1. Чистый Python: {median_1}')

# Стандартная библиотека statistics
median_2 = statistics.median(x)
print(f'2. statistics.median(): {median_2}')

median_low = statistics.median_low(x[:-1])
print(f'3. statistics.median_low(x[:-1]): {median_low}')

median_high = statistics.median_high(x[:-1])
print(f'4. statistics.median_high(x[:-1]): {median_high}')

# NumPy
median_3 = np.median(y)
print(f'5. NumPy np.median(y): {median_3}')

# 9) Расчет моды
print("\n8. РАСЧЕТ МОДЫ")
print("-" * 40)

u = [2, 3, 2, 8, 12]

# Чистый Python
mode_1 = max((u.count(item), item) for item in set(u))[1]
print(f'1. Чистый Python: {mode_1}')

# Стандартная библиотека statistics
mode_2 = statistics.mode(u)
print(f'2. statistics.mode(): {mode_2}')

# Проверка версии Python для statistics.multimode()
if sys.version_info >= (3, 8):
    mode_3 = statistics.multimode(u)
    print(f'3. statistics.multimode() (Python 3.8+): {mode_3}')
else:
    print("3. statistics.multimode(): требуется Python 3.8+")

# SciPy
mode_4 = scipy.stats.mode(u)
print(f'4. SciPy scipy.stats.mode(): мода = {mode_4.mode[0]}, количество = {mode_4.count[0]}')

# 10) Расчет дисперсии
print("\n9. РАСЧЕТ ДИСПЕРСИИ")
print("-" * 40)

# Чистый Python
n = len(x)
mean = sum(x) / n
var_1 = sum((item - mean)**2 for item in x) / (n - 1)
print(f'1. Чистый Python: {var_1:.4f}')

# Стандартная библиотека statistics
var_2 = statistics.variance(x)
print(f'2. statistics.variance(): {var_2:.4f}')

var_3 = statistics.variance(x_with_nan)
print(f'3. statistics.variance(x_with_nan): {var_3}')

# NumPy
var_4 = np.var(y, ddof=1)
print(f'4. NumPy np.var(ddof=1): {var_4:.4f}')

var_5 = y.var(ddof=1)
print(f'5. NumPy y.var(ddof=1): {var_5:.4f}')

# 11) Расчет среднеквадратичного отклонения
print("\n10. РАСЧЕТ СТАНДАРТНОГО ОТКЛОНЕНИЯ")
print("-" * 40)

# Чистый Python
std_1 = var_1 ** 0.5
print(f'1. Чистый Python: {std_1:.4f}')

# Стандартная библиотека statistics
std_2 = statistics.stdev(x)
print(f'2. statistics.stdev(): {std_2:.4f}')

# NumPy
std_3 = np.std(y, ddof=1)
print(f'3. NumPy np.std(ddof=1): {std_3:.4f}')

# 12) Расчет смещения (асимметрии)
print("\n11. РАСЧЕТ АСИММЕТРИИ (СКЕВНЕСС)")
print("-" * 40)

x_skew = [8.0, 1, 2.5, 4, 28.0]

# Чистый Python
n = len(x_skew)
mean_skew = sum(x_skew) / n
var_skew = sum((item - mean_skew)**2 for item in x_skew) / (n - 1)
std_skew = var_skew ** 0.5
skew_1 = (sum((item - mean_skew)**3 for item in x_skew) * n /
          ((n - 1) * (n - 2) * std_skew**3))
print(f'1. Чистый Python: {skew_1:.6f}')

# Pandas
z_skew = pd.Series(x_skew)
skew_2 = z_skew.skew()
print(f'2. Pandas z.skew(): {skew_2:.6f}')

# SciPy
skew_3 = scipy.stats.skew(y, bias=False)
print(f'3. SciPy scipy.stats.skew(): {skew_3:.6f}')

# 13) Расчет процентилей
print("\n12. РАСЧЕТ ПРОЦЕНТИЛЕЙ")
print("-" * 40)

x_percentile = [-5.0, -1.1, 0.1, 2.0, 8.0, 12.8, 21.0, 25.8, 41.0]

# Проверка версии Python для statistics.quantiles()
if sys.version_info >= (3, 8):
    quartiles = statistics.quantiles(x_percentile, n=4)
    print(f'1. statistics.quantiles(n=4): {quartiles}')
else:
    print("1. statistics.quantiles(): требуется Python 3.8+")

# NumPy
y_percentile = np.array(x_percentile)
p5 = np.percentile(y_percentile, 5)
p95 = np.percentile(y_percentile, 95)
print(f'2. NumPy 5-й процентиль: {p5:.4f}')
print(f'3. NumPy 95-й процентиль: {p95:.4f}')

# Pandas
z_percentile = pd.Series(y_percentile)
p05 = z_percentile.quantile(0.05)
print(f'4. Pandas quantile(0.05): {p05:.4f}')

# 14) Расчет диапазона
print("\n13. РАСЧЕТ ДИАПАЗОНА ДАННЫХ")
print("-" * 40)

# NumPy
range_1 = np.ptp(y_percentile)
range_2 = np.ptp(z_percentile)
range_3 = np.ptp(y_with_nan)
range_4 = np.ptp(z_with_nan)
print(f'1. NumPy ptp(y_percentile): {range_1}')
print(f'2. NumPy ptp(z_percentile): {range_2}')
print(f'3. NumPy ptp(y_with_nan): {range_3}')
print(f'4. NumPy ptp(z_with_nan): {range_4}')

# 15) Сводка описательной статистики
print("\n14. СВОДКА ОПИСАТЕЛЬНОЙ СТАТИСТИКИ")
print("-" * 40)

# SciPy
result_scipy = scipy.stats.describe(y_percentile, ddof=1, bias=False)
print("SciPy scipy.stats.describe():")
print(f"  Количество наблюдений: {result_scipy.nobs}")
print(f"  Минимум/Максимум: {result_scipy.minmax}")
print(f"  Среднее значение: {result_scipy.mean:.4f}")
print(f"  Дисперсия: {result_scipy.variance:.4f}")
print(f"  Асимметрия: {result_scipy.skewness:.4f}")
print(f"  Эксцесс: {result_scipy.kurtosis:.4f}")

# Pandas
print("\nPandas describe():")
result_pandas = z_percentile.describe()
print(result_pandas)

print("\n" + "=" * 80)
print("ВЫПОЛНЕНИЕ ЗАДАНИЯ ЗАВЕРШЕНО")
print("=" * 80)
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# 1) Данные
print("=" * 80)
print("1) ЗАГРУЗКА ДАННЫХ И ОБЩАЯ ИНФОРМАЦИЯ")
print("=" * 80)

pd.set_option('display.max_columns', 100)
df = pd.read_csv('19house_train.csv')
df.drop('Id', axis=1, inplace=True)

print("Первые 5 строк данных:")
print(df.head())
print("\n" + "-"*40)

print(f"Размер датасета: {df.shape[0]} строк, {df.shape[1]} столбцов")

print("\nСписок всех параметров:")
print(df.columns.tolist())

print("\nКатегориальные признаки:")
categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
print(categorical_cols)

print("\nТочная информация об использовании памяти:")
df.info(memory_usage='deep')

# 2) Основная статистика
print("\n" + "=" * 80)
print("2) ОСНОВНАЯ СТАТИСТИКА")
print("=" * 80)

print("Основная статистика числовых данных:")
print(df.describe())

print("\nТранспонированная статистика (df.describe().T):")
print(df.describe().T.head())

print("\nСтатистика для 'SalePrice':")
price_stats = df['SalePrice'].describe()
print(price_stats)
print(f"а) Среднее значение: {price_stats['mean']:.2f}")
print(f"б) Стандартное отклонение: {price_stats['std']:.2f}")

# 3) Проверка пропусков и повторов
print("\n" + "=" * 80)
print("3) ПРОВЕРКА ПРОПУСКОВ И ПОВТОРОВ")
print("=" * 80)

print("Количество пропущенных значений по столбцам:")
na_number = df.isna().sum()
print(na_number)

print(f"\nВсего пропущенных значений: {na_number.sum()}")

duplicated_number = df.duplicated().sum()
print(f"Количество дубликатов: {duplicated_number}")

# 4) Список столбцов
print("\n" + "=" * 80)
print("4) СПИСОК СТОЛБЦОВ")
print("=" * 80)
print(df.columns)

# 5) Анализ пропущенных значений и удаление
print("\n" + "=" * 80)
print("5) АНАЛИЗ И УДАЛЕНИЕ ПРОПУЩЕННЫХ ЗНАЧЕНИЙ")
print("=" * 80)

# Анализ пропусков
na_count = df.isnull().sum().sort_values(ascending=False)
na_rate = na_count / len(df)
na_data = pd.concat([na_count, na_rate], axis=1, keys=['count', 'ratio'])
print("Анализ пропущенных значений:")
print(na_data.head(20))

print(f"\nИсходный размер данных: {df.shape}")

# Удаление столбцов с большим количеством пропусков
df_new = df.drop(['PoolQC', 'MiscFeature', 'Alley'], axis=1)
print(f"\nПосле удаления PoolQC, MiscFeature, Alley: {df_new.shape}")
print(f"Оставшиеся пропуски:\n{df_new.isna().sum().sort_values(ascending=False).head(10)}")

# Удаление следующих столбцов
df_new = df_new.drop(['GarageQual', 'GarageCond', 'Fence'], axis=1)
print(f"\nПосле удаления GarageQual, GarageCond, Fence: {df_new.shape}")

# Удаление MasVnrArea и MasVnrType
df_new = df_new.drop(['MasVnrArea', 'MasVnrType'], axis=1)
print(f"После удаления MasVnrArea, MasVnrType: {df_new.shape}")

print(f"\nИтоговый размер после обработки пропусков: {df_new.shape}")

# 6) Однофакторный анализ данных
print("\n" + "=" * 80)
print("6) ОДНОФАКТОРНЫЙ АНАЛИЗ ДАННЫХ")
print("=" * 80)

df = df_new  # Переименование для удобства
print(f"Текущий размер данных: {df.shape}")

# 6.1 Гистограмма SalePrice
print("\n6.1 ГИСТОГРАММА SALEPRICE")
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Гистограмма с seaborn
sns.distplot(df['SalePrice'], ax=axes[0])
axes[0].set_title('Распределение SalePrice (seaborn)')

# Гистограмма по заданию
axes[1].hist(df['SalePrice'], bins=30, edgecolor='black', alpha=0.7)
axes[1].set_xlabel('price')
axes[1].set_ylabel('count')
axes[1].set_title('Histogram of Sale Price')
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# Асимметрия и эксцесс
print(f"Асимметрия (Skewness): {df['SalePrice'].skew():.6f}")
print(f"Эксцесс (Kurtosis): {df['SalePrice'].kurt():.6f}")

# 6.2 Boxplot SalePrice
print("\n6.2 BOXPLOT SALEPRICE")
plt.figure(figsize=(8, 6))
sns.boxplot(x=df['SalePrice'])
plt.title('Box plot of SalePrice')
plt.xlabel('SalePrice')
plt.grid(True, alpha=0.3)
plt.show()

# 6.3 Анализ по группам
print("\n6.3 АНАЛИЗ ПО ГРУППАМ")

# Анализ по наличию кондиционера
print("\nа) Анализ по наличию кондиционера (CentralAir)")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Boxplot
sns.boxplot(x='CentralAir', y='SalePrice', data=df, ax=axes[0])
axes[0].set_title('Boxplot of Sale Price by air conditioning')

# Гистограмма
with_air = df[df['CentralAir'] == 'Y']['SalePrice']
without_air = df[df['CentralAir'] == 'N']['SalePrice']

axes[1].hist(with_air, bins=30, alpha=0.5, label='With air conditioning', edgecolor='black')
axes[1].hist(without_air, bins=30, alpha=0.5, label='No air conditioning', edgecolor='black')
axes[1].set_xlabel('Sale Price')
axes[1].set_ylabel('Frequency')
axes[1].set_title('Histogram of House Sale Price for both with and with no Central air conditioning')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# Статистика по группам
print("\nОписательная статистика по наличию кондиционера:")
print(df.groupby('CentralAir')['SalePrice'].describe())

# Анализ по размеру гаража
print("\nб) Анализ по размеру гаража (GarageCars)")

plt.figure(figsize=(10, 6))
sns.boxplot(x='GarageCars', y='SalePrice', data=df)
plt.title('Boxplot of Sale Price by garage size')
plt.xlabel('Garage Cars')
plt.ylabel('Sale Price')
plt.grid(True, alpha=0.3)
plt.show()

# Комментарий к средней цене по размеру гаража
print("\nСредняя цена по размеру гаража:")
print(df.groupby('GarageCars')['SalePrice'].mean())

# Гистограммы по размеру гаража
fig, axes = plt.subplots(2, 3, figsize=(15, 10))
axes = axes.flatten()

garage_sizes = sorted(df['GarageCars'].unique())
titles = [
    'Histogram of Sale Price of houses with no garage',
    'Histogram of Sale Price of houses with 1-car garage',
    'Histogram of Sale Price of houses with 2-car garage',
    'Histogram of Sale Price of houses with 3-car garage',
    'Histogram of Sale Price of houses with 4-car garage'
]

for i, size in enumerate(garage_sizes):
    if i < len(axes):
        data = df[df['GarageCars'] == size]['SalePrice']
        axes[i].hist(data, bins=20, edgecolor='black', alpha=0.7)
        axes[i].set_xlabel('Sale Price')
        axes[i].set_ylabel('Count')
        if i < len(titles):
            axes[i].set_title(titles[i])
        axes[i].grid(True, alpha=0.3)

# Убираем лишний subplot
if len(axes) > len(garage_sizes):
    fig.delaxes(axes[-1])

plt.tight_layout()
plt.show()

# 6.4 Таблицы частот
print("\n6.4 ТАБЛИЦЫ ЧАСТОТ")

print("\nа) Таблица частот размеров гаража:")
x = df.GarageCars.value_counts()
freq_table = x / x.sum()
print(freq_table)
print(f"\nНаиболее распространены гаражи на {freq_table.idxmax()} машину(ы)")

print("\nб) Таблица частот центрального кондиционирования:")
x = df.CentralAir.value_counts()
freq_table = x / x.sum()
print(freq_table)

# 6.5 Числовые характеристики
print("\n6.5 ЧИСЛОВЫЕ ХАРАКТЕРИСТИКИ")

print("Основные характеристики SalePrice:")
print(df.SalePrice.describe())

# Доля домов между 25-м и 75-м процентилями
q25_price = df.SalePrice.quantile(0.25)
q75_price = df.SalePrice.quantile(0.75)
prop_price = np.mean((df.SalePrice >= q25_price) & (df.SalePrice <= q75_price))
print(f"\nДоля домов с ценами между 25-м ({q25_price:.0f}) и 75-м ({q75_price:.0f}) процентилями: {prop_price:.4f}")

# Доля домов по площади подвала
if 'TotalBsmtSF' in df.columns:
    q25_bsmt = df.TotalBsmtSF.quantile(0.25)
    q75_bsmt = df.TotalBsmtSF.quantile(0.75)
    prop_bsmt = np.mean((df.TotalBsmtSF >= q25_bsmt) & (df.TotalBsmtSF <= q75_bsmt))
    print(f"Доля домов с площадью подвала между 25-м ({q25_bsmt:.2f}) и 75-м ({q75_bsmt:.2f}) процентилями: {prop_bsmt:.4f}")

# Доля домов, удовлетворяющих обоим условиям
if 'TotalBsmtSF' in df.columns:
    a = (df.SalePrice >= q25_price) & (df.SalePrice <= q75_price)
    b = (df.TotalBsmtSF >= q25_bsmt) & (df.TotalBsmtSF <= q75_bsmt)
    prop_both = np.mean(a | b)
    print(f"Доля домов, удовлетворяющих хотя бы одному условию: {prop_both:.4f}")

# IQR для домов с кондиционером и без
print("\nИнтерквартильный размах (IQR) SalePrice:")
for air_cond in ['N', 'Y']:
    subset = df[df['CentralAir'] == air_cond]['SalePrice']
    q75, q25 = np.percentile(subset, [75, 25])
    iqr = q75 - q25
    condition = "без кондиционера" if air_cond == 'N' else "с кондиционером"
    print(f"IQR для домов {condition}: {iqr:.2f}")

# 6.6 Стратификация
print("\n6.6 СТРАТИФИКАЦИЯ")

# Создание возрастных групп
df['HouseAge'] = 2019 - df['YearBuilt']
df["AgeGrp"] = pd.cut(df.HouseAge, [9, 20, 40, 60, 80, 100, 147])

plt.figure(figsize=(12, 5))
sns.boxplot(x="AgeGrp", y="SalePrice", data=df)
plt.title('Распределение цен по возрастным группам домов')
plt.xlabel('Возрастная группа')
plt.ylabel('Sale Price')
plt.xticks(rotation=45)
plt.grid(True, alpha=0.3)
plt.show()

print("\nВопрос: Сравните возраст дома и среднюю цену на него.")
print("Ответ: Как правило, чем новее дом, тем выше его цена продажи.")

# Анализ по году постройки и кондиционеру
plt.figure(figsize=(12, 5))
sns.boxplot(x="YearBuilt", y="SalePrice", hue="CentralAir", data=df)
plt.title('Цены по году постройки и наличию кондиционера')
plt.xlabel('Год постройки')
plt.ylabel('Sale Price')
plt.xticks(rotation=90)
plt.legend(title='Central Air')
plt.grid(True, alpha=0.3)
plt.show()

print("\nВывод: Более новые дома чаще оснащены кондиционерами.")

# 6.7 Анализ взаимосвязей
print("\n6.7 АНАЛИЗ ВЗАИМОСВЯЗЕЙ")

# Диаграммы рассеяния
print("\nДиаграммы рассеяния:")
output, var, var1, var2 = 'SalePrice', 'GrLivArea', 'TotalBsmtSF', 'OverallQual'

fig, axes = plt.subplots(nrows=1, ncols=3, figsize=(16, 5))
df.plot.scatter(x=var, y=output, ylim=(0, 800000), ax=axes[0], alpha=0.5)
df.plot.scatter(x=var1, y=output, ylim=(0, 800000), ax=axes[1], alpha=0.5)
df.plot.scatter(x=var2, y=output, ylim=(0, 800000), ax=axes[2], alpha=0.5)

axes[0].set_title(f'{var} vs {output}')
axes[1].set_title(f'{var1} vs {output}')
axes[2].set_title(f'{var2} vs {output}')

plt.tight_layout()
plt.show()

print("Наблюдается положительная взаимосвязь между всеми тремя переменными и ценой продажи.")

# Boxplot для OverallQual
fig, ax = plt.subplots(figsize=(8, 6))
sns.boxplot(x=var2, y=output, data=df)
ax.set_ylim(0, 800000)
ax.set_title('Boxplot: OverallQual vs SalePrice')
ax.set_xlabel('Overall Quality')
ax.set_ylabel('Sale Price')
plt.grid(True, alpha=0.3)
plt.show()

print("Между параметрами OverallQual и SalePrice построен boxplot.")
print("Есть выбросы, особенно в категориях с высоким качеством.")

# Boxplot для YearBuilt
var3 = 'YearBuilt'
fig, ax = plt.subplots(figsize=(16, 8))
sns.boxplot(x=var3, y=output, data=df)
ax.set_ylim(0, 800000)
ax.set_title('Boxplot: YearBuilt vs SalePrice')
ax.set_xlabel('Year Built')
ax.set_ylabel('Sale Price')
plt.xticks(rotation=90)
plt.grid(True, alpha=0.3)
plt.show()

# Тепловая карта корреляций
print("\nТепловая карта корреляционной матрицы:")
corrmat = df.select_dtypes(include=[np.number]).corr()

fig, ax = plt.subplots(figsize=(12, 9))
sns.heatmap(corrmat, vmax=.8, square=True, ax=ax, cmap='coolwarm')
plt.title('Корреляционная матрица числовых признаков')
plt.show()

# Топ-10 коррелирующих признаков
k = 10
top10_attr = corrmat.nlargest(k, output).index
top10_mat = corrmat.loc[top10_attr, top10_attr]

fig, ax = plt.subplots(figsize=(8, 6))
sns.set(font_scale=1.25)
sns.heatmap(top10_mat, annot=True, annot_kws={'size': 10}, square=True, cmap='coolwarm')
plt.title('Топ-10 признаков, наиболее коррелирующих с SalePrice')
plt.tight_layout()
plt.show()

print("\nОбнаружено:")
print("1. OverallQual и GrLivArea имеют сильную корреляцию с SalePrice")
print("2. GarageCars и GarageArea сильно коррелируют между собой и с SalePrice")
print("3. TotalBsmtSF сильно коррелирует с SalePrice")
print("4. YearBuilt показывает умеренную корреляцию с ценой")

# Матрица графиков
print("\nГрафическая матрица выбранных признаков:")
var_set = ['SalePrice', 'OverallQual', 'GrLivArea', 'GarageCars', 'TotalBsmtSF', 'FullBath', 'YearBuilt']

sns.set(font_scale=1.25)
pairplot = sns.pairplot(df[var_set], diag_kind='kde')
pairplot.fig.suptitle('Матрица графиков выбранных признаков', y=1.02)
plt.tight_layout()
plt.show()

print("\n" + "=" * 80)
print("ВЫПОЛНЕНИЕ ЗАДАНИЯ ЗАВЕРШЕНО")
print("=" * 80)
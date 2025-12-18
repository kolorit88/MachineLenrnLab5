import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Загрузка данных и вывод первых 10 записей
df = pd.read_csv('train_and_test2.csv')
print("Первые 10 записей набора данных:")
print(df.head(10))
print("\n" + "=" * 80 + "\n")

# 2. Описание данных: признаки, их тип и возможные значения
print("Описание набора данных:")
print(f"Размер данных: {df.shape[0]} строк, {df.shape[1]} столбцов")

# Информация о типах данных
print("\nТипы данных и количество ненулевых значений:")
print(df.info())

# Основные статистики для числовых признаков
print("\nОсновные статистики для числовых признаков:")
print(df.describe())

# Для категориальных признаков проверим уникальные значения
print("\nПримеры категориальных признаков и их уникальные значения:")
categorical_candidates = ['Sex', 'Embarked', 'Pclass']  # Пример: уточните по вашим данным
for col in categorical_candidates:
    if col in df.columns:
        print(f"{col}: {df[col].unique()[:10]}")  # Первые 10 уникальных значений
print("\n" + "=" * 80 + "\n")

# 3. Классификация признаков
quantitative = []
ordinal = []
nominal = []

for col in df.columns:
    if np.issubdtype(df[col].dtype, np.number):
        quantitative.append(col)
    else:
        # Определяем порядковые и номинальные категориальные признаки
        # Pclass (класс билета) и SibSp (число родственников) могут считаться порядковыми
        if col in ['Pclass', 'SibSp', 'Parch']:
            ordinal.append(col)
        else:
            nominal.append(col)

print("Классификация признаков:")
print(f"Количественные (числовые): {quantitative[:10]}")  # Показываем первые 10
print(f"Качественные порядковые: {ordinal}")
print(f"Качественные номинальные: {nominal}")
print("\n" + "=" * 80 + "\n")

# 4. Параметры описательной статистики и анализ выбросов
# Выберем для примера количественный признак 'Fare' (цена билета) и категориальный 'Sex' (пол)
quantitative_feature = 'Fare'
categorical_feature = 'Sex'

if quantitative_feature in df.columns:
    print(f"Статистики для количественного признака '{quantitative_feature}':")
    stats = df[quantitative_feature].describe()
    print(stats)

    # Анализ выбросов с использованием IQR
    Q1 = df[quantitative_feature].quantile(0.25)
    Q3 = df[quantitative_feature].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    outliers = df[(df[quantitative_feature] < lower_bound) | (df[quantitative_feature] > upper_bound)][
        quantitative_feature]

    print(f"\nАнализ выбросов для '{quantitative_feature}':")
    print(f"Границы выбросов (IQR метод): [{lower_bound:.2f}, {upper_bound:.2f}]")
    print(f"Количество выбросов: {len(outliers)}")
    if len(outliers) > 0:
        print(f"Примеры значений-выбросов: {outliers.head().values}")
        print("Выбросы могут быть вызваны экстремально дорогими или дешевыми билетами.")
    else:
        print("Выбросы не обнаружены.")
else:
    print(f"Признак '{quantitative_feature}' не найден в данных.")

if categorical_feature in df.columns:
    print(f"\nСтатистики для категориального признака '{categorical_feature}':")
    value_counts = df[categorical_feature].value_counts()
    print(value_counts)

    # Группировка данных по категориальному признаку
    print(f"\nГруппировка по '{categorical_feature}' может быть полезна для анализа выживаемости.")
    # Пример: средняя выживаемость по группам
    if 'Survived' in df.columns:
        grouped_survival = df.groupby(categorical_feature)['Survived'].mean()
        print(f"Средняя выживаемость по группам '{categorical_feature}':")
        print(grouped_survival)
        print("Эта группировка интересна, так как показывает различия в выживаемости между полами.")
else:
    print(f"Признак '{categorical_feature}' не найден в данных.")

print("\n" + "=" * 80 + "\n")

# 5. Построение графиков
# Настройка стиля графиков
plt.style.use('seaborn-v0_8-darkgrid')

# Графики для количественных признаков
if quantitative_feature in df.columns:
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle(f'Визуализация количественного признака: {quantitative_feature}', fontsize=16)

    # Гистограмма
    axes[0, 0].hist(df[quantitative_feature].dropna(), bins=30, edgecolor='black', alpha=0.7)
    axes[0, 0].set_title('Гистограмма распределения')
    axes[0, 0].set_xlabel(quantitative_feature)
    axes[0, 0].set_ylabel('Частота')

    # Ящик с усами (box plot)
    axes[0, 1].boxplot(df[quantitative_feature].dropna())
    axes[0, 1].set_title('Ящик с усами (Box Plot)')
    axes[0, 1].set_ylabel(quantitative_feature)

    # График плотности (KDE)
    df[quantitative_feature].dropna().plot(kind='kde', ax=axes[1, 0])
    axes[1, 0].set_title('График плотности (KDE)')
    axes[1, 0].set_xlabel(quantitative_feature)
    axes[1, 0].set_ylabel('Плотность')

    # Q-Q plot (для проверки нормальности)
    from scipy import stats

    stats.probplot(df[quantitative_feature].dropna(), dist="norm", plot=axes[1, 1])
    axes[1, 1].set_title('Q-Q plot (сравнение с нормальным распределением)')

    plt.tight_layout()
    plt.show()

    print("Визуализации для количественных признаков:")
    print("1. Гистограмма: показывает частоту значений в интервалах, позволяет оценить форму распределения.")
    print("2. Ящик с усами: отображает медиану, квартили и выбросы, полезен для анализа разброса данных.")
    print("3. График плотности: сглаженная версия гистограммы, показывает форму распределения.")
    print("4. Q-Q plot: сравнивает распределение с нормальным, помогает оценить отклонение от нормальности.")

# Графики для категориальных признаков
if categorical_feature in df.columns:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle(f'Визуализация категориального признака: {categorical_feature}', fontsize=16)

    # Столбчатая диаграмма
    value_counts = df[categorical_feature].value_counts()
    axes[0].bar(value_counts.index.astype(str), value_counts.values, alpha=0.7, edgecolor='black')
    axes[0].set_title('Столбчатая диаграмма')
    axes[0].set_xlabel(categorical_feature)
    axes[0].set_ylabel('Количество')

    # Круговая диаграмма
    axes[1].pie(value_counts.values, labels=value_counts.index.astype(str), autopct='%1.1f%%', startangle=90)
    axes[1].set_title('Круговая диаграмма')

    plt.tight_layout()
    plt.show()

    print("\nВизуализации для категориальных признаков:")
    print("1. Столбчатая диаграмма: показывает абсолютные количества по категориям.")
    print("2. Круговая диаграмма: показывает пропорции (доли) категорий в процентах.")

# Графики для пар признаков (например, Fare vs Age)
if all(col in df.columns for col in ['Fare', 'Age']):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle('Визуализация пары признаков: Fare (цена) vs Age (возраст)', fontsize=16)

    # Точечный график
    axes[0].scatter(df['Age'], df['Fare'], alpha=0.5)
    axes[0].set_title('Точечный график')
    axes[0].set_xlabel('Age')
    axes[0].set_ylabel('Fare')

    # Hexbin plot (для больших наборов данных)
    hb = axes[1].hexbin(df['Age'], df['Fare'], gridsize=30, cmap='Blues')
    axes[1].set_title('Hexbin plot (плотность точек)')
    axes[1].set_xlabel('Age')
    axes[1].set_ylabel('Fare')
    plt.colorbar(hb, ax=axes[1])

    plt.tight_layout()
    plt.show()

    print("\nВизуализации для пар признаков:")
    print("1. Точечный график: показывает связь между двумя переменными, помогает выявить корреляции.")
    print("2. Hexbin plot: полезен при большом количестве точек, показывает плотность распределения.")

print("\n" + "=" * 80 + "\n")

# 6. Корреляционный анализ
print("Корреляционный анализ (матрица корреляций):")

# Выбираем только числовые признаки для корреляционного анализа
numeric_df = df.select_dtypes(include=[np.number])

if numeric_df.shape[1] > 1:
    # Рассчитываем корреляционную матрицу
    corr_matrix = numeric_df.corr()

    # Визуализация тепловой карты корреляций
    plt.figure(figsize=(12, 8))
    sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap='coolwarm', center=0,
                square=True, linewidths=0.5, cbar_kws={"shrink": 0.8})
    plt.title('Тепловая карта корреляционной матрицы', fontsize=16)
    plt.tight_layout()
    plt.show()

    # Поиск сильно коррелирующих пар признаков (|correlation| > 0.5)
    print("Сильно коррелирующие пары признаков (|correlation| > 0.5):")
    strong_corr_pairs = []
    for i in range(len(corr_matrix.columns)):
        for j in range(i + 1, len(corr_matrix.columns)):
            if abs(corr_matrix.iloc[i, j]) > 0.5:
                strong_corr_pairs.append((
                    corr_matrix.columns[i],
                    corr_matrix.columns[j],
                    corr_matrix.iloc[i, j]
                ))

    if strong_corr_pairs:
        for pair in strong_corr_pairs:
            print(f"{pair[0]} и {pair[1]}: {pair[2]:.3f}")
    else:
        print("Нет сильно коррелирующих пар признаков (|correlation| > 0.5).")

    print("\nИнтерпретация корреляций:")
    print("1. Корреляции близкие к +1: прямая сильная связь (рост одного признака ведет к росту другого).")
    print("2. Корреляции близкие к -1: обратная сильная связь (рост одного признака ведет к уменьшению другого).")
    print("3. Корреляции близкие к 0: слабая или отсутствующая линейная связь.")
else:
    print("Недостаточно числовых признаков для корреляционного анализа.")
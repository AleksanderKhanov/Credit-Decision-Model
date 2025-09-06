# Импортируем необходимые библиотеки
import pandas as pd
from datetime import datetime
import seaborn as sns
import matplotlib.pyplot as plt
import tensorflow as tf
import tensorflow_datasets as tfds
import kagglehub
#скачиваем датасет
path = kagglehub.dataset_download('lorenzozoppelletto/financial-risk-for-loan-approval', force_download=True)  # Загрузка датасета
#print("Path to dataset files:", path)  # Вывод пути к файлам
file_path = path + "/Loan.csv"  # Формирование полного пути
df = pd.read_csv(file_path) # Чтение CSV файла

# Изменение названий столбцов на русские
# Список новых названий столбцов на русском.
df.columns = ['Дата подачи заявки','Возраст','Годовой доход','Кредитный рейтинг','Статус занятости','Уровень образования',
               'Опыт работы','Сумма кредита','Срок кредита','Семейное положение','Количество иждивенцев','Статус владения жильем',
               'Ежемесячные платежи по долгам','Коэффициент использования кредитной карты','Количество открытых кредитных линий',
               'Количество кредитных запросов','Коэффициент долг/доход','История банкротства','Цель кредита','Предыдущие дефолты по кредитам',
               'История платежей','Продолжительность кредитной истории','Баланс сберегательного счета','Баланс текущего счета','Общие активы',
               'Общие обязательства','Ежемесячный доход','История оплаты коммунальных услуг','Стаж работы','Чистый капитал','Базовая процентная ставка',
               'Процентная ставка','Ежемесячный платеж по кредиту','Общий коэффициент долг/доход','Одобрение кредита','Рейтинг риска']

# Первый взгляд на данные  # Первичный осмотр
print(f"Размер датасета: {df.shape}")  # Вывод размерности
df.head()  # Показать первые 5 строк

# Проверка общей информации о датасете  # Информация о данных
df.info()  # Вывод информации о DataFrame
df.describe().transpose()  # Транспонированная статистика


# Статистическое описание числовых признаков  # Описательная статистика
df.describe().transpose()  # Транспонированная статистика
# Гистограмма каждой переменной
plt.figure(figsize=(18, 10))
cols = list(df.select_dtypes(['number']).columns)
for i, col in enumerate(cols):
    plt.subplot(len(cols)//3 + 1, 3, i+1)
    sns.histplot(data=df, x=col, bins=30, kde=True)
    plt.ylabel('Кол-во')
    plt.title(f'Распределение {col}')
plt.tight_layout()
plt.show()

# Корреляционная матрица
# Выбор только числовых столбцов
numeric_df = df.select_dtypes(include=['number'])
# Расчёт корреляционной матрицы
corr_matrix = numeric_df.corr(method="pearson")
# Отображение тепловой карты корреляции
# Увеличение размера фигуры
plt.figure(figsize=(17, 17))
sns.heatmap(corr_matrix, annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Матрица корреляции")
plt.show()

# Список всех столбцов
# Список столбцов, которые нужно сохранить
keep_columns = ['Возраст', 'Годовой доход', 'Кредитный рейтинг', 'Опыт работы', 'Сумма кредита', 'Общие активы', 'Ежемесячный доход', 'Чистый капитал',
                'Базовая процентная ставка', 'Процентная ставка', 'Ежемесячный платеж по кредиту', 'Общий коэффициент долг/доход', 'Одобрение кредита', 'Рейтинг риска']

all_columns = ['Дата подачи заявки', 'Возраст', 'Годовой доход', 'Кредитный рейтинг', 'Статус занятости', 'Уровень образования',
               'Опыт работы', 'Сумма кредита', 'Срок кредита', 'Семейное положение', 'Количество иждивенцев', 'Статус владения жильем',
               'Ежемесячные платежи по долгам', 'Коэффициент использования кредитной карты', 'Количество открытых кредитных линий',
               'Количество кредитных запросов', 'Коэффициент долг/доход', 'История банкротства', 'Цель кредита', 'Предыдущие дефолты по кредитам',
               'История платежей', 'Продолжительность кредитной истории', 'Баланс сберегательного счета', 'Баланс текущего счета', 'Общие активы',
               'Общие обязательства', 'Ежемесячный доход', 'История оплаты коммунальных услуг', 'Стаж работы', 'Чистый капитал', 'Базовая процентная ставка',
               'Процентная ставка', 'Ежемесячный платеж по кредиту', 'Общий коэффициент долг/доход', 'Одобрение кредита', 'Рейтинг риска']

# Определяем столбцы для удаления
drop_columns = [col for col in all_columns if col not in keep_columns]

print (drop_columns)

# На основе анализа данных, оставляем только значимые столбцы для показателя - "Одобрение кредита"
# Список незначимых столбцов
drop_columns = ['Дата подачи заявки', 'Статус занятости', 'Уровень образования', 'Срок кредита', 'Семейное положение', 'Количество иждивенцев', 'Статус владения жильем',
               'Ежемесячные платежи по долгам', 'Коэффициент использования кредитной карты', 'Количество открытых кредитных линий',
               'Количество кредитных запросов', 'Коэффициент долг/доход', 'История банкротства', 'Цель кредита', 'Предыдущие дефолты по кредитам',
               'История платежей', 'Продолжительность кредитной истории', 'Баланс сберегательного счета', 'Баланс текущего счета',
               'Общие обязательства', 'История оплаты коммунальных услуг', 'Стаж работы']
df.drop(drop_columns, axis=1, inplace=True) # Удаление столбцов
print(list(df.columns))

# Разделение данных на входные и выходные сигналы
# Входные сигналы (признаки)
X = df.drop('Одобрение кредита', axis=1)  # Убираем целевую переменную из признаков
# Выходные сигналы (целевая переменная)
y = df['Одобрение кредита']  # Целевая переменная

from sklearn.model_selection import train_test_split
# Разделение данных на обучающее и тестовое множества
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
# Вывод размеров обучающего и тестового множеств
print(f"Размер обучающего множества: {X_train.shape}")
print(f"Размер тестового множества: {X_test.shape}")

# Проверка общей информации о датасете  # Информация о данных
df.info()  # Вывод информации о DataFrame

from sklearn.ensemble import GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier

# Разделение данных на входные и выходные сигналы
X = df.drop('Одобрение кредита', axis=1)  # Убираем целевую переменную из признаков
y = df['Одобрение кредита']  # Целевая переменная

# Разделение данных на обучающее и тестовое множества
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Обучение моделей

# Gradient Boosting Classifier
gbc = GradientBoostingClassifier()
gbc.fit(X_train, y_train)
y_pred_gbc = gbc.predict(X_test)

# SVC
svc = SVC()
svc.fit(X_train, y_train)
y_pred_svc = svc.predict(X_test)

# Random Forest Classifier
rfc = RandomForestClassifier()
rfc.fit(X_train, y_train)
y_pred_rfc = rfc.predict(X_test)

# MLPClassifier
mlp = MLPClassifier()
mlp.fit(X_train, y_train)
y_pred_mlp = mlp.predict(X_test)


from sklearn.model_selection import cross_val_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report
# Список моделей
models = [
    ('Gradient Boosting Classifier', gbc),
    ('SVC', svc),
    ('Random Forest Classifier', rfc),
    ('MLPClassifier', mlp)]

# Построение матрицы путаницы для каждой модели
for name, model in models:
    # Предсказания на тестовом множестве
    y_pred = model.predict(X_test)

    # Матрица путаницы
    cm = confusion_matrix(y_test, y_pred)

    # Визуализация матрицы путаницы
    plt.figure(figsize=(6, 4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False)
    plt.xlabel('Predicted Labels')
    plt.ylabel('True Labels')
    plt.title(f'Confusion Matrix for {name}')
    plt.show()

    # Отчет по классификации
    print(classification_report(y_test, y_pred, digits=3))
    print("---" * 20)

# Ваши данные для предсказания
# Значения на ввод (памятка)
import numpy as np
import warnings
warnings.filterwarnings('ignore')
# Цикл для опроса пользователя с информационным текстом для ввода (расскоментировать в рабочей версии програмы)
'''
values = []
for explanation in X.columns:
    while True:
        try:
            value = float(input(f"{explanation}: "))
            break
        except ValueError:
            print("Некорректный ввод. Повторите попытку.")

    values.append(value)
'''values = [25, 100000, 650, 10, 5000, 100000, 25000, 0, 0.3 , 0.3, 2000, 0, 30] # Тестовый список значнией(Закомментировать при использовании в рабочей версии программы)

# Ваш подготовленный массив данных
your_data = np.array(values).reshape(1, -1)

# Предсказание
prediction = gbc.predict(your_data)


# Преобразование числового значения в текст
if prediction[0] == 1:
    result = "Кредит одобрен"
else:
    result = "В кредите отказано"
# Вывод результата
print(f"Решение по выдаче кредита: {result}","\n")

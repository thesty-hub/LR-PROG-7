import tkinter as tk                                                          
from tkinter import ttk, filedialog, messagebox                               
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk  
import matplotlib.pyplot as plt                                               
import seaborn as sns                                                      
import pandas as pd                                                        
import numpy as np                                                       
from datetime import datetime, timedelta                               


# ==================== БЛОК 1: ГЕНЕРАЦИЯ И ПОДГОТОВКА ДАННЫХ ====================

np.random.seed(31)                               # Фиксация генератора случайных чисел для воспроизводимости результатов
df = pd.DataFrame({                              # Создание DataFrame с исходными данными ЭКГ
    'ts': np.arange(5000),                       # Временная метка (0-4999)
    'pat_id': np.random.randint(1, 51, 5000),    # ID пациента (1-50)
    'rr': np.random.uniform(0.4, 1.8, 5000),     # Интервал RR (0.4-1.8 с)
    'amp': np.random.normal(1.0, 0.3, 5000),     # Амплитуда сигнала (норм. распр.)
    'noise': np.random.exponential(0.5, 5000),   # Уровень помех (экспон. распр.)
    'status': np.random.choice([0,1,2], 5000)    # Статус регистрации (0,1,2)
})

df['rr'] = df['rr'].clip(0.3, 2.0)               # Ограничение интервала RR физиологическими пределами (0.3-2.0 с)
df['noise'] = df['noise'].clip(0, None)          # Замена отрицательных значений помех на 0
q1 = df['amp'].quantile(0.25)                    # Расчёт первого квартиля амплитуды для выявления выбросов
q3 = df['amp'].quantile(0.75)                    # Расчёт третьего квартиля амплитуды
iqr = q3 - q1                                    # Вычисление межквартильного размаха (IQR)
df['amp'] = df['amp'].clip(q1 - 1.5*iqr, q3 + 1.5*iqr)  # Ограничение амплитуды по методу IQR (удаление артефактов)

df['date'] = [datetime(2025,1,1) + timedelta(seconds=int(t*30)) for t in df['ts']]  # Генерация date на основе временной метки (шаг 30 секунд)
df['time_of_day'] = pd.cut(df['date'].dt.hour, bins=[0,5,12,18,24], labels=['ночь','утро','день','вечер']) # Категоризация времени суток
df['arrhythmia_type'] = pd.cut(df['rr'], bins=[0,0.6,1.2,3], labels=['тахикардия','норма','брадикардия'])  # Классификация типа аритмии по RR
df['electrode_quality'] = pd.cut(df['noise'], bins=[0,0.3,0.7,10], labels=['хорошее','среднее','плохое'])  # Оценка качества электродов по уровню помех
df_raw = df.copy()     # Создание неизменяемой копии исходных данных для фильтрации



# ==================== БЛОК 2: ГЛОБАЛЬНЫЕ НАСТРОЙКИ И ПЕРЕМЕННЫЕ ====================

plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans']  # Установка шрифтов для корректного отображения кириллицы
plt.rcParams['axes.unicode_minus'] = False                  # Включение поддержки отрицательных чисел на осях
sns.set_theme(style="whitegrid")                            # Установка стиля оформления графиков (белая сетка)
fig = plt.Figure(figsize=(9,5.5), dpi=100)                  # Создание фигуры для графиков
current_chart = "line"                                      # Переменная для хранения текущего типа графика



# ==================== БЛОК 3: ФУНКЦИЯ ФИЛЬТРАЦИИ ДАННЫХ ====================

def get_data():                                                          # Функция применяет фильтры по пациенту и диапазону RR
    data = df_raw                                                        # Начинаем с копии исходных данных
    if patient_var.get() != "Все":                                       # Если выбран конкретный пациент (не "Все")
        data = data[data['pat_id'] == int(patient_var.get())]            # Фильтруем данные по ID пациента
    rr_min = rr_slider.get() / 100                                       # Получаем значение мин. RR из слайдера (делим на 100, т.к. слайдер 30-200)
    rr_max = rr_slider2.get() / 100                                      # Получаем значение макс. RR из второго слайдера
    return data[(data['rr'] >= rr_min) & (data['rr'] <= rr_max)].copy()  # Фильтруем по диапазону RR и возвращаем копию



# ==================== БЛОК 4: ФУНКЦИИ ОТРИСОВКИ ГРАФИКОВ ====================

def plot_line():                                                              # Отрисовка линейного графика динамики сердечного ритма
    fig.clear()                                                               # Очищаем фигуру от предыдущих графиков
    ax = fig.add_subplot(111)                                                 # Создаём область для рисования (1x1 сетка, единственный график)
    data = get_data()                                                         # Получаем отфильтрованные данные
    if data.empty:                                                            # Проверка: если данных нет
        ax.text(0.5,0.5,"Нет данных", ha='center', transform=ax.transAxes)    # Выводим сообщение об отсутствии данных
    else:                                                                     # Если данные есть
        grouped = data.groupby('ts')['rr'].mean().reset_index().sort_values('ts') # Группируем по времени, вычисляем средний RR
        if smooth_var.get():                                                  # Проверяем, включено ли скользящее среднее
            y = grouped['rr'].rolling(5, min_periods=1).mean()                # Вычисляем скользящее среднее с окном 5
            ax.plot(grouped['ts'], y, color='blue', label='Скользящее среднее')  # Строим сглаженный график
        else:                                                                 # Если скользящее среднее выключено
            ax.plot(grouped['ts'], grouped['rr'], color='blue', label='Средний RR')  # Строим обычный график
        ax.set_xlabel('Время')                                                # Подпись оси X
        ax.set_ylabel('RR, с')                                                # Подпись оси Y
        ax.set_title('Динамика сердечного ритма')                             # Заголовок графика
        ax.legend()                                                           # Отображение легенды
    fig.tight_layout()        # Автоматическая подгонка элементов на фигуре
    canvas.draw_idle()        # Обновление холста (асинхронная перерисовка)

def plot_bar():               # Отрисовка столбчатой диаграммы средней амплитуды по типам аритмии
    fig.clear()                                                               # Очищаем фигуру от предыдущих графиков
    ax = fig.add_subplot(111)                                                 # Создаём область для рисования
    data = get_data()                                                         # Получаем отфильтрованные данные
    if data.empty:                                                            # Проверка наличия данных
        ax.text(0.5,0.5,"Нет данных", ha='center', transform=ax.transAxes)    # Сообщение об отсутствии данных
    else:                                                                     # Если данные есть
        agg = data.groupby('arrhythmia_type', observed=False)['amp'].mean().reset_index()  # Агрегация: средняя амплитуда по типам аритмии
        sns.barplot(data=agg, x='arrhythmia_type', y='amp', ax=ax, palette='viridis')  # Построение столбчатой диаграммы
        ax.set_title('Средняя амплитуда по типам аритмии')                    # Заголовок графика
        ax.set_xlabel('Тип аритмии')                                          # Подпись оси X
        ax.set_ylabel('Амплитуда, мВ')                                        # Подпись оси Y
    fig.tight_layout()                                                        # Автоматическая подгонка элементов
    canvas.draw_idle()                                                        # Обновление холста

def plot_scatter():                    # Отрисовка точечной диаграммы зависимости RR от амплитуды
    fig.clear()                        # Очищаем фигуру
    ax = fig.add_subplot(111)          # Создаём область для рисования
    data = get_data()                  # Получаем отфильтрованные данные
    if data.empty:                     # Проверка наличия данных
        ax.text(0.5,0.5,"Нет данных", ha='center', transform=ax.transAxes)    # Сообщение об отсутствии данных
    else:                                                                     # Если данные есть
        sns.scatterplot(data=data, x='rr', y='amp', hue='electrode_quality', ax=ax, alpha=0.6)  # Построение точечной диаграммы
        ax.set_title('RR vs Амплитуда') # Заголовок графика
        ax.set_xlabel('RR, с')          # Подпись оси X
        ax.set_ylabel('Амплитуда, мВ')  # Подпись оси Y
    fig.tight_layout()                  # Автоматическая подгонка элементов
    canvas.draw_idle()                  # Обновление холста

def plot_heatmap():                     # Отрисовка тепловой карты корреляции числовых параметров ЭКГ
    fig.clear()                         # Очищаем фигуру
    ax = fig.add_subplot(111)           # Создаём область для рисования
    data = get_data()                   # Получаем отфильтрованные данные
    if data.empty:                      # Проверка наличия данных
        ax.text(0.5,0.5,"Нет данных", ha='center', transform=ax.transAxes)    # Сообщение об отсутствии данных
    else:                                                                     # Если данные есть
        sns.heatmap(data[['rr','amp','noise','status']].corr(), annot=True, cmap='coolwarm', center=0, ax=ax)  # Расчёт корреляции и построение тепловой карты
        ax.set_title('Корреляционная матрица')                                # Заголовок графика
    fig.tight_layout()                                                        # Автоматическая подгонка элементов
    canvas.draw_idle()                                                        # Обновление холста



# ==================== БЛОК 5: ФУНКЦИИ УПРАВЛЕНИЯ ИНТЕРФЕЙСОМ ====================

def refresh():                              # Обновление текущего графика в зависимости от выбранного типа
    if current_chart == "line":             # Если выбран линейный график
        plot_line()                         # Вызов функции отрисовки линейного графика
    elif current_chart == "bar":            # Если выбран столбчатый график
        plot_bar()                          # Вызов функции отрисовки столбчатой диаграммы
    elif current_chart == "scatter":        # Если выбран точечный график
        plot_scatter()                      # Вызов функции отрисовки точечной диаграммы
    elif current_chart == "heatmap":        # Если выбрана тепловая карта
        plot_heatmap()                      # Вызов функции отрисовки тепловой карты

def set_chart(c):                           # Переключение типа графика и его обновление
    global current_chart                    # Объявляем переменную как глобальную для изменения
    current_chart = c                       # Устанавливаем новый тип графика
    refresh()                               # Обновляем отображение

def export():                               # Экспорт текущего графика в файл PNG или PDF
    path = filedialog.asksaveasfilename(defaultextension=".png", filetypes=[("PNG","*.png"),("PDF","*.pdf")])  # Открытие диалога сохранения файла
    if path:                                                                  # Если пользователь выбрал путь (не отменил диалог)
        fig.savefig(path, dpi=300, bbox_inches='tight')                       # Сохранение фигуры с разрешением 300 dpi
        messagebox.showinfo("Экспорт", "Сохранено!")                          # Показ информационного сообщения об успешном сохранении



# ==================== БЛОК 6: ПОСТРОЕНИЕ ГРАФИЧЕСКОГО ИНТЕРФЕЙСА ===================

root = tk.Tk()              # Создание главного окна приложения
root.title("ЭКГ-дашборд")   # Установка заголовка окна
root.geometry("1300x750")   # Установка размера окна (ширина 1300, высота 750 пикселей)



# -------------------- ХОЛСТ ДЛЯ ГРАФИКОВ --------------------

frame = tk.Frame(root, bg='white', relief=tk.SUNKEN, bd=1)                    # Создание рамки для размещения графика
frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)                        # Размещение рамки с возможностью растяжения по всем направлениям
canvas = FigureCanvasTkAgg(fig, master=frame)                                 # Создание адаптера для встраивания фигуры Matplotlib в Tkinter
canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)                        # Получение виджета Tkinter и его размещение с растяжением
NavigationToolbar2Tk(canvas, frame).pack(side=tk.TOP, fill=tk.X)              # Добавление панели инструментов Matplotlib (Zoom, Pan, Save)


# -------------------- ПАНЕЛЬ УПРАВЛЕНИЯ --------------------

ctrl = tk.Frame(root, bg="#e0e4e8", relief=tk.RAISED, bd=1)                   # Создание рамки для элементов управления
ctrl.pack(fill=tk.X, padx=10, pady=5)                                         # Размещение панели управления в верхней части окна


# -------------------- ПЕРЕМЕННЫЕ ДЛЯ ВИДЖЕТОВ --------------------

patient_var = tk.StringVar(value="Все")                                       # Переменная для хранения выбранного пациента (по умолчанию "Все")
smooth_var = tk.BooleanVar(value=False)                                       # Переменная для состояния чекбокса скользящего среднего (по умолчанию выключено)
rr_slider = tk.Scale(ctrl, from_=30, to=200, orient=tk.HORIZONTAL, length=100)  # Создание ползунка для минимального значения RR
rr_slider2 = tk.Scale(ctrl, from_=30, to=200, orient=tk.HORIZONTAL, length=100) # Создание ползунка для максимального значения RR
rr_slider.set(40)                                                             # Установка начального значения минимального RR (0.4 секунды)
rr_slider2.set(180)                                                           # Установка начального значения максимального RR (1.8 секунды)


# -------------------- КНОПКИ ВЫБОРА ТИПА ГРАФИКА --------------------

buttons = [("Линейный","line","#4CAF50"), ("Столбчатый","bar","#2196F3"), ("Точечный","scatter","#FF9800"), ("Тепловая карта","heatmap","#9C27B0")]  # Список кнопок: (текст, идентификатор, цвет фона)
for text, chart, color in buttons:                                            # Цикл создания кнопок
    tk.Button(ctrl, text=text, command=lambda c=chart: set_chart(c), bg=color, fg="white", width=14).pack(side=tk.LEFT, padx=4, pady=5)  # Создание кнопки с цветным фоном и привязкой к функции переключения


# -------------------- ФИЛЬТР ПО ПАЦИЕНТУ --------------------

tk.Label(ctrl, text="Пациент:", bg="#e0e4e8").pack(side=tk.LEFT, padx=(10,2)) # Метка "Пациент"
patients = ["Все"] + sorted(df_raw['pat_id'].unique())                         # Получение списка уникальных ID пациентов
cb = ttk.Combobox(ctrl, textvariable=patient_var, values=patients, width=8, state="readonly")  # Создание выпадающего списка с выбором пациента
cb.pack(side=tk.LEFT, padx=2)                                                 # Размещение комбобокса
cb.bind("<<ComboboxSelected>>", lambda e: refresh())                          # Привязка события выбора к обновлению графика


# -------------------- ФИЛЬТР ПО ДИАПАЗОНУ RR --------------------

tk.Label(ctrl, text="RR от:", bg="#e0e4e8").pack(side=tk.LEFT, padx=(10,2))   # Метка "RR от:"
rr_slider.pack(side=tk.LEFT, padx=2)                                          # Размещение первого ползунка
rr_slider.config(command=lambda x: refresh())                                 # Привязка изменения положения ползунка к обновлению графика
tk.Label(ctrl, text="до:", bg="#e0e4e8").pack(side=tk.LEFT, padx=(5,2))       # Метка "до:"
rr_slider2.pack(side=tk.LEFT, padx=2)                                         # Размещение второго ползунка
rr_slider2.config(command=lambda x: refresh())                                # Привязка изменения положения ползунка к обновлению графика


# -------------------- ЧЕКБОКС И ДОПОЛНИТЕЛЬНЫЕ КНОПКИ --------------------

tk.Checkbutton(ctrl, text="Скользящее среднее", variable=smooth_var, command=refresh, bg="#e0e4e8").pack(side=tk.LEFT, padx=10)  # Чекбокс для включения/выключения скользящего среднего
tk.Button(ctrl, text="Обновить", command=refresh, width=10, bg="#607D8B", fg="white").pack(side=tk.RIGHT, padx=4, pady=5)  # Кнопка принудительного обновления графика
tk.Button(ctrl, text="Экспорт", command=export, width=10, bg="#795548", fg="white").pack(side=tk.RIGHT, padx=4, pady=5)  # Кнопка экспорта графика в файл


# ==================== БЛОК 7: ЗАПУСК ПРИЛОЖЕНИЯ ====================

refresh()           # Первоначальная отрисовка графика (линейный по умолчанию)
root.mainloop()     # Запуск главного цикла

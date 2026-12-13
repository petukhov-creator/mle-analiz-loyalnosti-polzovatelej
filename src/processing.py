import os
import pandas as pd
import numpy as np
import phik

from dotenv import load_dotenv
from sqlalchemy import create_engine, URL


class DataProcessor:

    def __init__(self, data_path, rates_path):
        self.data_path = data_path
        self.rates_path = rates_path
        self.df = None
        self.tenge_df = None
        self.user_profile = None
        self.initial_rows = 0

    def export_data(self):
        # Загружаем переменные окружения
        load_dotenv(dotenv_path = '.env', override = True)

        # Формируем параметры подключения
        url = URL.create(
            drivername = 'postgresql+psycopg2',
            username = os.getenv('DB_USER'),
            password = os.getenv('DB_PWD'),
            host = os.getenv('DB_HOST'),
            port = int(os.getenv('DB_PORT')),
            database = os.getenv('DB_NAME')
        )

        # Создаём подключение к базе данных
        engine = create_engine(
            url,
            connect_args = {
                'sslmode': 'require',
                'connect_timeout': 15
            }
        )

        # SQL-запрос из первой части проекта
        query = '''
        WITH set_config_precode AS (
            SELECT set_config('synchronize_seqscans', 'off', true)
        )

        SELECT
            p.user_id,
            p.device_type_canonical,
            p.order_id,
            p.created_dt_msk,
            p.created_ts_msk,
            p.currency_code,
            p.revenue,
            p.tickets_count,
            (created_dt_msk::date - LAG(created_dt_msk::date)
                OVER (
                    PARTITION BY user_id
                    ORDER BY created_dt_msk
                )) AS days_since_prev,
            e.event_id,
            e.event_name_code AS event_name,
            e.event_type_main,
            p.service_name,
            r.region_name,
            c.city_name
        FROM afisha.purchases AS p
        INNER JOIN afisha.events AS e
            ON e.event_id = p.event_id
        INNER JOIN afisha.city AS c
            ON c.city_id = e.city_id
        INNER JOIN afisha.regions AS r
            ON r.region_id = c.region_id
        WHERE (p.device_type_canonical = 'mobile'
            OR p.device_type_canonical = 'desktop')
            AND e.event_type_main != 'фильм'
        ORDER BY p.user_id
        '''

        # Загружаем данные из базы
        print('Загрузка данных из базы данных...')

        try:
            df = pd.read_sql_query(query, con = engine)
        finally:
            engine.dispose()

        # Сохраняем исходные данные в CSV
        df.to_csv(self.data_path, index = False)

        print('Данные успешно выгружены')
        print('Количество заказов:', len(df))

    def load_data(self):
        # Выгружаем данные, если CSV ещё не создан
        if not os.path.exists(self.data_path):
            self.export_data()

        # Загружаем данные о заказах
        self.df = pd.read_csv(self.data_path)

        # Сохраняем первоначальное количество заказов
        self.initial_rows = len(self.df)

        return self.df

    def load_rates(self):
        # Загружаем данные о курсах валют
        self.tenge_df = pd.read_csv(self.rates_path)

        return self.tenge_df

    def preprocess_data(self):
        # Преобразуем типы данных столбцов с датами
        self.df['created_dt_msk'] = pd.to_datetime(
            self.df['created_dt_msk']
        )

        self.df['created_ts_msk'] = pd.to_datetime(
            self.df['created_ts_msk']
        )

        # Готовим справочник курсов валют
        rates = self.tenge_df.assign(
            data = pd.to_datetime(self.tenge_df['data']).dt.date,
            rate = self.tenge_df['curs'] / self.tenge_df['nominal']
        ).set_index('data')['rate']

        # Переводим выручку в рубли
        self.df['revenue_rub'] = np.where(
            self.df['currency_code'].str.upper() == 'KZT',
            self.df['revenue'] *
            self.df['created_dt_msk'].dt.date.map(rates),
            self.df['revenue']
        )

        # Переименовываем столбцы
        self.df = self.df.rename(columns = {
            'created_dt_msk': 'order_dt',
            'created_ts_msk': 'order_ts'
        })

        self.df['order_dt'] = self.df['order_dt'].dt.normalize()

        # Оптимизируем числовые типы данных
        self.df['tickets_count'] = pd.to_numeric(
            self.df['tickets_count'],
            downcast = 'integer'
        )

        self.df['order_id'] = self.df['order_id'].astype('int32')
        self.df['event_id'] = self.df['event_id'].astype('int32')

        self.df['days_since_prev'] = (
            self.df['days_since_prev'].astype('Int16')
        )

        # Оптимизируем категориальные типы данных
        columns = [
            'device_type_canonical',
            'currency_code',
            'event_type_main',
            'service_name',
            'region_name',
            'city_name'
        ]

        self.df[columns] = self.df[columns].astype('category')

        # Исключаем заказы с отрицательной и нулевой выручкой
        self.df = self.df[self.df['revenue_rub'] > 0].copy()

        # Определяем столбцы для проверки неявных дубликатов
        duplicate_columns = [
            'user_id',
            'order_ts',
            'device_type_canonical',
            'service_name',
            'event_id',
            'currency_code',
            'revenue',
            'revenue_rub',
            'tickets_count'
        ]

        # Удаляем неявные дубликаты
        self.df = self.df.sort_values('order_id').drop_duplicates(
            subset = duplicate_columns,
            keep = 'first'
        ).copy()

        # Фильтруем выбросы выручки по 99-му перцентилю
        revenue_limit = self.df['revenue_rub'].quantile(0.99)

        self.df = self.df[
            self.df['revenue_rub'] <= revenue_limit
        ].copy()

        # Сортируем данные по времени создания заказа
        self.df = self.df.sort_values(['user_id', 'order_ts'])

        # Пересчитываем интервалы между заказами
        self.df['days_since_prev'] = (
            self.df.groupby('user_id')['order_dt'].diff().dt.days
        ).astype('Int16')

        return self.df

    def create_user_profile(self):
        # Формируем профиль пользователя
        self.user_profile = self.df.groupby('user_id').agg(
            first_order_dt = ('order_dt', 'first'),
            last_order_dt = ('order_dt', 'last'),
            first_device = ('device_type_canonical', 'first'),
            first_region = ('region_name', 'first'),
            first_event_type = ('event_type_main', 'first'),
            total_orders = ('order_id', 'nunique'),
            avg_revenue_rub = ('revenue_rub', 'mean'),
            avg_days_since_prev = ('days_since_prev', 'mean')
        ).reset_index()

        # Добавляем бинарный признак повторных заказов
        self.user_profile['is_two'] = (
            self.user_profile['total_orders'] >= 2
        ).astype('int8')

        # Фильтруем выбросы по количеству заказов
        orders_limit = self.user_profile['total_orders'].quantile(0.99)

        self.user_profile = self.user_profile[
            self.user_profile['total_orders'] <= orders_limit
        ].copy()

        # Определяем день недели первого заказа
        weekdays = {
            0: 'Понедельник',
            1: 'Вторник',
            2: 'Среда',
            3: 'Четверг',
            4: 'Пятница',
            5: 'Суббота',
            6: 'Воскресенье'
        }

        self.user_profile['first_order_weekday'] = (
            self.user_profile['first_order_dt'].dt.dayofweek.map(weekdays)
        )

        return self.user_profile

    def calculate_preprocessing_stats(self):
        # Рассчитываем объём удалённых данных
        deleted_rows = self.initial_rows - len(self.df)

        deleted_share = round(
            deleted_rows / self.initial_rows * 100, 2
        )

        return {
            'Первоначальное количество заказов': self.initial_rows,
            'Количество заказов после предобработки': len(self.df),
            'Количество удалённых заказов': deleted_rows,
            'Доля удалённых заказов': f'{deleted_share} %'
        }

    def calculate_user_stats(self):
        # Отбираем заказы пользователей из итоговой выборки
        filtered_orders = self.df[
            self.df['user_id'].isin(self.user_profile['user_id'])
        ]

        # Рассчитываем основные показатели
        return_share = round(
            self.user_profile['is_two'].mean() * 100, 2
        )

        avg_revenue = round(
            filtered_orders['revenue_rub'].mean(), 2
        )

        avg_orders = round(
            self.user_profile['total_orders'].mean(), 2
        )

        median_orders = self.user_profile['total_orders'].median()

        avg_days = round(
            self.user_profile['avg_days_since_prev'].mean(), 2
        )

        median_days = round(
            self.user_profile['avg_days_since_prev'].median(), 2
        )

        return {
            'Количество пользователей': len(self.user_profile),
            'Доля вернувшихся пользователей': f'{return_share} %',
            'Средняя выручка с заказа': f'{avg_revenue} руб.',
            'Среднее количество заказов': avg_orders,
            'Медианное количество заказов': median_orders,
            'Среднее время между заказами': f'{avg_days} дней',
            'Медианное время между заказами': f'{median_days} дней'
        }

    def calculate_retention(self, column):
        # Рассчитываем количество пользователей и долю возвратов
        stats = self.user_profile.groupby(
            column,
            observed = True
        ).agg(
            total_users = ('user_id', 'count'),
            return_share = ('is_two', 'mean')
        )

        # Рассчитываем долю пользователей в каждом сегменте
        stats['users_share'] = (
            stats['total_users'] / len(self.user_profile) * 100
        ).round(2)

        # Переводим долю возвратов в проценты
        stats['return_share'] = (
            stats['return_share'] * 100
        ).round(2)

        # Сортируем по количеству пользователей
        stats = stats.sort_values(
            'total_users',
            ascending = False
        )

        return stats

    def check_hypotheses(self):
        # Гипотеза 1: сравниваем спорт и концерты
        sport_users = self.user_profile[
            self.user_profile['first_event_type'] == 'спорт'
        ]

        concert_users = self.user_profile[
            self.user_profile['first_event_type'] == 'концерты'
        ]

        sport_retention = sport_users['is_two'].mean() * 100
        concert_retention = concert_users['is_two'].mean() * 100

        if sport_retention > concert_retention:
            first_result = 'Гипотеза подтверждается'
        else:
            first_result = 'Гипотеза не подтверждается'

        # Гипотеза 2: сравниваем активные и остальные регионы
        region_stats = self.calculate_retention('first_region')
        top_regions = region_stats.head(10).index

        active_users = self.user_profile[
            self.user_profile['first_region'].isin(top_regions)
        ]

        other_users = self.user_profile[
            ~self.user_profile['first_region'].isin(top_regions)
        ]

        active_retention = active_users['is_two'].mean() * 100
        other_retention = other_users['is_two'].mean() * 100

        if active_retention > other_retention:
            second_result = 'Гипотеза подтверждается'
        else:
            second_result = 'Гипотеза не подтверждается'

        # Возвращаем результаты проверки гипотез
        return {
            'Гипотеза 1': {
                'Доля возвратов в категории спорта':
                    f'{sport_retention:.2f} %',
                'Доля возвратов в категории концертов':
                    f'{concert_retention:.2f} %',
                'Результат': first_result
            },
            'Гипотеза 2': {
                'Доля возвратов в наиболее активных регионах':
                    f'{active_retention:.2f} %',
                'Доля возвратов в остальных регионах':
                    f'{other_retention:.2f} %',
                'Результат': second_result
            }
        }

    def compare_revenue(self):
        # Сравниваем выручку пользователей с одним
        # и несколькими заказами
        return self.user_profile.groupby(
            'is_two'
        )['avg_revenue_rub'].agg(
            ['mean', 'median']
        ).round(2)

    def correlation_analysis(self):
        # Выбираем признаки для корреляционного анализа
        corr_data = self.user_profile[[
            'first_device',
            'first_region',
            'first_event_type',
            'first_order_weekday',
            'avg_revenue_rub',
            'avg_days_since_prev',
            'total_orders'
        ]]

        # Рассчитываем первоначальную матрицу корреляции
        phik_matrix = corr_data.phik_matrix(
            interval_cols = [
                'avg_revenue_rub',
                'avg_days_since_prev',
                'total_orders'
            ]
        )

        # Разделяем пользователей на сегменты
        self.user_profile['orders_group'] = pd.cut(
            self.user_profile['total_orders'],
            bins = [0, 1, 2, 4, float('inf')],
            labels = [
                '1 заказ',
                '2 заказа',
                '3–4 заказа',
                '5 и более заказов'
            ]
        )

        # Выбираем признаки для повторного анализа
        corr_data_grouped = self.user_profile[[
            'first_device',
            'first_region',
            'first_event_type',
            'first_order_weekday',
            'avg_revenue_rub',
            'avg_days_since_prev',
            'orders_group'
        ]]

        # Рассчитываем повторную матрицу корреляции
        phik_matrix_grouped = corr_data_grouped.phik_matrix(
            interval_cols = [
                'avg_revenue_rub',
                'avg_days_since_prev'
            ]
        )

        # Формируем результаты корреляционного анализа
        orders_corr = phik_matrix['total_orders'].sort_values(
            ascending = False
        ).round(2)

        grouped_corr = phik_matrix_grouped['orders_group'].sort_values(
            ascending = False
        ).round(2)

        return orders_corr, grouped_corr

    def calculate_orders_distribution(self):
        # Рассчитываем распределение пользователей по заказам
        return self.user_profile[
            'orders_group'
        ].value_counts().sort_index()
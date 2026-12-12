import os
import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import create_engine, URL

from src.processing import DataProcessor


def export_data():
    # Загружаем переменные окружения
    load_dotenv(dotenv_path = '.env', override = True)

    # Формируем параметры подключения к базе данных
    url = URL.create(
        drivername = 'postgresql+psycopg2',
        username = os.getenv('DB_USER'),
        password = os.getenv('DB_PASSWORD'),
        host = os.getenv('DB_HOST'),
        port = int(os.getenv('DB_PORT')),
        database = os.getenv('DB_NAME')
    )

    # Создаём подключение к базе данных
    engine = create_engine(url)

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
    df.to_csv('data/orders.csv', index = False)

    print('Данные успешно выгружены')
    print('Количество заказов:', len(df))


def main():
    # Выгружаем данные, если CSV ещё не создан
    if not os.path.exists('data/orders.csv'):
        export_data()

    # Создаём объект класса DataProcessor
    processor = DataProcessor(
        data_path = 'data/orders.csv',
        rates_path = 'data/final_tickets_tenge_df.csv'
    )

    # Загружаем данные
    processor.load_data()
    processor.load_rates()

    initial_rows = len(processor.df)

    # Выполняем предобработку данных
    df = processor.preprocess_data()

    # Формируем профили пользователей
    user_profile = processor.create_user_profile()

    # Рассчитываем Retention по сегментам
    event_stats = processor.calculate_retention('first_event_type')
    device_stats = processor.calculate_retention('first_device')
    region_stats = processor.calculate_retention('first_region')
    weekday_stats = processor.calculate_retention('first_order_weekday')

    # Выводим итоговый отчёт
    print('\nИТОГОВЫЙ ОТЧЁТ')
    print('\nПредобработка данных:')

    print('Первоначальное количество заказов:', initial_rows)
    print('Количество заказов после предобработки:', len(df))
    print('Количество удалённых заказов:', initial_rows - len(df))

    print('Доля удалённых заказов:', round(
        (initial_rows - len(df)) / initial_rows * 100, 2
    ), '%')

    # Выводим основные показатели пользователей
    print('\nОсновные показатели пользователей:')

    print('Количество пользователей:', len(user_profile))

    print('Доля вернувшихся пользователей:', round(
        user_profile['is_two'].mean() * 100, 2
    ), '%')

    filtered_orders = df[
        df['user_id'].isin(user_profile['user_id'])
    ]

    print('Средняя выручка с заказа:', round(
        filtered_orders['revenue_rub'].mean(), 2
    ), 'руб.')

    print('Среднее количество заказов:', round(
        user_profile['total_orders'].mean(), 2
    ))

    print('Медианное количество заказов:',
          user_profile['total_orders'].median())

    print('Среднее время между заказами:', round(
        user_profile['avg_days_since_prev'].mean(), 2
    ), 'дней')

    print('Медианное время между заказами:', round(
        user_profile['avg_days_since_prev'].median(), 2
    ), 'дней')

    # Выводим результаты расчёта Retention
    print('\nRetention по типам мероприятий:')
    print(event_stats)

    print('\nRetention по типам устройств:')
    print(device_stats)

    print('\nRetention по регионам:')
    print(region_stats.head(10))

    print('\nRetention по дням недели:')
    print(weekday_stats)

    # Проверяем продуктовые гипотезы
    print('\nПроверка продуктовых гипотез:')
    processor.check_hypotheses()

    # Сравниваем выручку пользователей
    print('\nСредняя выручка пользователей:')

    print(
        user_profile.groupby('is_two')['avg_revenue_rub'].agg(
            ['mean', 'median']
        ).round(2)
    )

    # Проводим корреляционный анализ
    phik_matrix, phik_matrix_grouped = (
        processor.correlation_analysis()
    )

    print('\nКорреляция с количеством заказов:')

    print(phik_matrix['total_orders'].sort_values(
        ascending = False
    ).round(2))

    print('\nКорреляция с группами по количеству заказов:')

    print(phik_matrix_grouped['orders_group'].sort_values(
        ascending = False
    ).round(2))

    print('\nРаспределение пользователей по количеству заказов:')

    print(
        user_profile['orders_group'].value_counts().sort_index()
    )

    # Выводим бизнес-рекомендации
    print('\nРекомендации для отдела маркетинга:')

    print('1. Уделить внимание продвижению концертов и театра.')

    print('2. Улучшить пользовательский опыт на мобильных устройствах.')

    print('3. Разработать предложения для пользователей категории спорта.')

    print('4. Учитывать региональные особенности пользователей.')

    print('5. Протестировать персонализированные напоминания.')

    print('6. Учитывать историю покупок при прогнозировании возвратов.')


if __name__ == '__main__':
    main()
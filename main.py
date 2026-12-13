from src.processing import DataProcessor


def main():
    # Создаём объект класса DataProcessor
    processor = DataProcessor(
        data_path = 'data/orders.csv',
        rates_path = 'data/final_tickets_tenge_df.csv'
    )

    # Загружаем данные
    processor.load_data()
    processor.load_rates()

    # Выполняем предобработку
    processor.preprocess_data()

    # Формируем профили пользователей
    processor.create_user_profile()

    # Рассчитываем основные показатели
    preprocessing_stats = processor.calculate_preprocessing_stats()
    user_stats = processor.calculate_user_stats()

    # Рассчитываем Retention по сегментам
    event_stats = processor.calculate_retention('first_event_type')
    device_stats = processor.calculate_retention('first_device')
    region_stats = processor.calculate_retention('first_region')
    weekday_stats = processor.calculate_retention('first_order_weekday')

    # Проверяем продуктовые гипотезы
    hypotheses = processor.check_hypotheses()

    # Сравниваем выручку пользователей
    revenue_stats = processor.compare_revenue()

    # Проводим корреляционный анализ
    orders_corr, grouped_corr = processor.correlation_analysis()

    # Рассчитываем распределение пользователей по заказам
    orders_distribution = processor.calculate_orders_distribution()

    # Выводим итоговый отчёт
    print('\nИТОГОВЫЙ ОТЧЁТ')

    print('\nПредобработка данных:')

    for name, value in preprocessing_stats.items():
        print(f'{name}: {value}')

    print('\nОсновные показатели пользователей:')

    for name, value in user_stats.items():
        print(f'{name}: {value}')

    # Выводим результаты расчёта Retention
    print('\nRetention по типам мероприятий:')
    print(event_stats)

    print('\nRetention по типам устройств:')
    print(device_stats)

    print('\nRetention по регионам:')
    print(region_stats.head(10))

    print('\nRetention по дням недели:')
    print(weekday_stats)

    # Выводим результаты проверки гипотез
    print('\nПроверка продуктовых гипотез:')

    for hypothesis, results in hypotheses.items():
        print(f'\n{hypothesis}')

        for name, value in results.items():
            print(f'{name}: {value}')

    # Выводим результаты сравнения выручки
    print('\nСредняя выручка пользователей:')
    print(revenue_stats)

    # Выводим результаты корреляционного анализа
    print('\nКорреляция с количеством заказов:')
    print(orders_corr)

    print('\nКорреляция с группами по количеству заказов:')
    print(grouped_corr)

    print('\nРаспределение пользователей по количеству заказов:')
    print(orders_distribution)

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
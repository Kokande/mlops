Taxi duration
=============

Пакет предсказывает длительность поездки по зонам посадки и назначения.
Зона назначения предполагается известной до начала поездки.

.. toctree::
   :maxdepth: 2

   api

Подготовка обучающих данных
----------------------------

Передайте зоны посадки и назначения и время начала и окончания поездки.
Результат содержит длительность в минутах; остаются поездки от 1 до 60 минут
включительно.

.. code-block:: python

   import pandas as pd

   from taxi_duration.data import prepare_training_data

   trips = pd.DataFrame({
       "PULocationID": [1],
       "DOLocationID": [3],
       "lpep_pickup_datetime": ["2021-01-01 10:00:00"],
       "lpep_dropoff_datetime": ["2021-01-01 10:15:00"],
   })
   prepared = prepare_training_data(trips)
   print(prepared["duration"].tolist())  # [15.0], минуты

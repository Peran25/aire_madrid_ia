# Datos

Los datos crudos no se versionan. Instrucciones de descarga:

1. NO2 horario: Ayuntamiento de Madrid, "Calidad del aire. Datos horarios desde 2001"
   (datos.madrid.es / datos.gob.es). Guardar los ficheros anuales en `data/raw/`.
2. Meteorologia horaria: se descarga con `src/ingesta/cliente_api.py` (Open-Meteo).
3. El resultado del ETL se exporta a `data/processed/` en formato Parquet.

`sample_data.parquet`: pequena muestra para tests y demostracion.

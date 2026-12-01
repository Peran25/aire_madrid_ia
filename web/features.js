/*
 * Construccion de las entradas del modelo. Replica exactamente
 * src/procesamiento/features_ventanas.py; sin DOM, para poder probarla con Node.
 */
(function (raiz) {
  "use strict";

  const HORAS_DIA = 24.0;
  const DIAS_SEMANA = 7.0;
  const DIAS_ANIO = 365.25;
  const MS_DIA = 86400000;

  /** Descompone "AAAA-MM-DDTHH:MM" (hora local de Madrid) sin usar zonas horarias. */
  function partes(iso) {
    const m = /^(\d{4})-(\d{2})-(\d{2})T(\d{2}):/.exec(iso);
    if (!m) throw new Error(`Fecha con formato invalido: ${iso}`);
    return { anio: +m[1], mes: +m[2], dia: +m[3], hora: +m[4] };
  }

  /** Calendario ciclico: hora, dia de la semana, dia del anio y fin de semana. */
  function ciclicas(iso) {
    const { anio, mes, dia, hora } = partes(iso);
    const fecha = Date.UTC(anio, mes - 1, dia);
    const diaSem = (new Date(fecha).getUTCDay() + 6) % 7; // lunes = 0
    const diaAnio = Math.round((fecha - Date.UTC(anio, 0, 1)) / MS_DIA) + 1; // 1 de enero = 1
    const ang = (valor, periodo) => (2 * Math.PI * valor) / periodo;
    return [
      Math.sin(ang(hora, HORAS_DIA)),
      Math.cos(ang(hora, HORAS_DIA)),
      Math.sin(ang(diaSem, DIAS_SEMANA)),
      Math.cos(ang(diaSem, DIAS_SEMANA)),
      Math.sin(ang(diaAnio, DIAS_ANIO)),
      Math.cos(ang(diaAnio, DIAS_ANIO)),
      diaSem >= 5 ? 1.0 : 0.0,
    ];
  }

  /** Meteorologia de una hora en el orden del modelo, con el viento en componentes u y v. */
  function meteo(datos, i) {
    const m = datos.meteo;
    const valores = [
      m.temperature_2m[i],
      m.relative_humidity_2m[i],
      m.precipitation[i],
      m.surface_pressure[i],
      m.wind_speed_10m[i],
      m.shortwave_radiation[i],
    ];
    const rad = (m.wind_direction_10m[i] * Math.PI) / 180.0;
    return [...valores, m.wind_speed_10m[i] * Math.cos(rad), m.wind_speed_10m[i] * Math.sin(rad)];
  }

  function normalizar(valores, params, desplazamiento) {
    return valores.map((v, k) => {
      if (v === null || v === undefined || Number.isNaN(v)) {
        throw new Error("Falta un dato necesario para la prediccion");
      }
      return (v - params.mean[k + desplazamiento]) / params.scale[k + desplazamiento];
    });
  }

  /** Indices de la hora t0 desde los que hay 24 h de NO2 completas y 6 h por delante. */
  function indicesValidos(datos, codigo, params) {
    const no2 = datos.estaciones[codigo].no2;
    const ventana = params.ventana_pasado;
    const validos = [];
    let seguidos = 0;
    for (let i = 0; i < no2.length; i++) {
      seguidos = no2[i] === null ? 0 : seguidos + 1;
      if (seguidos >= ventana && i + params.horizonte_futuro < no2.length) validos.push(i);
    }
    return validos;
  }

  /**
   * Entradas del modelo para predecir las horas siguientes a t0 = datos.horas[indice].
   * Devuelve { pasado: [24][39], futuro: [6][15] }.
   */
  function construirEntradas(datos, codigo, indice, params) {
    const estacion = datos.estaciones[codigo];
    if (!estacion) throw new Error(`Estacion desconocida: ${codigo}`);
    const ventana = params.ventana_pasado;
    const horizonte = params.horizonte_futuro;
    if (indice < ventana - 1 || indice + horizonte >= datos.horas.length) {
      throw new Error("Instante fuera del periodo disponible");
    }
    const onehot = params.cols_estacion.map((c) => (c === `est_${codigo}` ? 1.0 : 0.0));
    if (!onehot.includes(1.0)) throw new Error(`El modelo no conoce la estacion ${codigo}`);

    const pasado = [];
    for (let i = indice - ventana + 1; i <= indice; i++) {
      const continuas = normalizar([estacion.no2[i], ...meteo(datos, i)], params, 0);
      pasado.push([...continuas, ...ciclicas(datos.horas[i]), ...onehot]);
    }
    const futuro = [];
    for (let i = indice + 1; i <= indice + horizonte; i++) {
      futuro.push([...normalizar(meteo(datos, i), params, 1), ...ciclicas(datos.horas[i])]);
    }
    return { pasado, futuro };
  }

  /** Acumulador de errores absolutos por horizonte, para modelo y persistencia. */
  function crearAcumulador(horizonte) {
    const ceros = () => Array(horizonte).fill(0);
    return { modelo: ceros(), persistencia: ceros(), n: ceros(), ventanas: 0 };
  }

  /**
   * Suma los errores de un lote. La persistencia repite el ultimo NO2 conocido (t0);
   * los valores reales nulos se ignoran.
   */
  function acumularErrores(acum, indices, predicciones, no2) {
    indices.forEach((t0, j) => {
      acum.ventanas += 1;
      predicciones[j].forEach((prediccion, k) => {
        const real = no2[t0 + 1 + k];
        if (real === null || real === undefined) return;
        acum.modelo[k] += Math.abs(prediccion - real);
        acum.persistencia[k] += Math.abs(no2[t0] - real);
        acum.n[k] += 1;
      });
    });
  }

  /** MAE global y por horizonte; devuelve null en lo que no tiene datos. */
  function resumirErrores(acum) {
    const media = (suma, n) => (n === 0 ? null : suma / n);
    const total = (v) => v.reduce((a, b) => a + b, 0);
    const nTotal = total(acum.n);
    return {
      ventanas: acum.ventanas,
      maeModelo: media(total(acum.modelo), nTotal),
      maePersistencia: media(total(acum.persistencia), nTotal),
      porHorizonte: acum.n.map((n, k) => ({
        modelo: media(acum.modelo[k], n),
        persistencia: media(acum.persistencia[k], n),
      })),
    };
  }

  const api = { ciclicas, meteo, indicesValidos, construirEntradas, crearAcumulador, acumularErrores, resumirErrores };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else raiz.Features = api;
})(typeof window !== "undefined" ? window : globalThis);

"use strict";

/*
 * Interfaz: carga el modelo y datos reales, construye las entradas con features.js
 * y compara la prediccion de las 6 h siguientes con lo que midio la estacion.
 */

const RUTA_MODELO = "modelo_tfjs/model.json";
const RUTA_ESCALADOR = "modelo_tfjs/scaler_params.json";
const RUTA_DATOS = "data/ventanas_reales.json";

const estado = { modelo: null, params: null, datos: null, validos: [], grafica: null };
const $ = (id) => document.getElementById(id);

async function pedirJson(url) {
  const resp = await fetch(url);
  if (!resp.ok) throw new Error(`No se pudo cargar ${url} (HTTP ${resp.status})`);
  return resp.json();
}

function etiqueta(iso) {
  return `${iso.slice(8, 10)}/${iso.slice(5, 7)} ${iso.slice(11, 16)}`;
}

function fmt(valor) {
  return valor === null || valor === undefined ? "s/d" : valor.toFixed(1);
}

/** Predice un lote de ventanas con el modelo y libera los tensores con tf.tidy(). */
function predecirLote(lote) {
  return tf.tidy(() => {
    const mapa = {};
    estado.modelo.inputs.forEach((entrada) => {
      const esPasado = entrada.shape[1] === estado.params.ventana_pasado;
      mapa[entrada.name] = tf.tensor3d(lote.map((e) => (esPasado ? e.pasado : e.futuro)));
    });
    const salida = estado.modelo.execute(mapa);
    const tensor = Array.isArray(salida) ? salida[0] : salida;
    return tensor.arraySync();
  });
}

const predecir = (entradas) => predecirLote([entradas])[0];

function actualizarMomento() {
  const i = estado.validos[+$("select-momento").value];
  $("val-momento").textContent = i === undefined ? "sin datos completos" : etiqueta(estado.datos.horas[i]);
}

function cargarMomentos() {
  const codigo = $("select-estacion").value;
  estado.validos = Features.indicesValidos(estado.datos, codigo, estado.params);
  const deslizador = $("select-momento");
  deslizador.max = Math.max(estado.validos.length - 1, 0);
  deslizador.value = deslizador.max;
  deslizador.disabled = estado.validos.length === 0;
  $("btn-predecir").disabled = estado.validos.length === 0;
  $("btn-evaluar").disabled = estado.validos.length === 0;
  $("info-evaluacion").textContent = "";
  $("info-estado").textContent = estado.validos.length === 0
    ? "Esta estación no tiene 24 h consecutivas de datos en el periodo mostrado."
    : "";
  actualizarMomento();
}

function mostrarResultado(indice, codigo, predicho) {
  const { horas, estaciones } = estado.datos;
  const n = estado.params.ventana_pasado;
  const h = estado.params.horizonte_futuro;
  const real = estaciones[codigo].no2;
  const futuroReal = real.slice(indice + 1, indice + 1 + h);

  [["kpi-t1", 0], ["kpi-t3", 2], ["kpi-t6", 5]].forEach(([id, k]) => {
    $(id).textContent = `${fmt(predicho[k])} / ${fmt(futuroReal[k])} µg/m³`;
  });
  const errores = predicho.map((p, k) => (futuroReal[k] === null ? null : Math.abs(p - futuroReal[k])))
    .filter((e) => e !== null);
  $("kpi-error").textContent = errores.length
    ? `${(errores.reduce((a, b) => a + b, 0) / errores.length).toFixed(1)} µg/m³`
    : "s/d";

  const etiquetas = horas.slice(indice - n + 1, indice + h + 1).map(etiqueta);
  const huecos = Array(h).fill(null);
  const pasadoReal = real.slice(indice - n + 1, indice + 1);
  const series = [
    { label: "NO₂ real (pasado)", data: [...pasadoReal, ...huecos], borderColor: "#38bdf8" },
    { label: "NO₂ real (futuro)", data: [...Array(n - 1).fill(null), pasadoReal[n - 1], ...futuroReal],
      borderColor: "#22c55e", borderDash: [4, 4] },
    { label: "Predicción del modelo", data: [...Array(n - 1).fill(null), pasadoReal[n - 1], ...predicho],
      borderColor: "#f59e0b", borderWidth: 3 },
  ].map((s) => ({ ...s, pointRadius: 2, tension: 0.25, spanGaps: false }));

  if (estado.grafica) estado.grafica.destroy();
  estado.grafica = new Chart($("grafica-no2"), {
    type: "line",
    data: { labels: etiquetas, datasets: series },
    options: {
      responsive: true, maintainAspectRatio: false,
      scales: {
        x: { ticks: { color: "#94a3b8", maxTicksLimit: 10 } },
        y: { title: { display: true, text: "µg/m³", color: "#94a3b8" }, ticks: { color: "#94a3b8" } },
      },
      plugins: { legend: { labels: { color: "#f8fafc" } } },
    },
  });
}

/** Si el backend WebGL no compila sus shaders (depende de la GPU/driver), usa CPU y recarga el modelo. */
async function cambiarACpu() {
  await tf.setBackend("cpu");
  await tf.ready();
  estado.modelo = await tf.loadGraphModel(RUTA_MODELO);
}

/** Ejecuta una accion y, si el backend WebGL falla, la repite en CPU. */
async function conRespaldo(accion) {
  try {
    return await accion();
  } catch (errorBackend) {
    if (tf.getBackend() === "cpu") throw errorBackend;
    console.warn(`Fallo en el backend ${tf.getBackend()}, se cambia a CPU:`, errorBackend);
    await cambiarACpu();
    return accion();
  }
}

const TAMANO_LOTE_EVALUACION = 64;

/** Calcula el MAE del modelo y de la persistencia en todas las ventanas de la estacion elegida. */
async function evaluarPeriodo() {
  const codigo = $("select-estacion").value;
  const no2 = estado.datos.estaciones[codigo].no2;
  const horizonte = estado.params.horizonte_futuro;
  $("info-evaluacion").textContent = "Evaluando...";
  try {
    const acum = await conRespaldo(async () => {
      const resultado = Features.crearAcumulador(horizonte);
      for (let ini = 0; ini < estado.validos.length; ini += TAMANO_LOTE_EVALUACION) {
        const indices = estado.validos.slice(ini, ini + TAMANO_LOTE_EVALUACION);
        const lote = indices.map((i) => Features.construirEntradas(estado.datos, codigo, i, estado.params));
        Features.acumularErrores(resultado, indices, predecirLote(lote), no2);
        await new Promise((r) => setTimeout(r)); // deja respirar a la interfaz
      }
      return resultado;
    });
    const r = Features.resumirErrores(acum);
    const dos = (v) => (v === null ? "s/d" : v.toFixed(1));
    const h = r.porHorizonte;
    $("info-evaluacion").textContent =
      `${r.ventanas} ventanas de ${estado.datos.estaciones[codigo].nombre}: MAE modelo ${dos(r.maeModelo)} ` +
      `frente a ${dos(r.maePersistencia)} de la persistencia (t+1 h: ${dos(h[0].modelo)} / ${dos(h[0].persistencia)}; ` +
      `t+6 h: ${dos(h[h.length - 1].modelo)} / ${dos(h[h.length - 1].persistencia)}).`;
  } catch (error) {
    console.error(error);
    $("info-evaluacion").textContent = `No se pudo evaluar: ${error.message}`;
  }
}

async function alPredecir() {
  const codigo = $("select-estacion").value;
  const indice = estado.validos[+$("select-momento").value];
  try {
    const entradas = Features.construirEntradas(estado.datos, codigo, indice, estado.params);
    const predicho = await conRespaldo(async () => predecir(entradas));
    mostrarResultado(indice, codigo, predicho);
    $("info-estado").textContent = `Backend: ${tf.getBackend()} · tensores en memoria: ${tf.memory().numTensors}`;
  } catch (error) {
    console.error(error);
    $("info-estado").textContent = `No se pudo predecir: ${error.message}`;
  }
}

function pieDePagina(meta) {
  const metricas = meta.mae_modelo !== undefined
    ? ` · MAE en test (2026): modelo ${meta.mae_modelo} µg/m³ frente a ${meta.mae_persistencia} de la persistencia`
    : "";
  $("pie").textContent = `${meta.origen}. Periodo mostrado: ${meta.inicio} a ${meta.fin}${metricas}.`;
}

async function iniciar() {
  const insignia = $("estado-modelo");
  try {
    const [params, datos] = await Promise.all([pedirJson(RUTA_ESCALADOR), pedirJson(RUTA_DATOS)]);
    estado.params = params;
    estado.datos = datos;
    estado.modelo = await tf.loadGraphModel(RUTA_MODELO);

    const conocidas = new Set(params.cols_estacion.map((c) => c.replace("est_", "")));
    const selector = $("select-estacion");
    Object.entries(datos.estaciones)
      .filter(([codigo]) => conocidas.has(codigo))
      .forEach(([codigo, est]) => selector.add(new Option(`${est.nombre} (${codigo})`, codigo)));
    selector.disabled = false;
    selector.addEventListener("change", cargarMomentos);
    $("select-momento").addEventListener("input", actualizarMomento);
    $("btn-predecir").addEventListener("click", alPredecir);
    $("btn-evaluar").addEventListener("click", evaluarPeriodo);

    pieDePagina(datos.meta);
    cargarMomentos();
    insignia.textContent = "Modelo listo";
    insignia.className = "badge badge-ready";
  } catch (error) {
    console.error(error);
    insignia.textContent = "Error al cargar";
    $("info-estado").textContent = error.message;
  }
}

iniciar();

let modelo = null;
let scalerParams = null;
let meteoHoraria = null;
let chartInstance = null;

function calcularCiclicas(dateObj) {
  const hora = dateObj.getHours();
  const diaSem = (dateObj.getDay() + 6) % 7; // Lunes = 0 ... Domingo = 6
  const inicioAnio = new Date(dateObj.getFullYear(), 0, 0);
  const diaAnio = Math.floor((dateObj - inicioAnio) / 86400000);

  return [
    Math.sin((2 * Math.PI * hora) / 24.0),
    Math.cos((2 * Math.PI * hora) / 24.0),
    Math.sin((2 * Math.PI * diaSem) / 7.0),
    Math.cos((2 * Math.PI * diaSem) / 7.0),
    Math.sin((2 * Math.PI * diaAnio) / 365.25),
    Math.cos((2 * Math.PI * diaAnio) / 365.25),
    diaSem >= 5 ? 1.0 : 0.0,
  ];
}

function normalizarContinuas(valores) {
  return valores.map((v, idx) => (v - scalerParams.mean[idx]) / scalerParams.scale[idx]);
}

async function cargarMeteoMadrid() {
  const url =
    "https://api.open-meteo.com/v1/forecast?latitude=40.4168&longitude=-3.7038" +
    "&hourly=temperature_2m,relative_humidity_2m,precipitation,surface_pressure,wind_speed_10m,wind_direction_10m,shortwave_radiation" +
    "&past_days=2&forecast_days=2&timezone=Europe%2FMadrid";

  try {
    const resp = await fetch(url);
    const data = await resp.json();
    meteoHoraria = data.hourly;
    document.getElementById("info-meteo").textContent =
      "Meteorología real de Madrid cargada desde Open-Meteo (pasado 24h + previsión 6h).";
  } catch (err) {
    console.warn("Fallo cargando Open-Meteo, usando perfil sintético estándar:", err);
    document.getElementById("info-meteo").textContent =
      "Modo offline: usando perfil meteorológico estándar de Madrid.";
  }
}

function obtenerMeteoPaso(offsetHoras, factorViento) {
  const ahora = new Date();
  ahora.setMinutes(0, 0, 0);
  const target = new Date(ahora.getTime() + offsetHoras * 3600000);

  if (meteoHoraria && meteoHoraria.time) {
    const isoPrefix = target.toISOString().slice(0, 13);
    const idx = meteoHoraria.time.findIndex((t) => t.startsWith(isoPrefix));
    if (idx !== -1) {
      const ws = (meteoHoraria.wind_speed_10m[idx] ?? 8.0) * factorViento;
      const wdRad = ((meteoHoraria.wind_direction_10m[idx] ?? 220.0) * Math.PI) / 180.0;
      return {
        fecha: target,
        meteo: [
          meteoHoraria.temperature_2m[idx] ?? 14.0,
          meteoHoraria.relative_humidity_2m[idx] ?? 60.0,
          meteoHoraria.precipitation[idx] ?? 0.0,
          meteoHoraria.surface_pressure[idx] ?? 942.0,
          ws,
          meteoHoraria.shortwave_radiation[idx] ?? 120.0,
          ws * Math.cos(wdRad),
          ws * Math.sin(wdRad),
        ],
      };
    }
  }

  const hora = target.getHours();
  const ws = 7.5 * factorViento;
  const rad = hora >= 8 && hora <= 18 ? Math.sin(((hora - 8) / 10) * Math.PI) * 450 : 0;
  return {
    fecha: target,
    meteo: [12 + 5 * Math.sin(((hora - 6) / 24) * 2 * Math.PI), 58, 0, 943, ws, rad, -ws * 0.7, -ws * 0.7],
  };
}

function generarSeriePasadoNO2(escenario, valorActual) {
  const bases = {
    trafico_alto: 72,
    moderado: 42,
    despejado: 22,
    episodio_alta: 105,
  };
  const base = bases[escenario] ?? 45;
  const ahora = new Date();
  const serie = [];

  for (let h = -23; h <= 0; h++) {
    const hora = (ahora.getHours() + h + 24) % 24;
    const cicloTrafico =
      Math.exp(-Math.pow((hora - 9) / 2.5, 2)) * 18 +
      Math.exp(-Math.pow((hora - 20) / 3.0, 2)) * 22;
    serie.push(Math.max(5, base * 0.75 + cicloTrafico));
  }

  const delta = valorActual - serie[serie.length - 1];
  return serie.map((v, i) => Math.max(4, v + delta * ((i + 1) / serie.length)));
}

async function ejecutarPrediccion() {
  if (!modelo || !scalerParams) return;

  const colEst = document.getElementById("select-estacion").value;
  const escenario = document.getElementById("select-escenario").value;
  const no2Actual = parseFloat(document.getElementById("no2-actual").value);
  const factorViento = parseFloat(document.getElementById("factor-viento").value);

  const seriePasadoNO2 = generarSeriePasadoNO2(escenario, no2Actual);
  const oneHotEst = scalerParams.cols_estacion.map((c) => (c === colEst ? 1.0 : 0.0));

  const seqPasado = [];
  const etiquetasPasado = [];

  for (let i = 0; i < 24; i++) {
    const offset = i - 23;
    const { fecha, meteo } = obtenerMeteoPaso(offset, 1.0);
    const normCont = normalizarContinuas([seriePasadoNO2[i], ...meteo]);
    const ciclicas = calcularCiclicas(fecha);
    seqPasado.push([...normCont, ...ciclicas, ...oneHotEst]);
    etiquetasPasado.push(`${String(fecha.getHours()).padStart(2, "0")}:00`);
  }

  const seqFuturo = [];
  const etiquetasFuturo = [];

  for (let h = 1; h <= 6; h++) {
    const { fecha, meteo } = obtenerMeteoPaso(h, factorViento);
    const normCont = normalizarContinuas([0, ...meteo]).slice(1);
    const ciclicas = calcularCiclicas(fecha);
    seqFuturo.push([...normCont, ...ciclicas]);
    etiquetasFuturo.push(`+${h}h (${String(fecha.getHours()).padStart(2, "0")}:00)`);
  }

  const predArray = tf.tidy(() => {
    const tPasado = tf.tensor3d([seqPasado], [1, seqPasado.length, seqPasado[0].length], "float32");
    const tFuturo = tf.tensor3d([seqFuturo], [1, seqFuturo.length, seqFuturo[0].length], "float32");
    const entradas = {};
    modelo.inputs.forEach((inp) => {
      entradas[inp.name] = inp.shape[1] === 24 ? tPasado : tFuturo;
    });
    const salida = modelo.execute(entradas);
    const tensorOut = Array.isArray(salida) ? salida[0] : salida;
    return Array.from(tensorOut.dataSync());
  });

  const predicciones = predArray.map((v) => Math.max(2, Number(v.toFixed(1))));
  actualizarUI(etiquetasPasado, seriePasadoNO2, etiquetasFuturo, predicciones);
}

function actualizarUI(etiquetasPasado, pasado, etiquetasFuturo, futuro) {
  document.getElementById("kpi-t1").textContent = `${futuro[0]} µg/m³`;
  document.getElementById("kpi-t3").textContent = `${futuro[2]} µg/m³`;
  document.getElementById("kpi-t6").textContent = `${futuro[5]} µg/m³`;

  const max6h = Math.max(...futuro);
  const elEstado = document.getElementById("kpi-estado");
  if (max6h <= 40) {
    elEstado.textContent = "Buena (≤ 40)";
    elEstado.style.color = "#22c55e";
  } else if (max6h <= 90) {
    elEstado.textContent = "Razonable (41–90)";
    elEstado.style.color = "#38bdf8";
  } else if (max6h <= 120) {
    elEstado.textContent = "Regular (91–120)";
    elEstado.style.color = "#f59e0b";
  } else {
    elEstado.textContent = "Desfavorable (> 120)";
    elEstado.style.color = "#ef4444";
  }

  const labels = [...etiquetasPasado, ...etiquetasFuturo];
  const datosPasadoChart = [...pasado.map((v) => Number(v.toFixed(1))), ...Array(6).fill(null)];
  const datosFuturoChart = [...Array(23).fill(null), Number(pasado[23].toFixed(1)), ...futuro];

  const ctx = document.getElementById("grafica-no2").getContext("2d");
  if (chartInstance) chartInstance.destroy();

  chartInstance = new Chart(ctx, {
    type: "line",
    data: {
      labels,
      datasets: [
        {
          label: "Histórico NO₂ (24h)",
          data: datosPasadoChart,
          borderColor: "#94a3b8",
          backgroundColor: "rgba(148, 163, 184, 0.15)",
          borderWidth: 2,
          tension: 0.3,
          pointRadius: 2,
        },
        {
          label: "Predicción GRU v2 (t+1h..t+6h)",
          data: datosFuturoChart,
          borderColor: "#38bdf8",
          backgroundColor: "rgba(56, 189, 248, 0.2)",
          borderWidth: 3,
          borderDash: [5, 4],
          tension: 0.3,
          pointRadius: 4,
          pointBackgroundColor: "#38bdf8",
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: { labels: { color: "#f8fafc" } },
      },
      scales: {
        x: { ticks: { color: "#94a3b8" }, grid: { color: "rgba(51,65,85,0.4)" } },
        y: {
          title: { display: true, text: "Concentración NO₂ (µg/m³)", color: "#94a3b8" },
          ticks: { color: "#94a3b8" },
          grid: { color: "rgba(51,65,85,0.4)" },
          suggestedMin: 0,
        },
      },
    },
  });
}

async function inicializar() {
  const respScaler = await fetch("modelo_tfjs/scaler_params.json");
  scalerParams = await respScaler.json();

  const selectEst = document.getElementById("select-estacion");
  scalerParams.estaciones_info.forEach((est) => {
    const opt = document.createElement("option");
    opt.value = est.col;
    opt.textContent = `${est.nombre} (Est. ${est.codigo})`;
    if (est.col === "est_8") opt.selected = true;
    selectEst.appendChild(opt);
  });

  await cargarMeteoMadrid();
  modelo = await tf.loadGraphModel("modelo_tfjs/model.json");

  const badge = document.getElementById("estado-modelo");
  badge.textContent = "Modelo GRU v2 Listo (WebGL/CPU)";
  badge.className = "badge badge-ready";

  const btn = document.getElementById("btn-predecir");
  btn.disabled = false;
  btn.addEventListener("click", ejecutarPrediccion);

  document.getElementById("no2-actual").addEventListener("input", (e) => {
    document.getElementById("val-no2-actual").textContent = e.target.value;
    ejecutarPrediccion();
  });
  document.getElementById("factor-viento").addEventListener("input", (e) => {
    document.getElementById("val-viento").textContent = `${Number(e.target.value).toFixed(1)}x`;
    ejecutarPrediccion();
  });
  selectEst.addEventListener("change", ejecutarPrediccion);
  document.getElementById("select-escenario").addEventListener("change", (e) => {
    const defaults = { trafico_alto: 82, moderado: 48, despejado: 20, episodio_alta: 118 };
    const nuevo = defaults[e.target.value] ?? 48;
    document.getElementById("no2-actual").value = nuevo;
    document.getElementById("val-no2-actual").textContent = nuevo;
    ejecutarPrediccion();
  });

  ejecutarPrediccion();
}

window.addEventListener("DOMContentLoaded", inicializar);
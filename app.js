// FreshScan - captura la cámara y envía fotogramas al servidor para analizarlos.

const CONFIG = window.FRESHSCAN;   // umbrales y frutas, vienen de modelo.py
const ESPERA_MS = 250;             // pausa entre análisis
const SUAVIZADO = 4;               // decide con los últimos N análisis para evitar parpadeos

const video = document.getElementById("video");
const foto = document.getElementById("foto");
const lienzo = document.getElementById("lienzo");
const ctx = lienzo.getContext("2d");
const aviso = document.getElementById("aviso");
const estadoConexion = document.getElementById("estado-conexion");
const btnPausa = document.getElementById("btn-pausa");
const inputFoto = document.getElementById("input-foto");

const ui = {
  caja: document.getElementById("resultado"),
  emoji: document.getElementById("res-emoji"),
  fruta: document.getElementById("res-fruta"),
  estado: document.getElementById("res-estado"),
  confianza: document.getElementById("res-confianza"),
  barra: document.getElementById("res-barra"),
  porcentaje: document.getElementById("res-porcentaje"),
};

let pausado = false;
let historial = [];

function mostrarAviso(texto) {
  aviso.textContent = texto;
  aviso.hidden = !texto;
}

// Mismos umbrales que nivel_de() en modelo.py
function nivelDe(pPodrida) {
  if (pPodrida >= CONFIG.umbral_podrida) return "podrida";
  if (pPodrida >= CONFIG.umbral_madura) return "madura";
  return "fresca";
}

function textoEstado(clave, nivel) {
  const fem = CONFIG.frutas[clave].fem;
  return {
    fresca: fem ? "✅ Fresca" : "✅ Fresco",
    madura: fem ? "🟡 Madura · consumir pronto" : "🟡 Maduro · consumir pronto",
    podrida: fem ? "⚠️ Podrida" : "⚠️ Podrido",
  }[nivel];
}

// Combina los últimos análisis: la fruta debe repetirse y se promedia la prob. de podrida
function suavizar(r) {
  historial.push(r);
  if (historial.length > SUAVIZADO) historial.shift();

  const conteo = {};
  for (const h of historial) {
    const k = h.reconocida ? h.clave : "__no__";
    conteo[k] = (conteo[k] || 0) + 1;
  }
  const ganador = Object.keys(conteo).reduce((a, b) => (conteo[a] >= conteo[b] ? a : b));
  if (ganador === "__no__") return r.reconocida ? { reconocida: false } : r;

  const mismos = historial.filter((h) => h.reconocida && h.clave === ganador);
  const p = mismos.reduce((s, h) => s + h.p_podrida, 0) / mismos.length;
  return { reconocida: true, clave: ganador, p_podrida: p };
}

function pintarResultado(r) {
  ui.caja.classList.remove("fresca", "madura", "podrida", "neutro");

  if (!r.reconocida) {
    ui.caja.classList.add("neutro");
    ui.confianza.hidden = true;
    ui.emoji.textContent = "🚫";
    ui.fruta.textContent = r.parece ? `Parece ${r.parece}` : "No se reconoce la fruta";
    ui.estado.textContent = "Solo analizo manzanas, bananos y mandarinas";
    return;
  }

  const info = CONFIG.frutas[r.clave];
  const nivel = nivelDe(r.p_podrida);
  ui.caja.classList.add(nivel);
  ui.confianza.hidden = false;
  ui.emoji.textContent = info.emoji;
  ui.fruta.textContent = info.fruta;
  ui.estado.textContent = textoEstado(r.clave, nivel);

  // La barra muestra el grado de deterioro (0 % = muy fresca, 100 % = claramente podrida)
  const pct = Math.round(r.p_podrida * 100);
  ui.barra.style.width = pct + "%";
  ui.porcentaje.textContent = `Deterioro ${pct} %`;
}

async function enviar(blob) {
  const datos = new FormData();
  datos.append("imagen", blob, "frame.jpg");
  const resp = await fetch("/predict", { method: "POST", body: datos });
  if (!resp.ok) throw new Error((await resp.json()).error || resp.statusText);
  return resp.json();
}

// Recorta el cuadrado central del video (lo que está dentro de la guía)
function capturarFotograma() {
  const w = video.videoWidth, h = video.videoHeight;
  const lado = Math.min(w, h) * 0.8;
  const x = (w - lado) / 2, y = (h - lado) / 2;
  ctx.drawImage(video, x, y, lado, lado, 0, 0, lienzo.width, lienzo.height);
  return new Promise((res) => lienzo.toBlob(res, "image/jpeg", 0.85));
}

async function bucle() {
  if (!pausado && video.readyState >= 2) {
    try {
      const r = await enviar(await capturarFotograma());
      if (!pausado) pintarResultado(suavizar(r));
      estadoConexion.textContent = "En vivo";
      estadoConexion.className = "pildora activo";
    } catch (e) {
      estadoConexion.textContent = "Sin conexión";
      estadoConexion.className = "pildora error";
      console.error(e);
    }
  }
  setTimeout(bucle, ESPERA_MS);
}

async function iniciarCamara() {
  if (!window.isSecureContext || !navigator.mediaDevices?.getUserMedia) {
    mostrarAviso("La cámara necesita HTTPS. Abre la dirección https://… que muestra la consola, o usa «Subir foto».");
    estadoConexion.textContent = "Sin cámara";
    return;
  }
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: { ideal: "environment" }, width: { ideal: 1280 }, height: { ideal: 720 } },
      audio: false,
    });
    video.srcObject = stream;
    await video.play();
    estadoConexion.textContent = "En vivo";
    estadoConexion.className = "pildora activo";
    bucle();
  } catch (e) {
    mostrarAviso("No se pudo abrir la cámara: " + e.message + ". Puedes usar «Subir foto».");
    estadoConexion.textContent = "Sin cámara";
  }
}

btnPausa.addEventListener("click", () => {
  pausado = !pausado;
  if (!pausado) {
    foto.hidden = true;
    video.hidden = false;
    historial = [];
  }
  btnPausa.textContent = pausado ? "▶ Reanudar" : "⏸ Pausar";
  estadoConexion.textContent = pausado ? "Pausado" : "En vivo";
});

// Alternativa: analizar una foto del carrete o tomada con la cámara nativa
inputFoto.addEventListener("change", async () => {
  const archivo = inputFoto.files[0];
  if (!archivo) return;
  pausado = true;
  btnPausa.textContent = "▶ Reanudar";
  estadoConexion.textContent = "Foto";
  foto.src = URL.createObjectURL(archivo);
  foto.hidden = false;
  video.hidden = true;
  try {
    pintarResultado(await enviar(archivo));
  } catch (e) {
    mostrarAviso("Error al analizar la foto: " + e.message);
  }
  inputFoto.value = "";
});

iniciarCamara();

"""
FreshScan - Detección de frutas frescas o podridas en tiempo real.

Usa dos modelos ya entrenados de Hugging Face (ver modelo.py):
  - openai/clip-vit-base-patch32  -> identifica la fruta y rechaza otras cosas
  - bluebird089/test-vit          -> clasificador de frutas frescas / podridas

Uso:
    python app.py          -> HTTPS en la red local (necesario para la cámara del celular)
    python app.py --http   -> HTTP solo para probar en este mismo PC (http://localhost:5000)
"""

import io
import socket
import sys

from flask import Flask, jsonify, render_template, request
from PIL import Image, UnidentifiedImageError

import modelo

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024  # máximo 8 MB por imagen


@app.route("/")
def inicio():
    config = {
        "umbral_madura": modelo.UMBRAL_MADURA,
        "umbral_podrida": modelo.UMBRAL_PODRIDA,
        "frutas": {k: {"fruta": v["nombre"], "emoji": v["emoji"], "fem": v["fem"]}
                   for k, v in modelo.FRUTAS.items()},
    }
    return render_template("index.html", config=config)


@app.route("/predict", methods=["POST"])
def predict():
    archivo = request.files.get("imagen")
    if archivo is None:
        return jsonify({"error": "No se recibió ninguna imagen (campo 'imagen')."}), 400
    try:
        imagen = Image.open(io.BytesIO(archivo.read()))
    except UnidentifiedImageError:
        return jsonify({"error": "El archivo enviado no es una imagen válida."}), 400
    return jsonify(modelo.analizar(imagen))


def ip_local() -> str:
    """IP del PC en la red Wi-Fi, para abrir la app desde el celular."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()


if __name__ == "__main__":
    if "--http" in sys.argv:
        print("\nAbre en este PC: http://localhost:5000\n")
        app.run(host="127.0.0.1", port=5000, debug=False)
    else:
        url = f"https://{ip_local()}:5000"
        print("\n" + "=" * 52)
        print("  ABRE FRESHSCAN EN EL CELULAR (mismo Wi-Fi que este PC)")
        print(f"  {url}")
        print("=" * 52)
        try:
            import qrcode
            qr = qrcode.QRCode(border=1)
            qr.add_data(url)
            print("  Escanea este código con la cámara del celular:\n")
            qr.print_ascii(invert=True)
        except Exception:
            pass
        print("  Si aparece 'La conexión no es privada': toca")
        print("  'Configuración avanzada' > 'Acceder al sitio'. Luego permite la cámara.\n", flush=True)
        app.run(host="0.0.0.0", port=5000, debug=False, ssl_context="adhoc")

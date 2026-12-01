"""
Análisis de FreshScan con dos modelos YA ENTRENADOS (no se entrena nada):

1. CLIP (openai/clip-vit-base-patch32): modelo de OpenAI que compara una imagen con
   descripciones en texto. Se usa para:
     a) Saber QUÉ fruta es (o si es otra cosa: limón, tomate, una mano...).
        Si no es manzana, banano o mandarina, se rechaza.
     b) Dar una segunda opinión sobre si está fresca o podrida.

2. ViT (bluebird089/test-vit): clasificador entrenado específicamente con fotos de
   manzanas, bananos y naranjas frescas y podridas.

La decisión final de "podrida" promedia las dos opiniones y exige evidencia clara.
"""

from concurrent.futures import ThreadPoolExecutor

import torch
from PIL import Image, ImageOps
from transformers import (AutoImageProcessor, AutoModelForImageClassification,
                          CLIPModel, CLIPProcessor)

VIT_ID = "bluebird089/test-vit"
CLIP_ID = "openai/clip-vit-base-patch32"

# ---------------------------------------------------------------- Configuración
# Mínima probabilidad (según CLIP) para aceptar que es una de nuestras 3 frutas
UMBRAL_FRUTA = 0.50
# Probabilidad combinada de "podrida": por debajo de MADURA -> fresca;
# entre MADURA y PODRIDA -> madura (aún buena); desde PODRIDA -> podrida
UMBRAL_MADURA = 0.50
UMBRAL_PODRIDA = 0.72

FRUTAS = {
    "manzana": {"nombre": "Manzana", "emoji": "🍎", "fem": True, "vit": "apples",
                "en": ["an apple", "a red apple", "a green apple", "a yellow apple",
                       "a rotten apple", "a rotten apple with brown rot", "a decayed shriveled apple",
                       "a bruised apple"]},
    "banano": {"nombre": "Banano", "emoji": "🍌", "fem": False, "vit": "banana",
               "en": ["a banana", "a ripe banana", "a green banana", "a bunch of bananas",
                      "a banana with brown spots", "a rotten banana", "a black rotten banana",
                      "an overripe black banana"]},
    "mandarina": {"nombre": "Mandarina", "emoji": "🍊", "fem": True, "vit": "oranges",
                  "en": ["a mandarin orange", "a tangerine", "an orange", "a green mandarin orange",
                         "a peeled mandarin orange", "a rotten orange", "a moldy orange",
                         "a rotten mandarin orange with mold"]},
}

# Otras cosas que la cámara puede ver. Si CLIP elige una de estas, se rechaza.
OTRAS = {
    "un limón": ["a lemon", "a yellow lemon"],
    "un limón verde": ["a lime", "a green lime"],
    "un tomate": ["a tomato"],
    "una pera": ["a pear"],
    "un durazno": ["a peach"],
    "un mango": ["a mango"],
    "un aguacate": ["an avocado"],
    "una papa": ["a potato"],
    "una cebolla": ["an onion"],
    "una fresa": ["a strawberry"],
    "unas uvas": ["grapes"],
    "una toronja": ["a grapefruit"],
    "una piña": ["a pineapple"],
    "un pepino": ["a cucumber"],
    "una zanahoria": ["a carrot"],
    "un pimentón": ["a bell pepper"],
    "un kiwi": ["a kiwi fruit"],
    "una guayaba": ["a guava"],
    "un maracuyá": ["a passion fruit"],
    "una papaya": ["a papaya"],
    "un huevo": ["an egg"],
    "una pelota": ["a ball"],
    "una persona": ["a person", "a person's face"],
    "una mano": ["a hand"],
    "un celular": ["a cell phone"],
    "un teclado": ["a computer keyboard"],
    "una taza": ["a cup"],
    "una botella": ["a bottle"],
    "un libro": ["a book"],
    "una mesa": ["a table"],
    "una pared": ["a wall"],
    "una habitación": ["a room"],
    "una mascota": ["a dog", "a cat"],
    "un objeto": ["an object"],
}

# Descripciones para la segunda opinión fresca / podrida.
# Las "frescas" incluyen fruta madura con pequeñas manchas normales (banano con pecas).
ESTADO = {
    "manzana": {
        "fresca": ["a fresh apple", "a ripe apple", "a shiny fresh apple", "a healthy apple in good condition",
                   "an apple with a small bruise"],
        "podrida": ["a rotten apple", "a moldy apple", "a rotten apple with large brown soft patches",
                    "a decaying wrinkled apple", "an apple going bad with mold"],
    },
    "banano": {
        "fresca": ["a fresh banana", "a ripe yellow banana", "a ripe banana with a few small brown spots",
                   "a yellow banana with sugar spots", "a healthy banana in good condition", "a green banana"],
        "podrida": ["a rotten banana", "a rotten banana with black mushy skin", "a moldy banana",
                    "a decaying black banana", "an overripe banana that is completely black"],
    },
    "mandarina": {
        "fresca": ["a fresh mandarin orange", "a ripe orange", "a fresh orange with smooth shiny skin",
                   "a healthy tangerine in good condition"],
        "podrida": ["a rotten orange", "a moldy orange with white and green mold", "a rotten mandarin orange",
                    "a decaying orange with soft dark patches"],
    },
}

PLANTILLAS = ["a photo of {}.", "a close-up photo of {}.", "a blurry photo of {}."]

# ---------------------------------------------------------------- Carga de modelos
print(f"Cargando modelos {VIT_ID} y {CLIP_ID} (la primera vez se descargan)...", flush=True)
vit_proc = AutoImageProcessor.from_pretrained(VIT_ID)
vit = AutoModelForImageClassification.from_pretrained(VIT_ID).eval()
VIT_LABELS = [vit.config.id2label[i] for i in range(vit.config.num_labels)]

clip_proc = CLIPProcessor.from_pretrained(CLIP_ID)
clip = CLIPModel.from_pretrained(CLIP_ID).eval()

# Flask atiende cada petición en un hilo nuevo. Si PyTorch se usa desde muchos hilos
# distintos, en Windows va acumulando memoria por hilo hasta agotar la RAM.
# Por eso todas las inferencias se ejecutan en UN solo hilo fijo, una tras otra.
torch.set_num_threads(4)
hilo_modelo = ThreadPoolExecutor(max_workers=1, thread_name_prefix="modelo")


def _vector_texto(textos):
    entradas = clip_proc.tokenizer(textos, return_tensors="pt", padding=True)
    salida = clip.text_model(input_ids=entradas["input_ids"], attention_mask=entradas["attention_mask"])
    return clip.text_projection(salida.pooler_output)


def _vector_imagen(imagen):
    pixeles = clip_proc.image_processor(images=imagen, return_tensors="pt")["pixel_values"]
    return clip.visual_projection(clip.vision_model(pixel_values=pixeles).pooler_output)


def _embeber_textos(frases):
    """Vector de texto promedio (normalizado) para un grupo de frases."""
    textos = [p.format(f) for f in frases for p in PLANTILLAS]
    with torch.inference_mode():
        t = _vector_texto(textos)
    t = t / t.norm(dim=-1, keepdim=True)
    m = t.mean(dim=0)
    return m / m.norm()


def _preparar_textos():
    # Cada frase es una "subclase" propia (p. ej. "un banano negro podrido"); luego se suman
    # las probabilidades de las frases de cada clase. Así una fruta podrida no queda
    # diluida en el promedio con las frases de fruta fresca.
    clases = [(k, v["en"]) for k, v in FRUTAS.items()] + list(OTRAS.items())
    nombres = [c[0] for c in clases]
    vectores, indice = [], []
    for i, (_, frases) in enumerate(clases):
        for frase in frases:
            vectores.append(_embeber_textos([frase]))
            indice.append(i)
    estado = {k: torch.stack([_embeber_textos(v["fresca"]), _embeber_textos(v["podrida"])])
              for k, v in ESTADO.items()}
    return nombres, torch.stack(vectores), torch.tensor(indice), estado


CLASES_CLIP, TEXTO_CLASES, INDICE_CLASES, TEXTO_ESTADO = hilo_modelo.submit(_preparar_textos).result()
ESCALA = clip.logit_scale.exp().item()
print("Modelos listos.", flush=True)


# ---------------------------------------------------------------- Análisis
def _inferir(imagen: Image.Image) -> dict:
    """Corre ambos modelos (solo se llama desde hilo_modelo)."""
    with torch.inference_mode():
        # CLIP: ¿qué es?
        img = _vector_imagen(imagen)
        img = img / img.norm(dim=-1, keepdim=True)
        p_frases = torch.softmax(ESCALA * img @ TEXTO_CLASES.T, dim=-1)[0]
        p_clases = torch.zeros(len(CLASES_CLIP)).index_add_(0, INDICE_CLASES, p_frases)
        sim_estado = {k: (img @ v.T)[0] for k, v in TEXTO_ESTADO.items()}

        # ViT: original + reflejo horizontal, promediado
        entradas = vit_proc(images=[imagen, ImageOps.mirror(imagen)], return_tensors="pt")
        p_vit = torch.softmax(vit(**entradas).logits, dim=-1).mean(dim=0)

    return {
        "clases": {CLASES_CLIP[i]: float(p_clases[i]) for i in range(len(CLASES_CLIP))},
        "estado": {k: torch.softmax(ESCALA * s, dim=-1)[1].item() for k, s in sim_estado.items()},
        "vit": {VIT_LABELS[i]: float(p_vit[i]) for i in range(len(VIT_LABELS))},
    }


def nivel_de(p_podrida: float) -> str:
    if p_podrida >= UMBRAL_PODRIDA:
        return "podrida"
    if p_podrida >= UMBRAL_MADURA:
        return "madura"
    return "fresca"


def texto_estado(clave: str, nivel: str) -> str:
    fem = FRUTAS[clave]["fem"]
    return {"fresca": "Fresca" if fem else "Fresco",
            "madura": "Madura" if fem else "Maduro",
            "podrida": "Podrida" if fem else "Podrido"}[nivel]


def analizar(imagen: Image.Image) -> dict:
    imagen = imagen.convert("RGB")
    imagen.thumbnail((640, 640))  # las fotos del celular pueden ser enormes
    r = hilo_modelo.submit(_inferir, imagen).result()

    clases = r["clases"]
    p_fruta = {k: clases[k] for k in FRUTAS}
    mejor = max(clases, key=clases.get)
    clave = max(p_fruta, key=p_fruta.get)

    if mejor not in FRUTAS or p_fruta[clave] < UMBRAL_FRUTA:
        parece = mejor if mejor not in FRUTAS else None
        print(f"  -> rechazada (parece {mejor}, {clases[mejor]:.0%})", flush=True)
        return {"reconocida": False, "parece": parece, "confianza_parece": clases[mejor]}

    # Opinión del ViT: compara solo fresca vs. podrida de esta fruta
    sufijo = FRUTAS[clave]["vit"]
    pf, pp = r["vit"]["fresh" + sufijo], r["vit"]["rotten" + sufijo]
    p_vit = pp / (pf + pp)
    p_clip = r["estado"][clave]
    p_podrida = (p_vit + p_clip) / 2
    nivel = nivel_de(p_podrida)

    print(f"  -> {clave} {p_fruta[clave]:.0%} | podrida: vit={p_vit:.2f} clip={p_clip:.2f} "
          f"=> {p_podrida:.2f} {nivel}", flush=True)
    return {
        "reconocida": True,
        "clave": clave,
        "fruta": FRUTAS[clave]["nombre"],
        "emoji": FRUTAS[clave]["emoji"],
        "confianza_fruta": p_fruta[clave],
        "p_podrida": p_podrida,
        "p_podrida_vit": p_vit,
        "p_podrida_clip": p_clip,
        "nivel": nivel,
        "estado": texto_estado(clave, nivel),
    }

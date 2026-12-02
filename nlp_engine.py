"""
Motor de PLN para el triaje.

Cambios principales respecto a la versión anterior:
  * La negación ya no cuenta palabras vacías ("me", "el", "de"...), así que
    "no me duele el pecho" sí niega "pecho".
  * "no puedo respirar", "no responde", "no deja de sangrar" se tratan como
    signos AFIRMATIVOS de alarma (antes se interpretaban como negados).
  * "mas" ya no se descarta (antes "pastillas de más" perdía el "más").
  * Se limpia cualquier signo de puntuación (antes "¿qué" o "pecho:" se perdían).
  * Temperatura y dolor se extraen CON contexto (antes cualquier número valía).
  * Las reglas de alarma viven en una tabla (ALARMAS) que el personal médico
    puede revisar y ajustar sin tocar la lógica.
"""
import re
import unicodedata


def quitar_acentos(texto: str) -> str:
    nfkd = unicodedata.normalize("NFKD", texto)
    return "".join(c for c in nfkd if not unicodedata.combining(c))


def _normalizar(texto: str) -> str:
    t = quitar_acentos(str(texto).lower().strip())
    return re.sub(r"(?<=\d),(?=\d)", ".", t)  # 38,5 -> 38.5


# --------------------------------------------------------------------------
# Vocabulario
# --------------------------------------------------------------------------
SINONIMOS = {
    "calentura": "fiebre", "temperatura": "fiebre", "febricula": "fiebre", "febril": "fiebre",
    "escalofrios": "fiebre",
    "basca": "vomito", "bomito": "vomito", "devolver": "vomito", "arrojar": "vomito",
    "nauseas": "vomito", "nausea": "vomito", "vomitando": "vomito", "vomite": "vomito",
    "vomitar": "vomito", "vomitos": "vomito", "vomita": "vomito", "vomitado": "vomito",
    "churro": "diarrea", "chorro": "diarrea", "suelto": "diarrea",
    "panza": "estomago", "barriga": "estomago", "vientre": "abdomen",
    "agruras": "acidez",
    "ahogo": "falta aire", "ahogando": "falta aire", "asfixia": "falta aire",
    "sofoco": "falta aire", "sofocado": "falta aire",
    "taquicardia": "palpitaciones",
    "punzada": "dolor", "punzadas": "dolor", "ardor": "dolor", "molestia": "dolor",
    "molesto": "dolor", "colico": "dolor", "colicos": "dolor",
    "duele": "dolor", "duelen": "dolor", "dolores": "dolor", "doloroso": "dolor",
    "dolorosa": "dolor", "doliendo": "dolor",
    "desmayo": "inconsciente", "desmaye": "inconsciente", "desmayado": "inconsciente",
    "desvanecio": "inconsciente",
    "sangrando": "hemorragia", "sangrado": "hemorragia", "desangrando": "hemorragia",
    "sangra": "hemorragia", "sangrar": "hemorragia",
    "ronchas": "alergia", "urticaria": "alergia",
    "hinchazon": "inflamacion", "hinchado": "inflamacion", "inflamada": "inflamacion",
    "chueco": "torcedura", "zafado": "fractura", "quebrado": "fractura",
    "gripa": "resfriado", "gripe": "resfriado", "catarro": "resfriado",
    "escurrimiento": "congestion", "moco": "congestion", "mocos": "congestion",
    "anginas": "garganta",
    "mareado": "mareo", "mareada": "mareo", "mareos": "mareo",
    "tose": "tos", "toser": "tos", "tosiendo": "tos",
    "convulsiones": "convulsion", "convulsionando": "convulsion", "convulsiono": "convulsion",
    "respiro": "respirar", "respira": "respirar", "respirando": "respirar",
}

# Palabras vacías: no se guardan y NO consumen la ventana de negación.
STOPWORDS = {
    "el", "la", "los", "las", "un", "una", "unos", "unas", "de", "del", "en", "al", "a",
    "con", "me", "mi", "mis", "tu", "su", "se", "te", "lo", "le", "les", "nos", "que",
    "es", "esta", "estoy", "tengo", "tiene", "tienes", "tuvo", "siento", "hay", "por",
    "para", "he", "ha", "fue", "era",
}

NEGACIONES = {"no", "ni", "sin", "tampoco", "nunca", "jamas"}
# Cortan el alcance de una negación. "y" corta a propósito: ante la duda, un síntoma
# que viene después de "y" se considera PRESENTE (error hacia el lado seguro).
CORTES = {"pero", "aunque", "sino", "solo", "solamente", "excepto", "y", "e"}

# Frases donde el "no" NO niega el síntoma, sino que ES el síntoma.
FRASES_AFIRMATIVAS = [
    (r"\bno\s+(?:puedo|puede|pueden|logro|logra)\s+respirar\b", " falta aire dificultad_respirar "),
    (r"\bno\s+(?:respira|respiro|respiran)\b", " falta aire dificultad_respirar "),
    (r"\bno\s+(?:responde|reacciona|despierta|contesta)\b", " inconsciente "),
    (r"\bno\s+(?:puede|puedo)\s+hablar\b", " dificultad_hablar "),
    (r"\bno\s+(?:deja|para)\s+de\s+(?:sangrar|salir\s+(?:la\s+)?sangre)\b", " hemorragia mucho "),
    (r"\bsin\s+aire\b", " falta aire "),
    (r"\bfalta\s+de\s+aire\b", " falta aire "),
    (r"\bpastillas?\s+de\s+mas\b", " sobredosis pastillas "),
]

SALUDOS = {
    "hola", "buenas", "buenos", "dias", "tardes", "noches", "hey", "que", "tal",
    "como", "estas", "quien", "eres", "funciona", "saludos", "gracias", "ok",
}

PALABRAS_AYUDA = {"ayuda", "ayudame", "ayudenme", "ayudeme", "auxilio", "socorro", "urgente", "emergencia"}
RELLENO_AYUDA = {"por", "favor", "porfavor", "necesito", "una", "un", "doctor", "medico", "enfermera", "quiero", "ya"}

# Solo cuenta como "pide medicamento" si la persona lo PIDE, no si lo menciona.
PATRON_MEDICAMENTO = re.compile(
    r"\b(?:recetame|recomiendame|recomiendas|dosis|"
    r"que\s+(?:me\s+)?(?:tomo|puedo\s+tomar|debo\s+tomar|doy|aplico|inyecto)|"
    r"que\s+(?:medicina|medicamento|pastilla|pastillas|jarabe)|"
    r"dame\s+(?:una\s+|un\s+)?(?:pastilla|medicina|medicamento|jarabe|antibiotico|inyeccion)|"
    r"cuanto\s+(?:tomo|debo\s+tomar|puedo\s+tomar)|puedo\s+tomar)\b"
)


# --------------------------------------------------------------------------
# Números con contexto (temperatura y escala de dolor)
# --------------------------------------------------------------------------
_RE_TEMP = re.compile(r"(?<![\d.])(3[4-9]|4[0-3])(?:\.(\d))?(?!\d)")
_UNIDADES_TIEMPO = r"(?:anos?|meses|mes|dias?|semanas?|horas?|minutos?|min|veces|%|kg)\b"


def _temperaturas(t: str, aceptar_suelto: bool = False):
    """Devuelve [(inicio, fin, valor)] de números que son temperaturas."""
    res = []
    for m in _RE_TEMP.finditer(t):
        despues = t[m.end():m.end() + 16]
        antes = t[max(0, m.start() - 25):m.start()]
        if re.match(r"\s*" + _UNIDADES_TIEMPO, despues):
            continue
        contexto = (
            re.match(r"\s*(?:grados|°|c\b|centigrados)", despues)
            or re.match(r"\s*(?:de\s+|con\s+)?(?:fiebre|calentura|temperatura|febricula)", despues)
            or re.search(r"(?:fiebre|calentura|temperatura|termometro|febricula)", antes)
        )
        if contexto or aceptar_suelto:
            res.append((m.start(), m.end(), float(f"{m.group(1)}.{m.group(2) or 0}")))
    return res


_RE_ESCALA = [
    re.compile(r"(?<![\d.])(10|[0-9])\s*(?:/|de|sobre)\s*10\b"),
    re.compile(r"\bnivel\s*(10|[0-9])\b"),
]
_RE_NUM_SUELTO = re.compile(
    r"(?<![\d.])(10|[0-9])(?!\d|\.\d)(?!\s*(?:/|" + _UNIDADES_TIEMPO + r"|grados|°))"
)


def extraer_temperaturas(texto: str, aceptar_suelto: bool = False) -> list:
    """Temperaturas (°C) mencionadas. aceptar_suelto=True si se acaba de preguntar la temperatura."""
    return [v for _, _, v in _temperaturas(_normalizar(texto), aceptar_suelto)]


def extraer_dolor(texto: str, aceptar_suelto: bool = False) -> list:
    """Intensidad de dolor 0-10. aceptar_suelto=True si se acaba de preguntar la escala."""
    t = _normalizar(texto)
    vals = [int(m.group(1)) for rx in _RE_ESCALA for m in rx.finditer(t)]
    if not vals and aceptar_suelto:
        vals = [int(m.group(1)) for m in _RE_NUM_SUELTO.finditer(t)]
    return vals


# --------------------------------------------------------------------------
# Preprocesamiento para el modelo
# --------------------------------------------------------------------------
def preprocesar_texto(texto: str) -> str:
    t = _normalizar(texto)

    for s, e, v in reversed(_temperaturas(t)):
        t = t[:s] + f" temp{int(v)} " + t[e:]

    def _bin(m):
        n = int(m.group(1))
        return " dolor_alto " if n >= 8 else " dolor_medio " if n >= 5 else " dolor_bajo "

    for rx in _RE_ESCALA:
        t = rx.sub(_bin, t)

    for patron, repl in FRASES_AFIRMATIVAS:
        t = re.sub(patron, repl, t)

    t = re.sub(r"[.,;:!?\n]+", " . ", t)
    t = re.sub(r"[^a-z0-9_.\s]", " ", t)

    salida, negando = [], 0
    for tok in t.split():
        if tok == "." or tok in CORTES:
            negando = 0
            continue
        if tok in STOPWORDS:
            continue
        if tok in NEGACIONES:
            negando = 3
            continue
        for pal in SINONIMOS.get(tok, tok).split():
            if negando > 0:
                salida.append(f"no_{pal}")
                negando -= 1
            else:
                salida.append(pal)
    return " ".join(salida)


# --------------------------------------------------------------------------
# Intención del mensaje
# --------------------------------------------------------------------------
def detectar_intencion_especial(texto_original: str) -> str:
    limpio = quitar_acentos(texto_original.lower().strip())
    palabras = re.findall(r"\b\w+\b", limpio)

    if not palabras:
        return "vacio"

    if len(palabras) <= 6 and all(p in SALUDOS for p in palabras):
        return "saludo"

    if (len(palabras) <= 6 and any(p in PALABRAS_AYUDA for p in palabras)
            and all(p in PALABRAS_AYUDA or p in RELLENO_AYUDA for p in palabras)):
        return "pide_ayuda"

    if PATRON_MEDICAMENTO.search(limpio):
        return "pide_medicamento"

    return "clinico"


# --------------------------------------------------------------------------
# Reglas de alarma (REVISAR CON PERSONAL MÉDICO)
# --------------------------------------------------------------------------
# nivel: nivel de triaje mínimo que fuerza la regla (1 = rojo, 2 = naranja).
# directos: patrones que ya incluyen su propia negación ("no puedo respirar"); no se niegan.
# negables: se ignoran si hay una negación justo antes ("no me duele el pecho").
# global_: la regla puede cruzar cláusulas (p. ej. "embarazada ... con sangrado").
_F = (r"(?:\s+(?:de|del|en|el|la|al|mi|un|una|me|le|se|que|tambien|mucho|muy|fuerte|intenso|intensa|"
      r"agudo|aguda|opresivo|insoportable|centro|lado|izquierdo|derecho|bastante|horrible|tremendo|"
      r"terrible|constante)){0,6}\s+")

ALARMAS = [
    {"nombre": "dolor_toracico", "nivel": 1, "descripcion": "dolor en el pecho",
     "directos": [],
     "negables": [
         r"\b(?:dolor|duele|duelen|opresion|opresivo|presion|molestia|punzada|punzadas|ardor|aprieta|oprime)"
         + _F + r"pecho\b",
         r"\bpecho\b" + _F + r"(?:dolor|duele|duelen|opresion|opresivo|presion|molestia|aprieta|oprime|apretado)\b",
     ]},
    {"nombre": "dificultad_respiratoria", "nivel": 1, "descripcion": "dificultad para respirar",
     "directos": [
         r"\bno\s+(?:puedo|puede|pueden|logro|logra)\s+respirar\b",
         r"\bno\s+(?:respira|respiro|respiran)\b",
         r"\bsin\s+aire\b",
         r"\b(?:esta|estoy|esta\s+poniendo|se\s+puso|se\s+esta\s+poniendo)\s+morad[oa]\b",
         r"\blabios\s+(?:morados|azules)\b|\bcara\s+morada\b|\bazulad[oa]\b|\bcianosis\b",
     ],
     "negables": [
         r"\bfalta\s+(?:\w+\s+){0,3}?aire\b",
         r"\bfalta\s+(?:de\s+)?respiracion\b",
         r"\bdificultad\s+(?:\w+\s+)?(?:para|al)\s+respirar\b",
         r"\bme\s+cuesta\s+(?:mucho\s+)?respirar\b",
         r"\bme\s+ahog\w+|\bse\s+ahog\w+|\bahogando\w*|\bahogo\b|\basfixi\w+|\batragant\w+",
     ]},
    {"nombre": "inconsciencia", "nivel": 1, "descripcion": "pérdida de conciencia o desmayo",
     "directos": [r"\bno\s+(?:responde|reacciona|despierta|contesta)\b"],
     "negables": [
         r"\bdesmay\w+", r"\binconscien\w+", r"\bdesvaneci\w+", r"\bse\s+desplom\w+",
         r"\bperdi\w*\s+(?:el\s+|la\s+)?(?:conocimiento|conciencia)\b",
         r"\bperdida\s+(?:\w+\s+)?(?:de\s+)?(?:la\s+)?(?:conciencia|conocimiento)\b",
     ]},
    {"nombre": "convulsiones", "nivel": 1, "descripcion": "convulsiones",
     "directos": [],
     "negables": [r"\bconvuls\w+", r"\bataque\s+epilep\w+"]},
    {"nombre": "hemorragia_grave", "nivel": 1, "descripcion": "sangrado abundante",
     "directos": [r"\bno\s+(?:deja|para)\s+de\s+(?:sangrar|salir\s+(?:la\s+)?sangre)\b"],
     "negables": [
         r"\b(?:hemorragi\w+|sangrad\w+|sangr\w+)\b.{0,25}\b(?:mucho|abundante|masiv\w+|profus\w+|severa|grave|sin\s+parar|a\s+chorros)\b",
         r"\b(?:mucha|mucho|abundante)\s+(?:sangre|sangrado)\b",
         r"\bdesangr\w+", r"\bsangre\s+(?:sin\s+parar|a\s+chorros)\b",
     ]},
    {"nombre": "signos_acv", "nivel": 1, "descripcion": "posibles signos de derrame o embolia cerebral",
     "directos": [r"\bno\s+(?:puede|puedo|pueden)\s+hablar\b"],
     "negables": [
         r"\benchuec\w+\b.{0,15}\b(?:cara|boca)\b",
         r"\b(?:cara|boca)\b.{0,15}\b(?:chueca|torcida|caida|enchuec\w+)\b",
         r"\bparalisis\s+(?:facial|de\s+un\s+lado)\b", r"\bhabla\s+(?:arrastrada|enredada)\b",
         r"\bdificultad\s+para\s+hablar\b", r"\bdebilidad\s+(?:repentina|subita)\b",
     ]},
    {"nombre": "sobredosis", "nivel": 1, "descripcion": "posible sobredosis o intoxicación",
     "directos": [],
     "negables": [
         r"\bsobredosis\b", r"\bintoxicad\w+", r"\benvenen\w+",
         r"\b(?:pastillas|medicamentos?|medicinas?|tabletas)\b.{0,15}\b(?:de\s+mas|en\s+exceso|de\s+golpe)\b",
         r"\b(?:tomo|tome|trago|ingirio|ingeri|bebio)\s+(?:demasiad\w+|veneno|cloro|raticida|acido)\b",
     ]},
    {"nombre": "riesgo_vital_referido", "nivel": 1, "descripcion": "la persona refiere riesgo de muerte",
     "directos": [
         r"\bsiento\s+que\s+(?:me\s+muero|me\s+voy\s+a\s+morir)\b", r"\bme\s+estoy\s+muriendo\b",
         r"\bse\s+esta\s+muriendo\b", r"\bparo\s+(?:cardiaco|respiratorio)\b",
     ],
     "negables": []},
    {"nombre": "quemadura_grave", "nivel": 2, "descripcion": "quemadura grave",
     "directos": [],
     "negables": [
         r"\bquemadur\w+\b.{0,30}\b(?:grave|grande|extensa|severa|cara|pecho)\b",
         r"\b(?:grave|grande|extensa|severa)\s+quemadur\w+",
     ]},
    {"nombre": "embarazo_con_sangrado", "nivel": 2, "descripcion": "embarazo con sangrado", "global_": True,
     "directos": [],
     "negables": [
         r"\bembaraz\w+\b.{0,50}\b(?:sangr\w+|hemorragi\w+)\b",
         r"\b(?:sangr\w+|hemorragi\w+)\b.{0,50}\bembaraz\w+",
     ]},
    {"nombre": "alergia_grave", "nivel": 2, "descripcion": "posible reacción alérgica grave",
     "directos": [r"\bse\s+me\s+cierra\s+la\s+garganta\b"],
     "negables": [
         r"\b(?:lengua|labios|parpados)\b.{0,25}\b(?:hinch\w+|inflam\w+)\b",
         r"\b(?:hinch\w+|inflam\w+)\b.{0,15}\b(?:lengua|labios|parpados)\b",
     ]},
    {"nombre": "cefalea_subita", "nivel": 2, "descripcion": "dolor de cabeza repentino e intenso",
     "directos": [],
     "negables": [
         r"\bpeor\s+dolor\s+de\s+cabeza\b",
         r"\bdolor\s+de\s+cabeza\s+(?:repentino|subito|insoportable|explosivo)\b",
         r"\bcefalea\s+(?:subita|explosiva)\b",
     ]},
    {"nombre": "sangre_digestiva", "nivel": 2, "descripcion": "sangre en vómito o heces",
     "directos": [],
     "negables": [
         r"\bvomit\w*\s+(?:con\s+|de\s+)?sangre\b", r"\bsangre\s+(?:al|en\s+el)\s+vomit\w+",
         r"\bheces\s+negras\b", r"\bmelena\b", r"\bevacuaciones\s+negras\b",
     ]},
    {"nombre": "fractura_expuesta", "nivel": 2, "descripcion": "fractura expuesta",
     "directos": [],
     "negables": [r"\bfractura\s+expuesta\b", r"\bhueso\s+(?:salido|expuesto|afuera|fuera)\b"]},
]

for _a in ALARMAS:
    _a["directos"] = [re.compile(p) for p in _a["directos"]]
    _a["negables"] = [re.compile(p) for p in _a["negables"]]

_RE_CLAUSULAS = re.compile(r"[.,;:!?\n]+|\b(?:pero|aunque|sino|y|e)\b")
_NO_NIEGAN = {"soporto", "aguanto", "resisto", "tolero", "puedo", "puede", "dejo", "para"}


def _negado(segmento: str, pos: int) -> bool:
    """¿Hay una negación (en las 4 palabras previas) que afecte a lo que empieza en pos?"""
    palabras = segmento[:pos].split()[-4:]
    for i in range(len(palabras) - 1, -1, -1):
        if palabras[i] in NEGACIONES:
            # "no soporto el dolor de pecho" / "no puedo con el dolor": no es negación del síntoma
            return not any(p in _NO_NIEGAN for p in palabras[i + 1:])
    return False


def _buscar(reglas: dict, texto: str) -> bool:
    segmentos = [texto] if reglas.get("global_") else [
        c.strip() for c in _RE_CLAUSULAS.split(texto) if c and c.strip()
    ]
    for seg in segmentos:
        if any(rx.search(seg) for rx in reglas["directos"]):
            return True
        for rx in reglas["negables"]:
            for m in rx.finditer(seg):
                if not _negado(seg, m.start()):
                    return True
    return False


def detectar_alarmas(texto: str) -> dict:
    """Devuelve {nombre_alarma: nivel_minimo} para las alarmas presentes en el texto crudo."""
    t = _normalizar(texto)
    return {a["nombre"]: a["nivel"] for a in ALARMAS if _buscar(a, t)}


def descripcion_alarma(nombre: str) -> str:
    return next((a["descripcion"] for a in ALARMAS if a["nombre"] == nombre), nombre)


_CRISIS = {
    "nombre": "crisis_emocional", "directos": [
        r"\bno\s+quiero\s+(?:vivir|seguir\s+viviendo)\b",
        r"\bya\s+no\s+quiero\s+(?:vivir|seguir)\b",
    ],
    "negables": [
        r"\bme\s+quiero\s+(?:morir|matar|quitar\s+la\s+vida)\b",
        r"\bquiero\s+(?:morir|morirme|matarme|suicidarme|desaparecer)\b",
        r"\b(?:quiere|quieren)\s+(?:morir|matarse|suicidarse)\b|\bse\s+quiere\s+(?:matar|morir)\b",
        r"\bsuicid\w+", r"\bquitarme\s+la\s+vida\b", r"\bacabar\s+con\s+mi\s+vida\b",
        r"\bhacerme\s+dano\b", r"\blastimarme\b", r"\bautolesion\w*",
        r"\bcortarme\s+(?:las\s+venas|los\s+brazos|las\s+munecas)\b",
    ],
}
_CRISIS["directos"] = [re.compile(p) for p in _CRISIS["directos"]]
_CRISIS["negables"] = [re.compile(p) for p in _CRISIS["negables"]]


def detectar_crisis_emocional(texto: str) -> bool:
    return _buscar(_CRISIS, _normalizar(texto))


# --------------------------------------------------------------------------
# Banderas clínicas sobre el texto procesado
# --------------------------------------------------------------------------
def extraer_datos_clinicos(texto_original: str, corrector=None) -> dict:
    """corrector: función opcional (str -> str) aplicada al texto procesado (p. ej. corrección ortográfica)."""
    texto_limpio = preprocesar_texto(texto_original)
    if corrector:
        texto_limpio = corrector(texto_limpio)
    tokens = set(texto_limpio.split())  # los negados llevan prefijo "no_" y no cuentan como presentes

    return {
        "texto_procesado": texto_limpio,
        "tokens": tokens,
        "tiene_dolor": "dolor" in tokens,
        "tiene_fiebre": "fiebre" in tokens or any(t.startswith("temp") for t in tokens),
        "tiene_respiratorio": any(p in tokens for p in ["aire", "respirar", "tos", "pecho"]),
        "tiene_digestivo": any(p in tokens for p in ["estomago", "abdomen", "vomito", "diarrea"]),
        "tiene_trauma": any(p in tokens for p in [
            "cai", "caida", "golpe", "corte", "cortada", "fractura", "torcedura", "torci", "quemadura"]),
        "es_severo": any(p in tokens for p in [
            "mucho", "mucha", "intenso", "intensa", "fuerte", "insoportable", "extremo", "extrema",
            "demasiado", "horrible", "terrible", "empeorado", "peor", "dolor_alto"]),
        "es_leve": any(p in tokens for p in ["poco", "poquito", "leve", "leves", "ligero", "ligera", "suave", "tranquilo", "dolor_bajo"]),
        "es_prolongado": any(p in tokens for p in ["dias", "semana", "semanas", "ayer", "antier"]),
    }
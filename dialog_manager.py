"""
Gestor de conversación de triaje.

Principios de diseño (seguridad del paciente):
  1. Las alarmas se revisan PRIMERO, sobre el texto crudo y todo el historial.
  2. El diálogo solo SUBE la urgencia, salvo una única bajada acotada (3 -> 4) y configurable.
  3. Ante duda (baja certeza, no se entiende al paciente) se escala a una persona; no se inventa.
  4. No se muestran porcentajes inflados: "confianza" es la probabilidad real del modelo.
"""
import difflib
import re
import threading
import time
import uuid

from nlp_engine import (
    descripcion_alarma,
    detectar_alarmas,
    detectar_crisis_emocional,
    detectar_intencion_especial,
    extraer_datos_clinicos,
    extraer_dolor,
    extraer_temperaturas,
    preprocesar_texto,
    quitar_acentos,
)

NIVELES_MANCHESTER = {
    1: {"nombre": "Nivel 1 - Emergencia Vital", "color": "Rojo", "hex": "#DC2626", "tiempo": "Atención inmediata (0 min)"},
    2: {"nombre": "Nivel 2 - Muy Urgente", "color": "Naranja", "hex": "#EA580C", "tiempo": "Máximo 10 minutos"},
    3: {"nombre": "Nivel 3 - Urgente", "color": "Amarillo", "hex": "#CA8A04", "tiempo": "Máximo 60 minutos"},
    4: {"nombre": "Nivel 4 - Menos Urgente", "color": "Verde", "hex": "#16A34A", "tiempo": "Máximo 120 minutos"},
    5: {"nombre": "Nivel 5 - No Urgente", "color": "Azul", "hex": "#2563EB", "tiempo": "Máximo 240 minutos"},
}

# ---- Parámetros ajustables (validar con personal médico) -------------------
TTL_SESION_SEG = 30 * 60        # las sesiones abandonadas se borran solas
UMBRAL_CERTEZA_BAJA = 0.40      # por debajo, se sube un nivel y se pide revisión humana
UMBRAL_P_GRAVE = 0.40           # si P(nivel 1 o 2) >= esto, el nivel mínimo es 2
CERTEZA_MIN_NIVEL1_MODELO = 0.60  # el modelo solo asigna nivel 1 por sí solo con esta certeza; si no, nivel 2
PERMITIR_BAJAR_NIVEL = True     # única bajada permitida: un nivel (2->3 o 3->4) con molestia leve explícita
MAX_CARACTERES = 1000
MAX_MENSAJES_HISTORIAL = 10

TEL_EMERGENCIAS = "911"
TEL_LINEA_DE_LA_VIDA = "800 911 2000"  # México; ajustar si se usa en otro país

_CIERRE_REGEX = re.compile(
    r"^(?:no|nada|ninguno|ninguna)(?:\s+(?:tengo|hay|mas|nada|gracias|por\s+ahora|otro|otra|ninguno|ninguna))*$"
    r"|^(?:eso\s+)?(?:es|seria)\s+todo(?:\s+gracias)?$|^(?:listo|ya|solo\s+eso|eso\s+es\s+todo)$"
)


class AlmacenSesiones:
    """Sesiones en memoria con expiración y bloqueo. Con varios procesos/workers usa Redis o una BD."""

    def __init__(self, ttl: int = TTL_SESION_SEG):
        self._d, self._lock, self.ttl = {}, threading.Lock(), ttl

    def _purgar(self):
        ahora = time.time()
        for k in [k for k, v in self._d.items() if ahora - v["_ts"] > self.ttl]:
            del self._d[k]

    def crear(self, datos: dict) -> str:
        sid = str(uuid.uuid4())
        with self._lock:
            self._purgar()
            self._d[sid] = {**datos, "_ts": time.time()}
        return sid

    def obtener(self, sid):
        if not sid:
            return None
        with self._lock:
            self._purgar()
            s = self._d.get(sid)
            if s:
                s["_ts"] = time.time()
            return s

    def borrar(self, sid):
        with self._lock:
            self._d.pop(sid, None)


sesiones = AlmacenSesiones()


class GestorConversacion:
    def __init__(self, modelo_ml):
        self.modelo = modelo_ml
        tfidf = getattr(modelo_ml, "named_steps", {}).get("tfidf")
        self._tfidf = tfidf
        vocab = getattr(tfidf, "vocabulary_", {}) or {}
        self._unigramas = sorted({(t[3:] if t.startswith("no_") else t) for t in vocab if " " not in t})
        self._unigramas_set = set(self._unigramas)

    # ------------------------------------------------------------------ utilidades del modelo
    def _corregir(self, texto_proc: str) -> str:
        """Corrige faltas de ortografía cercanas al vocabulario del modelo (pexo -> pecho)."""
        if not self._unigramas:
            return texto_proc
        salida = []
        for tok in texto_proc.split():
            pref = "no_" if tok.startswith("no_") else ""
            base = tok[len(pref):]
            if len(base) >= 4 and base not in self._unigramas_set and not re.search(r"\d", base):
                cercano = difflib.get_close_matches(base, self._unigramas, n=1, cutoff=0.8)
                if cercano:
                    base = cercano[0]
            salida.append(pref + base)
        return " ".join(salida)

    def _reconoce(self, texto_proc: str) -> bool:
        """¿El modelo conoce al menos una palabra del texto? (si no, la predicción sería puro azar)."""
        if self._tfidf is None:
            return bool(texto_proc.strip())
        return self._tfidf.transform([texto_proc]).nnz > 0

    def _predecir(self, texto_proc: str):
        probs = self.modelo.predict_proba([texto_proc])[0]
        clases = [int(c) for c in self.modelo.classes_]
        i = max(range(len(probs)), key=lambda k: probs[k])
        p_grave = float(sum(p for c, p in zip(clases, probs) if c <= 2))
        nivel, certeza = clases[i], float(probs[i])
        if nivel == 1 and certeza < CERTEZA_MIN_NIVEL1_MODELO:
            nivel = 2  # el nivel 1 lo asignan las reglas de alarma; el modelo solo, con alta certeza
        return nivel, certeza, p_grave

    # ------------------------------------------------------------------ flujo principal
    def procesar_mensaje(self, session_id, nombre, edad, mensaje) -> dict:
        mensaje = (mensaje or "").strip()[:MAX_CARACTERES]
        nombre_completo = (nombre or "").strip()[:80] or "Paciente"
        primer_nombre = nombre_completo.split()[0]
        try:
            edad = max(0, min(120, int(edad)))
        except (TypeError, ValueError):
            edad = None

        sesion = sesiones.obtener(session_id)
        if not sesion:
            session_id = None
        previo = sesion["historial"] if sesion else []
        texto_completo = " . ".join(previo + [mensaje])
        ficha = {"nombre_completo": nombre_completo, "primer_nombre": primer_nombre, "edad": edad}

        # 1) Crisis emocional: se atiende antes que cualquier otra cosa.
        if detectar_crisis_emocional(mensaje):
            sesiones.borrar(session_id)
            return self._construir_veredicto(
                ficha, texto_completo, 1, None,
                "expresiones que indican riesgo para la seguridad emocional del paciente",
                "regla_alarma", True, ["crisis_emocional"],
                respuesta=(
                    f"{primer_nombre}, gracias por decírmelo; lo que sientes importa y no tienes que pasarlo solo/a. "
                    "Te acabo de registrar con prioridad máxima para que una persona del equipo te atienda de inmediato. "
                    "Por favor avisa ahora mismo al personal más cercano y quédate en un lugar acompañado/a. "
                    f"Si estás fuera del hospital o sientes que puedes hacerte daño, llama al {TEL_EMERGENCIAS} "
                    f"o a la Línea de la Vida: {TEL_LINEA_DE_LA_VIDA}."
                ),
            )

        # 2) Alarmas clínicas sobre el texto CRUDO y todo el historial (antes de saludo/medicamento/filtros).
        alarmas = detectar_alarmas(texto_completo)
        if alarmas and min(alarmas.values()) == 1:
            sesiones.borrar(session_id)
            nombres = ", ".join(descripcion_alarma(a) for a, n in alarmas.items() if n == 1)
            return self._construir_veredicto(
                ficha, texto_completo, 1, None,
                f"signos de alarma vital ({nombres}) que exigen atención médica inmediata",
                "regla_alarma", False, list(alarmas),
            )

        # 3) Intención (solo si no hay alarmas que lo contradigan)
        intencion = detectar_intencion_especial(mensaje)
        if intencion == "vacio":
            return {"estado": "preguntando", "session_id": session_id,
                    "respuesta_ia": f"{primer_nombre}, no recibí ningún texto. ¿Qué molestia o síntoma te trae hoy?"}
        if intencion == "saludo":
            return {"estado": "preguntando", "session_id": session_id, "respuesta_ia": (
                f"¡Hola, {primer_nombre}! Soy un asistente de triaje inspirado en la escala de Manchester. "
                "Evalúo tus síntomas para sugerir una prioridad de atención; un profesional de salud siempre "
                "revisa y decide. Cuéntame: ¿qué malestar o síntoma te trae hoy?")}
        if intencion == "pide_ayuda":
            return {"estado": "preguntando", "session_id": session_id, "alerta_personal": True, "respuesta_ia": (
                f"Estoy contigo, {primer_nombre}. Si es una emergencia (no puedes respirar, dolor fuerte en el pecho, "
                f"desmayo, sangrado abundante), avisa YA al personal más cercano o llama al {TEL_EMERGENCIAS}. "
                "Si puedes, cuéntame qué te pasa para registrar tu prioridad.")}
        prefijo = ""
        if intencion == "pide_medicamento":
            prefijo = "Te aclaro que no puedo recetar ni recomendar medicamentos, pero sí valorar tus síntomas. "

        # 4) Sesión
        if not sesion:
            session_id = sesiones.crear({
                "paso": 1, "historial": [], "nivel_preliminar": 4, "certeza": None, "razon_preliminar": "",
                "piso": 5, "alertas": [], "pregunta": "general", "no_entendido": 0, "revision": False, **ficha,
            })
            sesion = sesiones.obtener(session_id)
        sesion.update(ficha)

        # 5) Cierre limpio en el paso 3 (solo frases exactas de cierre, nunca "no puedo respirar")
        if sesion["paso"] == 3 and self._es_negativa_cierre(mensaje):
            return self._cerrar(session_id, sesion, sesion["nivel_preliminar"], sesion["certeza"],
                                sesion["razon_preliminar"] or "análisis integral de la sintomatología reportada")

        # 6) Procesar el mensaje
        sesion["historial"] = (sesion["historial"] + [mensaje])[-MAX_MENSAJES_HISTORIAL:]
        texto_completo = " . ".join(sesion["historial"])
        datos = extraer_datos_clinicos(texto_completo, corrector=self._corregir)
        texto_proc = datos["texto_procesado"]

        if sesion["paso"] == 1 and not alarmas and not self._reconoce(texto_proc):
            sesion["historial"].pop()
            sesion["no_entendido"] += 1
            sesion.setdefault("crudo", []).append(mensaje)
            if intencion == "pide_medicamento":
                return {"estado": "preguntando", "session_id": session_id, "respuesta_ia": (
                    prefijo + "¿Qué molestias físicas sientes exactamente en este momento?")}
            if sesion["no_entendido"] >= 2:  # no insistimos: lo valora una persona
                return self._cerrar(
                    session_id, sesion, 3, None,
                    "no fue posible interpretar la descripción; requiere valoración directa por personal de enfermería",
                    revision=True, texto=" . ".join(sesion["crudo"]))
            return {"estado": "preguntando", "session_id": session_id, "respuesta_ia": (
                f"Disculpa, {primer_nombre}, no logré identificar síntomas en tu mensaje. "
                "¿Puedes describir con otras palabras qué sientes o a qué vienes? "
                f"Si es una emergencia, avisa al personal o llama al {TEL_EMERGENCIAS}.")}

        nivel_ml, certeza, p_grave = self._predecir(texto_proc)
        if nivel_ml > 2 and p_grave >= UMBRAL_P_GRAVE:
            nivel_ml = 2
            sesion["revision"] = True

        if alarmas:  # alarmas de nivel 2: fijan un piso
            sesion["piso"] = min(sesion["piso"], min(alarmas.values()))
            sesion["alertas"] = sorted(set(sesion["alertas"]) | set(alarmas))
        nivel_ml = min(nivel_ml, sesion["piso"])

        # ---- PASO 1: pregunta de seguimiento
        if sesion["paso"] == 1:
            if nivel_ml == 5 and sesion["piso"] == 5:
                sesion.update(paso=3, nivel_preliminar=5, certeza=certeza, pregunta="general",
                              razon_preliminar="solicitud de atención programada o administrativa")
                return {"estado": "preguntando", "session_id": session_id, "respuesta_ia": (
                    prefijo + f"Entendido, {primer_nombre}. Antes de generar tu turno de consulta externa: "
                    "¿presentas algún síntoma o malestar físico el día de hoy?")}
            tipo, pregunta = self._generar_pregunta_seguimiento(primer_nombre, datos)
            sesion.update(paso=2, nivel_preliminar=nivel_ml, certeza=certeza, pregunta=tipo)
            return {"estado": "preguntando", "session_id": session_id, "respuesta_ia": prefijo + pregunta}

        # ---- PASO 2: evaluar la respuesta y preguntar si hay algo más
        if sesion["paso"] == 2:
            nivel_eval, razon = self._razonar_nivel_final(
                nivel_ml, sesion["nivel_preliminar"], sesion, datos, mensaje, texto_completo)
            sesion.update(paso=3, nivel_preliminar=nivel_eval, razon_preliminar=razon,
                          certeza=min(certeza, sesion["certeza"] or certeza), pregunta="general")
            return {"estado": "preguntando", "session_id": session_id, "respuesta_ia": (
                prefijo + f"Gracias, {primer_nombre}, ya registré ese dato. "
                "¿Tienes algún otro malestar o detalle que quieras agregar? "
                "Si no, escribe «nada más» y te asigno tu turno.")}

        # ---- PASO 3: el paciente agregó información; reevaluar todo y cerrar
        nivel_final, razon = self._razonar_nivel_final(
            nivel_ml, sesion["nivel_preliminar"], sesion, datos, mensaje, texto_completo)
        return self._cerrar(session_id, sesion, nivel_final, min(certeza, sesion["certeza"] or certeza), razon)

    # ------------------------------------------------------------------ piezas del flujo
    def _es_negativa_cierre(self, texto: str) -> bool:
        limpio = re.sub(r"[^\w\s]", " ", quitar_acentos(texto.lower()))
        return bool(_CIERRE_REGEX.match(" ".join(limpio.split())))

    def _generar_pregunta_seguimiento(self, primer_nombre: str, datos: dict):
        tokens = datos["tokens"]
        es_resp = datos["tiene_respiratorio"] or bool(
            tokens & {"garganta", "flema", "flemas", "congestion", "resfriado", "tos", "estornudos"})

        if datos["tiene_fiebre"]:
            return "fiebre", (
                f"Entiendo, {primer_nombre}. Para evaluar tu cuadro febril: "
                "¿sabes aproximadamente cuántos grados de temperatura tienes y desde hace cuánto comenzó?")
        if es_resp:
            return "respiratorio", (
                f"Gracias por comentarlo, {primer_nombre}. Para valorar tu cuadro respiratorio: "
                "¿has tenido fiebre, sientes falta de aire al respirar y desde hace cuántos días iniciaron las molestias?")
        if datos["tiene_dolor"] or datos["tiene_digestivo"]:
            return "dolor", (
                f"De acuerdo, {primer_nombre}. Para determinar tu prioridad: "
                "en una escala del 1 al 10, ¿qué tan fuerte es el dolor y desde hace cuántas horas o días comenzó?")
        if datos["tiene_trauma"]:
            return "trauma", (
                f"Comprendo, {primer_nombre}. Para valorar la lesión: "
                "¿puedes mover o apoyar la zona afectada con normalidad, o notas deformidad o sangrado abundante?")
        return "general", (
            f"Entendido, {primer_nombre}. Para afinar tu evaluación: "
            "¿desde hace cuánto iniciaron estas molestias y sientes que han empeorado en las últimas horas?")

    def _razonar_nivel_final(self, nivel_ml, nivel_previo, sesion, datos, ultimo_msg, texto_completo):
        """El diálogo solo SUBE la urgencia (salvo la bajada 3->4 acotada de abajo)."""
        nivel = min(nivel_ml, nivel_previo)
        razones = []
        edad, esperando = sesion["edad"], sesion["pregunta"]

        temps = extraer_temperaturas(texto_completo) + extraer_temperaturas(ultimo_msg, esperando == "fiebre")
        dolores = extraer_dolor(texto_completo) + extraer_dolor(ultimo_msg, esperando == "dolor")
        t_max = max(temps) if temps else None
        d_max = max(dolores) if dolores else None
        d_ultimo = extraer_datos_clinicos(ultimo_msg)

        if t_max is not None:
            if t_max >= 39.2:
                nivel = min(nivel, 2)
                razones.append(f"temperatura elevada registrada ({t_max:g}°C)")
            elif t_max >= 38.0:
                nivel = min(nivel, 3)
                razones.append(f"fiebre moderada ({t_max:g}°C)")
        if d_max is not None:
            if d_max >= 8:
                nivel = min(nivel, 2)
                razones.append(f"intensidad de dolor severa ({d_max}/10)")
            elif d_max >= 5:
                nivel = min(nivel, 3)
                razones.append(f"intensidad de dolor moderada ({d_max}/10)")

        if d_ultimo["es_severo"] and not razones:
            nivel = min(nivel, 3)
            razones.append("intensidad alta o agravamiento reportado")

        dias = [int(x) for x in re.findall(r"(\d+)\s*dias?", quitar_acentos(texto_completo.lower()))]
        prolongado = (max(dias) >= 3 if dias else False) or bool(datos["tokens"] & {"semana", "semanas"})
        if datos["tiene_fiebre"] and prolongado:
            nivel = min(nivel, 3)
            razones.append("fiebre persistente de varios días")

        # Única bajada permitida: UN nivel (2->3 o 3->4), solo con molestia leve explícita y sin datos de riesgo.
        # Bajar de 2 exige además que el modelo no estuviera seguro de que era grave.
        leve_explicito = (d_max is not None and d_max <= 3) or (d_ultimo["es_leve"] and not d_ultimo["es_severo"])
        modelo_inseguro = nivel != 2 or (sesion["certeza"] or 0) < 0.60
        if (PERMITIR_BAJAR_NIVEL and nivel in (2, 3) and sesion["piso"] >= 5 and edad is not None
                and 6 <= edad <= 64 and (t_max is None or t_max < 38.0) and not datos["tiene_fiebre"]
                and leve_explicito and not d_ultimo["es_severo"] and modelo_inseguro):
            nivel += 1
            sesion["bajado"] = True  # el paciente aportó evidencia explícita; no se anula con la regla de baja certeza
            razones.append("molestia leve referida por el paciente sin datos de alarma")

        if edad is not None:
            if edad < 1 and datos["tiene_fiebre"]:
                nivel = min(nivel, 2)
                razones.append("fiebre en lactante menor de un año")
            elif (edad <= 5 or edad >= 65) and nivel in (3, 4):
                nivel -= 1
                razones.append(f"atención preferente por grupo de edad ({edad} años)")

        if sesion["alertas"]:
            razones.append("signos de alarma: " + ", ".join(descripcion_alarma(a) for a in sesion["alertas"]))

        nivel = min(nivel, sesion["piso"])
        if not razones:
            razones.append("análisis integral de la sintomatología reportada")
        return max(1, min(5, nivel)), " y ".join(razones)

    def _cerrar(self, session_id, sesion, nivel, certeza, razon, revision=False, texto=None):
        """Aplica el ajuste por baja certeza, borra la sesión y devuelve el veredicto."""
        revision = revision or sesion.get("revision", False)
        if certeza is not None and certeza < UMBRAL_CERTEZA_BAJA:
            revision = True  # baja certeza: una persona debe revisar, sea cual sea el nivel
            if nivel >= 3 and not sesion["alertas"] and not sesion.get("bajado"):
                nivel -= 1
                razon += " y baja certeza del modelo (se aumentó la prioridad por precaución)"
        texto = texto if texto is not None else " . ".join(sesion["historial"])
        origen = "modelo" if certeza is not None else "revision_humana"
        sesiones.borrar(session_id)
        return self._construir_veredicto(sesion, texto, nivel, certeza, razon, origen, revision, sesion["alertas"])

    def _construir_veredicto(self, sesion, sintomas, nivel, certeza, razon, origen, revision, alertas, respuesta=None):
        info = NIVELES_MANCHESTER[nivel]
        recomendaciones = {
            1: "Dirígete de inmediato al área de urgencias o avisa al personal más cercano. Tu registro queda marcado como prioridad máxima.",
            2: "Permanece junto al módulo de enfermería para toma de signos vitales y valoración prioritaria.",
            3: "Toma asiento en la sala de espera. Si el dolor o la fiebre aumentan, o aparece falta de aire, desmayo o sangrado, avisa de inmediato.",
            4: "Con la información que diste no se identificaron datos de alarma. Serás atendido en consulta general por turno; si empeoras, avisa al personal.",
            5: "Tu solicitud corresponde a atención programada o administrativa. Si aparece cualquier síntoma nuevo, avisa al personal.",
        }
        if certeza is None:
            etiqueta = "regla de alarma" if origen == "regla_alarma" else "requiere revisión humana"
        else:
            etiqueta = "alta" if certeza >= 0.70 else "media" if certeza >= 0.45 else "baja"

        if respuesta is None:
            respuesta = (
                f"Gracias por la información, {sesion['primer_nombre']}. He asignado una prioridad sugerida: "
                f"**{info['nombre']} ({info['color']})**, con tiempo máximo de espera de **{info['tiempo']}**. "
                f"Clasificación fundamentada en {razon}. {recomendaciones[nivel]} "
                + ("Un profesional de salud revisará esta clasificación. " if revision else "")
                + "(Esta valoración es orientativa y no sustituye el criterio del personal médico.)"
            )
        return {
            "estado": "completado",
            "nombre": sesion["nombre_completo"],
            "edad": sesion["edad"],
            "sintomas": sintomas,
            "nivel": nivel,
            "clasificacion": info,
            "confianza": None if certeza is None else round(certeza * 100, 1),
            "certeza": etiqueta,
            "origen": origen,
            "requiere_revision": bool(revision),
            "alertas": list(alertas),
            "respuesta_ia": respuesta,
        }
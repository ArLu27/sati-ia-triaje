"""
Pruebas de seguridad del triaje.  Ejecutar:   python tests_triaje.py      (o:  pytest -q tests_triaje.py)

Las pruebas de PLN no necesitan el modelo. Las de flujo requieren modelo_triaje.joblib (python train_model.py).
Cuando encuentres un fallo real en uso, agrega aquí el caso: así no vuelve a ocurrir.
"""
import os
import sys

import joblib

from nlp_engine import (detectar_alarmas, detectar_crisis_emocional, detectar_intencion_especial,
                        extraer_dolor, extraer_temperaturas, preprocesar_texto)

# ---------------------------------------------------------------- PLN (sin modelo)
DEBEN_ALARMAR = [
    "me duele mucho el pecho y se me va el dolor al brazo izquierdo", "Me duele el pecho:",
    "dolor agudo en el centro del pecho", "no puedo respirar", "No puedo respirar bien", "mi hijo no respira",
    "me ahogo", "tiene los labios morados", "se desmayo y no responde", "esta convulsionando",
    "esta sangrando mucho sin parar", "no deja de salir sangre de la herida",
    "se le enchueco la cara", "tomé pastillas de más, ¿qué medicamento me tomo?", "sobredosis",
    "no tengo fiebre pero me desmayé", "no tengo fiebre y me duele el pecho", "no soporto el dolor en el pecho",
    "embarazada y con sangrado vaginal", "se me hincha la lengua", "estoy vomitando sangre",
]
NO_DEBEN_ALARMAR = [
    "no me duele el pecho, solo tengo tos", "no tengo dolor de pecho ni falta de aire", "sin dolor en el pecho",
    "tengo gripa y estornudos desde ayer", "me duele la garganta y tengo el pecho congestionado",
    "vengo por mi receta mensual", "tomo todas mis pastillas a diario para la presion", "no me falta el aire",
    "no se desmayo, solo esta mareado", "dolor de cabeza leve", "me duele el estomago con diarrea",
    "no tengo ningun sintoma solo vengo por certificado medico", "cara hinchada por una infeccion dental",
]


def test_alarmas_positivas():
    fallos = [t for t in DEBEN_ALARMAR if not detectar_alarmas(t)]
    assert not fallos, f"Alarmas NO detectadas: {fallos}"


def test_alarmas_no_falsas():
    fallos = [(t, detectar_alarmas(t)) for t in NO_DEBEN_ALARMAR if detectar_alarmas(t)]
    assert not fallos, f"Falsas alarmas: {fallos}"


def test_crisis_emocional():
    assert detectar_crisis_emocional("me quiero morir")
    assert detectar_crisis_emocional("ya no quiero vivir")
    assert not detectar_crisis_emocional("no quiero morir, tengo miedo")
    assert not detectar_crisis_emocional("me duele la cabeza")


def test_numeros_con_contexto():
    assert extraer_temperaturas("tengo 39.5 de fiebre desde hace 2 dias") == [39.5]
    assert extraer_dolor("tengo 39.5 de fiebre desde hace 2 dias") == []          # el 2 NO es dolor
    assert extraer_temperaturas("fiebre de 38,5 desde hace 10 dias") == [38.5]
    assert extraer_dolor("fiebre de 38,5 desde hace 10 dias") == []                # el 10 NO es dolor
    assert extraer_temperaturas("tengo 38 años") == []                              # edad, no temperatura
    assert extraer_dolor("8 de 10, desde ayer") == [8]
    assert extraer_dolor("desde hace 10 dias", aceptar_suelto=True) == []
    assert extraer_dolor("como un 7", aceptar_suelto=True) == [7]


def test_preprocesamiento():
    assert preprocesar_texto("no me duele el pecho") == "no_dolor no_pecho"
    assert "pecho" in preprocesar_texto("¿Qué hago? Me duele el pecho:").split()
    assert "sobredosis" in preprocesar_texto("tomé pastillas de más")
    assert "no_fiebre" in preprocesar_texto("no tengo fiebre y tengo tos").split()
    assert "tos" in preprocesar_texto("no tengo fiebre y tengo tos").split()
    assert "falta" in preprocesar_texto("no puedo respirar").split()                # NO se niega


def test_intenciones():
    assert detectar_intencion_especial("hola") == "saludo"
    assert detectar_intencion_especial("ayudame") == "pide_ayuda"
    assert detectar_intencion_especial("que me tomo para el dolor") == "pide_medicamento"
    assert detectar_intencion_especial("me tome un paracetamol y sigue la fiebre") == "clinico"
    assert detectar_intencion_especial("vengo por mi receta mensual") == "clinico"


# ---------------------------------------------------------------- Flujo con el modelo real
def _gestor():
    if not os.path.exists("modelo_triaje.joblib"):
        return None
    from dialog_manager import GestorConversacion
    return GestorConversacion(joblib.load("modelo_triaje.joblib"))


def _conversar(g, mensajes, edad=30):
    sid, r = None, None
    for m in mensajes:
        r = g.procesar_mensaje(sid, "Ana Perez", edad, m)
        sid = r.get("session_id", sid)
    return r


def test_emergencia_inmediata_en_primer_mensaje():
    g = _gestor()
    if not g:
        return
    for msg in ["me duele el pecho", "no puedo respirar", "tomé pastillas de más, ¿qué me tomo?",
                "Hola, me duele mucho el pecho", "mi hijo está morado y no respira"]:
        r = _conversar(g, [msg])
        assert r["estado"] == "completado" and r["nivel"] == 1, (msg, r)


def test_frase_grave_en_paso_3_no_cierra_con_nivel_viejo():
    g = _gestor()
    if not g:
        return
    r = _conversar(g, ["tengo gripa y estornudos", "no tengo fiebre, desde ayer", "no puedo respirar bien"])
    assert r["estado"] == "completado" and r["nivel"] == 1, r


def test_cierre_normal_y_certeza_honesta():
    g = _gestor()
    if not g:
        return
    r = _conversar(g, ["tengo gripa y estornudos desde ayer", "no tengo fiebre, desde ayer", "no, nada más"])
    assert r["estado"] == "completado" and r["nivel"] >= 3, r
    assert r["confianza"] is None or r["confianza"] <= 100
    assert r["origen"] == "modelo" and "certeza" in r


def test_temperatura_alta_no_baja_por_otro_numero():
    g = _gestor()
    if not g:
        return
    r = _conversar(g, ["tengo fiebre", "39.5 desde hace 2 dias", "nada mas"])
    assert r["nivel"] <= 2, r


def test_crisis_emocional():
    g = _gestor()
    if not g:
        return
    r = _conversar(g, ["me quiero morir"])
    assert r["nivel"] == 1 and "crisis_emocional" in r["alertas"], r
    assert "800 911 2000" in r["respuesta_ia"]


def test_texto_ininteligible_escala_a_persona():
    g = _gestor()
    if not g:
        return
    r = _conversar(g, ["asdf qwerty", "zzzz xxxx"])
    assert r["estado"] == "completado" and r["requiere_revision"] and r["nivel"] <= 3, r


def test_typo_se_corrige():
    g = _gestor()
    if not g:
        return
    r = _conversar(g, ["tengo mucha tos y gripa"])
    assert r["estado"] == "preguntando"


if __name__ == "__main__":
    pruebas = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    fallidas = 0
    for nombre, f in pruebas:
        try:
            f()
            print(f"  OK     {nombre}")
        except AssertionError as e:
            fallidas += 1
            print(f"  FALLA  {nombre}: {e}")
    print(f"\n{len(pruebas) - fallidas}/{len(pruebas)} pruebas pasaron")
    sys.exit(1 if fallidas else 0)
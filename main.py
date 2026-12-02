"""
API del asistente de triaje.

Variables de entorno opcionales:
  TRIAJE_STAFF_TOKEN  Si se define, /api/cola exige la cabecera  X-Staff-Token: <token>
                      (personal de salud). Si NO se define, la cola queda abierta (solo para demos).
  TRIAJE_DEMO=1       Carga dos pacientes de ejemplo en la cola (nunca en un entorno real).

Ejecutar con UN solo proceso (la cola y las sesiones viven en memoria):
  uvicorn main:app --host 127.0.0.1 --port 8000
"""
import logging
import os
import secrets
import threading
from datetime import datetime
from pathlib import Path
from typing import Optional

import joblib
from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from dialog_manager import NIVELES_MANCHESTER, GestorConversacion

BASE = Path(__file__).resolve().parent
log = logging.getLogger("triaje")
logging.basicConfig(level=logging.INFO)

app = FastAPI(title="Asistente Inteligente de Triaje Médico")

MODEL_PATH = BASE / "modelo_triaje.joblib"
if not MODEL_PATH.exists():
    raise RuntimeError("Ejecuta primero 'python train_model.py' para generar el modelo.")

# joblib/pickle puede ejecutar código al cargar: usa SOLO modelos que tú mismo entrenaste.
modelo = joblib.load(MODEL_PATH)
gestor = GestorConversacion(modelo)

STAFF_TOKEN = os.getenv("TRIAJE_STAFF_TOKEN")
if not STAFF_TOKEN:
    log.warning("TRIAJE_STAFF_TOKEN no está definido: /api/cola es PÚBLICA. Úsalo solo para demos.")

TIEMPO_MAX_MIN = {1: 0, 2: 10, 3: 60, 4: 120, 5: 240}

_lock = threading.Lock()
cola_pacientes: list = []
atendidos: list = []  # trazabilidad: nada se borra, solo se marca como atendido
contador_id = 101


def _ahora() -> datetime:
    return datetime.now().astimezone()


if os.getenv("TRIAJE_DEMO") == "1":
    _t = _ahora().isoformat(timespec="seconds")
    cola_pacientes += [
        {"id": 101, "turno": "TM-101", "nombre": "María Elena López", "edad": 54,
         "sintomas": "Fiebre de 39.5 grados y dolor abdominal agudo", "nivel": 2,
         "clasificacion": NIVELES_MANCHESTER[2], "confianza": 93.4, "certeza": "alta", "origen": "demo",
         "requiere_revision": False, "alertas": [], "hora": "09:15", "hora_iso": _t},
        {"id": 102, "turno": "TM-102", "nombre": "Carlos Hernández", "edad": 28,
         "sintomas": "Congestión nasal y dolor leve de garganta sin fiebre", "nivel": 4,
         "clasificacion": NIVELES_MANCHESTER[4], "confianza": 89.2, "certeza": "alta", "origen": "demo",
         "requiere_revision": False, "alertas": [], "hora": "09:22", "hora_iso": _t},
    ]
    contador_id = 103


def requiere_personal(x_staff_token: Optional[str] = Header(default=None)):
    """Protege los endpoints de la cola (contienen datos de salud de pacientes)."""
    if STAFF_TOKEN and not (x_staff_token and secrets.compare_digest(x_staff_token, STAFF_TOKEN)):
        raise HTTPException(status_code=401, detail="No autorizado.")


class MensajeChat(BaseModel):
    session_id: Optional[str] = Field(default=None, max_length=64)
    nombre: str = Field(default="", max_length=80)
    edad: int = Field(..., ge=0, le=120)
    mensaje: str = Field(..., max_length=1000)


@app.post("/api/chat")
def conversar(datos: MensajeChat):
    global contador_id
    if len(datos.mensaje.strip()) < 2:
        raise HTTPException(status_code=400, detail="Escribe un mensaje válido.")

    try:
        resultado = gestor.procesar_mensaje(
            session_id=datos.session_id, nombre=datos.nombre, edad=datos.edad, mensaje=datos.mensaje
        )
    except Exception:  # un fallo técnico nunca debe dejar al paciente sin una vía de atención
        log.exception("Error al procesar el mensaje de triaje")
        return {
            "estado": "error_tecnico",
            "session_id": datos.session_id,
            "respuesta_ia": (
                "Tuve un problema técnico y no pude completar tu valoración. Por favor acércate "
                "ahora al módulo de enfermería; si es una emergencia, avisa al personal de inmediato."
            ),
        }

    if resultado["estado"] != "completado":
        return resultado

    ahora = _ahora()
    with _lock:
        registro = {
            "id": contador_id,
            "turno": f"TM-{contador_id}",
            "nombre": resultado["nombre"],
            "edad": resultado["edad"],
            "sintomas": resultado["sintomas"],
            "nivel": resultado["nivel"],
            "clasificacion": resultado["clasificacion"],
            "confianza": resultado["confianza"],          # None si la decidió una regla de alarma
            "certeza": resultado["certeza"],              # "alta" | "media" | "baja" | "regla de alarma" | ...
            "origen": resultado["origen"],
            "requiere_revision": resultado["requiere_revision"],
            "alertas": resultado["alertas"],
            "hora": ahora.strftime("%H:%M"),
            "hora_iso": ahora.isoformat(timespec="seconds"),
        }
        cola_pacientes.append(registro)
        contador_id += 1

    if registro["nivel"] == 1:
        log.warning("ALERTA NIVEL 1 registrada: turno %s", registro["turno"])  # punto de enganche para notificar al personal

    return {"estado": "completado", "registro": registro, "respuesta_ia": resultado["respuesta_ia"]}


@app.get("/api/cola", dependencies=[Depends(requiere_personal)])
def obtener_cola():
    ahora = _ahora()
    with _lock:
        copia = [dict(p) for p in cola_pacientes]
    for p in copia:
        espera = (ahora - datetime.fromisoformat(p["hora_iso"])).total_seconds() / 60
        p["espera_min"] = int(espera)
        p["excede_tiempo"] = espera > max(TIEMPO_MAX_MIN[p["nivel"]], 1)  # margen mínimo de 1 min
    return {"pacientes": sorted(copia, key=lambda x: (x["nivel"], x["id"]))}


@app.delete("/api/cola/{paciente_id}", dependencies=[Depends(requiere_personal)])
def atender_paciente(paciente_id: int):
    with _lock:
        for i, p in enumerate(cola_pacientes):
            if p["id"] == paciente_id:
                p = cola_pacientes.pop(i)
                p["atendido_iso"] = _ahora().isoformat(timespec="seconds")
                atendidos.append(p)
                return {"mensaje": "Paciente atendido."}
    raise HTTPException(status_code=404, detail="Paciente no encontrado en la cola.")


app.mount("/static", StaticFiles(directory=BASE / "static"), name="static")


@app.get("/")
def inicio():
    return FileResponse(BASE / "static" / "index.html")
"""Genera un dataset sintético de viajes en TransMilenio (Soacha -> Calle 100).
Se basa en la red de estaciones y tiempos de la Actividad 2."""
import numpy as np, pandas as pd
rng = np.random.default_rng(42)
# Rutas de la Actividad 2: (nombre, tiempo programado min, transbordos, tramos)
RUTAS = {"G43-G45-B75": (75, 2, 12), "G43-G12-B75": (79, 2, 14),
         "G43-G12-B12": (82, 2, 14), "G43-G45-G12-B12": (78, 3, 12)}
filas = []
fechas = pd.date_range("2026-09-01", "2026-11-30", freq="D")
for i in range(1500):
    f = rng.choice(fechas); f = pd.Timestamp(f)
    hora = int(rng.choice(range(5, 23)))
    ruta = rng.choice(list(RUTAS)); t_prog, transb, tramos = RUTAS[ruta]
    dia = f.dayofweek
    hora_pico = int(hora in (6, 7, 8, 17, 18, 19) and dia < 5)
    lluvia = int(rng.random() < (0.45 if f.month in (10, 11) else 0.25))
    evento = int(rng.random() < 0.07)
    ocup = np.clip(rng.normal(85 if hora_pico else 55, 12), 10, 100)
    extra = (12*hora_pico + 8*lluvia + 15*evento + 0.12*max(ocup-70, 0)
             + 3*transb + rng.normal(0, 5))
    t_real = round(t_prog + max(extra, -5), 1)
    filas.append({"id_viaje": i+1, "fecha": f.date(), "dia_semana": dia,
        "fin_de_semana": int(dia >= 5), "hora_salida": hora, "hora_pico": hora_pico,
        "ruta": ruta, "estacion_origen": "San Mateo", "estacion_destino": "Calle 100",
        "tramos": tramos, "transbordos": transb, "tiempo_programado_min": t_prog,
        "lluvia": lluvia, "evento_especial": evento, "ocupacion_pct": round(ocup, 1),
        "tiempo_real_min": t_real,
        "retraso": "SI" if t_real - t_prog > 15 else "NO"})
pd.DataFrame(filas).to_csv("C:/Users/38512120/Downloads/Repositorio completo en ZIP/datos/viajes_transmilenio.csv", index=False, encoding="utf-8")
print("Dataset generado:", len(filas), "registros")

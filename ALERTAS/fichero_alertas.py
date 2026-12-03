import numpy as np

# CONSTANTES DE SEGURIDAD DE LA MISION ARES-I
MASA_MIN_TANQUE = 12000.0      # [kg] Reserva mínima obligatoria por tanque
ACELERACION_MAX = 30.0         # [m/s^2] Límite estructural (~3g)
VELOCIDAD_MIN_FIN = 2000.0     # [m/s] Velocidad mínima esperada al final de etapa
TIEMPO_MAX_TARGET = 45.0       # [s] Tiempo límite para alcanzar la velocidad diana


def evaluar_alertas(masas, v_vuelo, aceleraciones, t_critico):
    avisos = []

    # 1. Comprobación vectorizada de combustible (sin bucles for)
    if np.any(masas < MASA_MIN_TANQUE):
        avisos.append("ALERTA COMBUSTIBLE: Tanque por debajo de 12 000 kg")

    # 2. Comprobación de pico de aceleración estructural
    if np.max(aceleraciones) > ACELERACION_MAX:
        avisos.append("ALERTA ESTRUCTURAL: Aceleracion superior a 30 m/s^2")

    # 3. Comprobación de rendimiento propulsivo al final del tramo
    if v_vuelo[-1] < VELOCIDAD_MIN_FIN:
        avisos.append("ALERTA PROPULSION: Velocidad final insuficiente")

    # 4. Comprobación dinámica del Slider (Apartado 6)
    if t_critico > TIEMPO_MAX_TARGET:
        avisos.append("ALERTA TRAYECTORIA: Velocidad diana alcanzada tarde (> 45 s)")

    # Estado global del panel
    if len(avisos) > 0:
        estado = "ESTADO: PELIGRO"
        color = "red"
        mensaje = estado + "\n" + "\n".join(avisos)
    else:
        estado = "ESTADO: NOMINAL"
        color = "green"
        mensaje = estado + "\nTodos los parametros dentro de rango"

    return mensaje, color
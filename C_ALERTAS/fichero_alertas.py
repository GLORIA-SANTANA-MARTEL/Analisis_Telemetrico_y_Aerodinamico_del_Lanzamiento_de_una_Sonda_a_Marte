import numpy as np

#LIMITES DE ALERTA (valores de una sonda general, no tienen porque ser exactos pero son logicos fisicamente)
MASA_MIN = 12000.0              # Ap. 1 [kg]: reserva mínima por tanque (≈ 24 % de los 50000 kg totales)
PRESION_MAX = 120.0             # Ap. 2 [kPa]: límite del rango de calibración del sensor (la calibración llega a ≈ 101 kPa)
ALTITUD_MIN_ESPACIO = 100000.0  # Ap. 3 [m]: línea de Kármán, frontera convencional del espacio
DENSIDAD_FIN_MAX = 0.05         # Ap. 4 [kg/m^3]: por encima, la atmósfera sigue siendo demasiado densa para considerar que la sonda salió de ella
ACELERACION_MAX = 35.0          # Ap. 5 [m/s^2]: ≈ 3.6 g, límite estructural de la carga de pago
TIEMPO_MAX_TARGET = 45.0        # Ap. 6 [s]: retraso máximo aceptable para alcanzar la velocidad diana


# 1. Alerta de Masas (devuelve una lista de colores, uno por cada barra)
def alerta_masas(masas):
    masas_arr = np.array(masas) 
    hay_alerta = np.any(masas_arr < MASA_MIN)
    colores = list(np.where(masas_arr < MASA_MIN, "red", "green"))
    return hay_alerta, colores, "¡ALERTA! Reserva de combustible baja"
    # El tanque 2 (≈ 10833 kg) queda por debajo del mínimo, por eso salta la alerta al abrir el dashboard

# 2. Alerta de Calibración del Sensor
def alerta_calibracion(presiones):
    hay_alerta = np.max(presiones) > PRESION_MAX
    color = "red" if hay_alerta else "green"
    return hay_alerta, color, "¡ALERTA! Presión fuera de rango"


# 3. Alerta de Altitud
def alerta_altitud(altitudes):
    hay_alerta = np.max(altitudes) < ALTITUD_MIN_ESPACIO
    color = "red" if hay_alerta else "green"
    return hay_alerta, color, "¡ALERTA! Altitud insuficiente"


# 4. Alerta de Densidad Atmosférica
def alerta_densidad(densidades):
    hay_alerta = densidades[-1] > DENSIDAD_FIN_MAX
    color = "red" if hay_alerta else "green"
    return hay_alerta, color, "¡ALERTA! Densidad final excesiva"


# 5. Alerta de Aceleración Estructural
def alerta_aceleracion(aceleraciones):
    hay_alerta = np.max(aceleraciones) > ACELERACION_MAX
    color = "red" if hay_alerta else "green"
    return hay_alerta, color, "¡ALERTA! Aceleración superior a 35 m/s²"


# 6. Alerta de Instante Crítico (Slider)
def alerta_instante_critico(t_critico):
    hay_alerta = t_critico > TIEMPO_MAX_TARGET
    color = "red" if hay_alerta else "green"
    return hay_alerta, color, "¡ALERTA! Retraso en alcanzar velocidad objetivo"


# Función única para mostrar el cartel rojo encima de cualquier gráfica
def mostrar_cartel_alerta(ax, hay_alerta, texto):
    if hay_alerta:
        ax.text(0.5, 1.25, texto, transform=ax.transAxes,
        color="white", fontsize=14, fontweight="bold",
        ha="center", va="center",
        bbox=dict(facecolor="red", alpha=0.85, pad=8))
        
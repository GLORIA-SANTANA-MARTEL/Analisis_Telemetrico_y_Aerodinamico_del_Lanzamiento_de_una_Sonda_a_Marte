import numpy as np

#LIMITES DE ALERTA (valores de una sonda general, no tienen porque ser exactos pero son logicos fisicamente)
# Cada limite es un parametro con valor por defecto (no hay variables globales)


# 1. Alerta de Masas (devuelve una lista de colores, uno por cada barra)
def alerta_masas(masas, masa_min=12000.0):  # [kg] reserva mínima por tanque (≈ 24 % de los 50000 kg totales)
    masas_arr = np.array(masas)
    hay_alerta = np.any(masas_arr < masa_min)
    colores = list(np.where(masas_arr < masa_min, "red", "green"))
    # El tanque 2 (≈ 10833 kg) queda por debajo del mínimo, por eso salta la alerta al abrir el dashboard
    return hay_alerta, colores, "¡ALERTA! Reserva de combustible baja"


# 2. Alerta de Calibración del Sensor
def alerta_calibracion(presiones, presion_max=120.0):  # [kPa] límite del rango de calibración del sensor (la calibración llega a ≈ 101 kPa)
    hay_alerta = np.max(presiones) > presion_max
    color = "red" if hay_alerta else "green"
    return hay_alerta, color, "¡ALERTA! Presión fuera de rango"


# 3. Alerta de Altitud
def alerta_altitud(altitudes, altitud_min_espacio=100000.0):  # [m] línea de Kármán, frontera convencional del espacio
    hay_alerta = np.max(altitudes) < altitud_min_espacio
    color = "red" if hay_alerta else "green"
    return hay_alerta, color, "¡ALERTA! Altitud insuficiente"


# 4. Alerta de Densidad Atmosférica
def alerta_densidad(densidades, densidad_fin_max=0.05):  # [kg/m^3] por encima, la atmósfera sigue siendo demasiado densa para considerar que la sonda salió de ella
    hay_alerta = densidades[-1] > densidad_fin_max
    color = "red" if hay_alerta else "green"
    return hay_alerta, color, "¡ALERTA! Densidad final excesiva"


# 5. Alerta de Aceleración Estructural
def alerta_aceleracion(aceleraciones, aceleracion_max=35.0):  # [m/s^2] ≈ 3.2 g, límite estructural de la carga de pago
    hay_alerta = np.max(aceleraciones) > aceleracion_max
    color = "red" if hay_alerta else "green"
    # El pico real es ≈ 31.24 m/s² (< 35), por eso no salta la alerta con los datos del enunciado
    return hay_alerta, color, f"¡ALERTA! Aceleración superior a {aceleracion_max:.0f} m/s²"


# 6. Alerta de Instante Crítico (Slider)
def alerta_instante_critico(t_critico, tiempo_max_target=45.0):  # [s] retraso máximo aceptable para alcanzar la velocidad diana
    hay_alerta = t_critico > tiempo_max_target
    color = "red" if hay_alerta else "green"
    return hay_alerta, color, "¡ALERTA! Retraso en alcanzar velocidad objetivo"


# Función única para mostrar el cartel rojo encima de cualquier gráfica
def mostrar_cartel_alerta(ax, hay_alerta, texto):
    if hay_alerta:
        ax.text(0.5, 1.25, texto, transform=ax.transAxes,
                color="white", fontsize=14, fontweight="bold",
                ha="center", va="center",
                bbox=dict(facecolor="red", alpha=0.85, pad=8))

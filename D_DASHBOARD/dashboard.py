import sys, os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # Añade la ruta raíz del proyecto a la búsqueda de módulos

import matplotlib.pyplot as plt
from matplotlib.widgets import RadioButtons, Slider
from numpy import array, argmax

from B_FISICA.fichero_fisico import (
    datos_de_partida, calcular_masas, calibrar_sensor,
    reconstruir_trayectoria_altitud, estimar_densidad_atmosferica,
    calcular_aceleracion_estructural, calcular_instante_critico
)

from C_ALERTAS.fichero_alertas import (
    alerta_masas, alerta_calibracion, alerta_altitud,
    alerta_densidad, alerta_aceleracion, alerta_instante_critico,
    mostrar_cartel_alerta
)



# 1. GRÁFICA DE MASAS

def grafica_masas(ax, lu, color):
    ax.clear()

    tanques = ["Tanque 1", "Tanque 2", "Tanque 3"]

    ax.bar(tanques, lu, color=color, label="LU")
    ax.set_title("Balance de Masas de Propelente", fontsize=20)
    ax.set_xlabel("Tanques de propelente", fontsize=18)
    ax.set_ylabel("Masa [kg]", fontsize=18)
    ax.set_ylim(0, 30000) # margen sobre el tanque mayor (≈ 21667 kg)  

    ax.tick_params(axis="both", labelsize=14)

    ax.text(
        0.02, 0.95,
        f"m1: {lu[0]:.1f} kg | m2: {lu[1]:.1f} kg | m3: {lu[2]:.1f} kg\n"
        f"Reparto de los {sum(lu):.0f} kg de propelente para mantener el equilibrio del cohete",
        transform=ax.transAxes, va="top", fontsize=11,
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.85)
    )

    ax.grid(True)
    ax.legend(fontsize=14)


# 2. GRÁFICA DEL SENSOR

def grafica_sensor(ax, voltaje, presion, coeficientes, color):
    ax.clear()

    v, p = array(voltaje), array(presion)
    ax.plot(v, p, "o", color="orange", label="Datos sensor")

    # regression_vandermonde devuelve [ordenada, pendiente]
    ordenada, pendiente = coeficientes
    ax.plot(v, pendiente * v + ordenada, color=color, label="Recta de calibración")
    texto = (f"Pendiente: {pendiente:.4f} kPa/V | Ordenada: {ordenada:.4f} kPa\n"
                f"Convierte el voltaje en la presión dinámica que soporta el cohete")

    ax.text(
        0.02, 0.95, texto,
        transform=ax.transAxes, va="top", fontsize=11,
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.85)
    )
    ax.set_title("Calibración del Sensor de Presión Dinámica", fontsize=20)
    ax.set_xlabel("Voltaje [V]", fontsize=18)
    ax.set_ylabel("Presión dinámica [kPa]", fontsize=18)

    ax.grid(True)
    ax.legend(fontsize=14)


# 3. GRÁFICA DE ALTITUD

def grafica_altitud(ax, tiempo, altitud, color):
    ax.clear()

    ax.plot(tiempo, altitud, color=color, label="Altitud")
    ax.fill_between(tiempo, altitud, alpha=0.15)

    i = argmax(altitud)
    ax.plot(tiempo[i], altitud[i], "o", color="deeppink", label="Altitud máxima")

    ax.text(
        0.02, 0.95,
        f"Altitud máxima: {altitud[i]:.2f} m (en t = {tiempo[i]:.0f} s)\n"
        f"El cohete supera los 100 km de altitud y alcanza el espacio",
        transform=ax.transAxes, va="top", fontsize=11,
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.85)
    )

    ax.set_title("Reconstrucción de la Trayectoria: Altitud", fontsize=20)
    ax.set_xlabel("Tiempo [s]", fontsize=18)
    ax.set_ylabel("Altitud [m]", fontsize=18)

    ax.grid(True)
    ax.legend(fontsize=14)


# 4. GRÁFICA DE DENSIDAD

def grafica_densidad(ax, altitud, densidad, color):
    ax.clear()

    ax.plot(altitud, densidad, color=color, label="Densidad")
    ax.fill_between(altitud, densidad, alpha=0.15)

    ax.text(
        0.32, 0.65,
        f"Inicial: {densidad[0]:.4f} kg/m³ | Final: {densidad[-1]:.4f} kg/m³\n"
        f"Al ganar altitud el aire se vuelve muy tenue y apenas frena el ascenso\n"
        f"Por encima de 30 km la tabla termina: se mantiene el último valor",
        transform=ax.transAxes, va="top", fontsize=11,
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.85)
    )

    ax.set_title("Variación de la Densidad con la Altitud", fontsize=20)
    ax.set_xlabel("Altitud [m]", fontsize=18)
    ax.set_ylabel("Densidad [kg/m³]", fontsize=18)

    ax.grid(True)
    ax.legend(fontsize=14)


# 5. GRÁFICA DE ACELERACIÓN
def grafica_aceleracion(ax, tiempo, aceleracion, color):
    ax.clear()

    ax.plot(tiempo, aceleracion, color=color, label="Aceleración")
    ax.axhline(0, linestyle="--", color="blue", label="Aceleración nula")
    
    i = argmax(aceleracion)
    ax.plot(tiempo[i], aceleracion[i], "o", color="deeppink", label="Máxima aceleración")
    # g = 9.81 m/s²     
    ax.text(
        0.02, 0.96,
        f"Aceleración máx.: {aceleracion[i]:.2f} m/s² ({aceleracion[i]/9.81:.1f} g) en t = {tiempo[i]:.0f} s\n"
        f"Esfuerzo máximo del ascenso: la sonda soporta {aceleracion[i]/9.81:.1f} veces su peso",
        transform=ax.transAxes, va="top", fontsize=11,
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.85)
    )

    ax.set_ylim(-2, 41) # el pico teórico es 31.25 m/s² 
    ax.set_title("Evolución de la Aceleración", fontsize=20)
    ax.set_xlabel("Tiempo [s]", fontsize=18)
    ax.set_ylabel("Aceleración [m/s²]", fontsize=18)

    ax.grid(True)
    ax.legend(loc="center", fontsize=14)


# 6. GRÁFICA DE MACH 1

def grafica_mach1(ax, tiempo, velocidad, vtarget, t_crit, color):
    ax.clear()

    ax.plot(tiempo, velocidad, color=color, label="Velocidad del cohete")
    ax.axhline(vtarget, linestyle="--", color="blue", label="Velocidad diana")
    ax.plot(t_crit, vtarget, "o", color="black", label="Instante crítico")

    ax.text(
        0.02, 0.95,
        f"Velocidad diana: {vtarget:.0f} m/s | Tiempo crítico: {t_crit:.2f} s\n"
        f"Instante exacto en que el cohete alcanza la velocidad objetivo (Mach 1 = 340 m/s)",
        transform=ax.transAxes, va="top", fontsize=11,
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.85)
    )

    ax.set_title("Cálculo del Instante Crítico de Vuelo", fontsize=20)
    ax.set_xlabel("Tiempo [s]", fontsize=18)
    ax.set_ylabel("Velocidad [m/s]", fontsize=18)

    ax.grid(True)
    ax.legend(fontsize=14)


# ============================================================
# VENTANA DEL DASHBOARD
# ============================================================

def lanzar_dashboard():

    # DATOS DE PARTIDA
    datos = datos_de_partida()

    tiempo = datos["t_vuelo"]
    v_vuelo = datos["v_vuelo"]

    V_sensor = datos["V_sensor"]
    P_sensor = datos["P_sensor"]

    altitudes_tab = datos["altitudes_tab"]
    densidades_tab = datos["densidades_tab"]

    A_masas = datos["A_masas"]
    b_masas = datos["b_masas"]

    # CÁLCULOS
    lu = calcular_masas(A_masas, b_masas)

    altitud = reconstruir_trayectoria_altitud(tiempo, v_vuelo)

    densidad = estimar_densidad_atmosferica(
        altitud, altitudes_tab, densidades_tab
    )

    aceleracion = calcular_aceleracion_estructural(tiempo, v_vuelo)

    coeficientes = calibrar_sensor(V_sensor, P_sensor)

    # FIGURA Y MENÚ
    fig, ax = plt.subplots(figsize=(12, 7))
    plt.subplots_adjust(left=0.30, bottom=0.32, top=0.71)

    fig.suptitle(
        "Análisis Telemétrico y Aerodinámico\n del Lanzamiento de una Sonda a Marte",
        fontsize=25
    )

    ax_radio = plt.axes([0.029, 0.28, 0.16, 0.40])

    radio = RadioButtons(
        ax_radio,
        ["Masas", "Sensor", "Altitud", "Densidad", "Aceleración", "Mach 1"],
        activecolor="deeppink"
    )

    # Tamaño de las etiquetas
    for etiqueta in radio.labels:
        etiqueta.set_fontsize(16)

    # Título del menú
    ax_radio.set_title("Seleccionar\napartado", fontsize=20, pad=20)

    # LÍMITES DEL SLIDER DE VELOCIDAD DIANA [m/s]
    v_target_inicial = 340.0    # valor por defecto del enunciado (Mach 1)
    v_target_min = 300.0        # rango que pide el enunciado
    v_target_max = 1000.0

    # SLIDER
    ax_slider = plt.axes([0.40, 0.08, 0.48, 0.04])

    slider = Slider(
    ax_slider,
    "Velocidad diana [m/s]",
    v_target_min,
    v_target_max,
    valinit=v_target_inicial
)
    

    ax_slider.set_visible(False)

    # ACTUALIZAR GRÁFICA
    def actualizar_grafica(apartado):

        ax_slider.set_visible(apartado == "Mach 1")

        if apartado == "Masas":
            hay_alerta, color, texto = alerta_masas(lu)
            grafica_masas(ax, lu, color)
            mostrar_cartel_alerta(ax, hay_alerta, texto)

        elif apartado == "Sensor":
            ajuste = coeficientes[0] + coeficientes[1] * V_sensor
            hay_alerta, color, texto = alerta_calibracion(ajuste)
            grafica_sensor(ax, V_sensor, P_sensor, coeficientes, color)
            mostrar_cartel_alerta(ax, hay_alerta, texto)

        elif apartado == "Altitud":
            hay_alerta, color, texto = alerta_altitud(altitud)
            grafica_altitud(ax, tiempo, altitud, color)
            mostrar_cartel_alerta(ax, hay_alerta, texto)

        elif apartado == "Densidad":
            hay_alerta, color, texto = alerta_densidad(densidad)
            grafica_densidad(ax, altitud, densidad, color)
            mostrar_cartel_alerta(ax, hay_alerta, texto)

        elif apartado == "Aceleración":
            hay_alerta, color, texto = alerta_aceleracion(aceleracion)
            grafica_aceleracion(ax, tiempo, aceleracion, color)
            mostrar_cartel_alerta(ax, hay_alerta, texto)

        elif apartado == "Mach 1":
            t_crit = calcular_instante_critico(slider.val)
            hay_alerta, color, texto = alerta_instante_critico(t_crit)
            grafica_mach1(ax, tiempo, v_vuelo, slider.val, t_crit, color)
            mostrar_cartel_alerta(ax, hay_alerta, texto)

        fig.canvas.draw_idle()

    # ACTUALIZAR SLIDER
    def actualizar_slider(valor):
        # El valor lo lee actualizar_grafica directamente de slider.val
        if radio.value_selected == "Mach 1":
            actualizar_grafica("Mach 1")

    radio.on_clicked(actualizar_grafica)
    slider.on_changed(actualizar_slider)

    actualizar_grafica("Masas")
    plt.show()


if __name__ == "__main__":
    lanzar_dashboard()
